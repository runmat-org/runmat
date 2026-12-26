use std::collections::{HashMap, HashSet};

use runmat_mir::{BasicBlock, BasicBlockId, MirBody, MirTerminatorKind};

pub(super) struct ExceptionScopes {
    scopes: Vec<TryScope>,
    leaving_at: HashMap<BasicBlockId, Vec<usize>>,
}

struct TryScope {
    id: usize,
    protected_blocks: HashSet<BasicBlockId>,
}

impl ExceptionScopes {
    pub(super) fn analyze(body: &MirBody) -> Self {
        let blocks = body
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect::<HashMap<_, _>>();
        let Some(entry) = blocks.keys().min_by_key(|id| id.0).copied() else {
            return Self {
                scopes: Vec::new(),
                leaving_at: HashMap::new(),
            };
        };
        let scopes = body
            .blocks
            .iter()
            .filter_map(|block| {
                let MirTerminatorKind::TryCatch { try_block, .. } = &block.terminator.kind else {
                    return None;
                };
                // A backedge can re-enter this try via its header. Blocks reachable
                // without entering the protected arm (including the loop header
                // and catch continuation) are outside this handler's lifetime.
                let outside = reachable_blocks(&blocks, entry, *try_block);
                let mut protected_blocks = reachable_blocks(&blocks, *try_block, block.id);
                protected_blocks.retain(|id| !outside.contains(id));
                Some(TryScope {
                    id: block.id.0,
                    protected_blocks,
                })
            })
            .collect::<Vec<_>>();
        let mut leaving_at: HashMap<BasicBlockId, Vec<usize>> = HashMap::new();
        for scope in &scopes {
            for protected in &scope.protected_blocks {
                let Some(block) = blocks.get(protected) else {
                    continue;
                };
                for successor in successors(&block.terminator.kind) {
                    if !scope.protected_blocks.contains(&successor) {
                        leaving_at.entry(successor).or_default().push(scope.id);
                    }
                }
            }
        }
        for scope_ids in leaving_at.values_mut() {
            scope_ids.sort_by_key(|scope_id| {
                let scope = scopes
                    .iter()
                    .find(|scope| scope.id == *scope_id)
                    .expect("leaving scope must be present");
                (scope.protected_blocks.len(), scope.id)
            });
            scope_ids.dedup();
        }
        Self { scopes, leaving_at }
    }

    pub(super) fn leaving_at(&self, block: BasicBlockId) -> &[usize] {
        self.leaving_at.get(&block).map_or(&[], Vec::as_slice)
    }

    pub(super) fn active_at(&self, block: BasicBlockId) -> Vec<usize> {
        let mut active = self
            .scopes
            .iter()
            .filter(|scope| scope.protected_blocks.contains(&block))
            .collect::<Vec<_>>();
        active.sort_by_key(|scope| (scope.protected_blocks.len(), scope.id));
        active.into_iter().map(|scope| scope.id).collect()
    }
}

fn reachable_blocks(
    blocks: &HashMap<BasicBlockId, &BasicBlock>,
    entry: BasicBlockId,
    stop: BasicBlockId,
) -> HashSet<BasicBlockId> {
    let mut reachable = HashSet::new();
    let mut pending = vec![entry];
    while let Some(block_id) = pending.pop() {
        if block_id == stop || !reachable.insert(block_id) {
            continue;
        }
        if let Some(block) = blocks.get(&block_id) {
            pending.extend(successors(&block.terminator.kind));
        }
    }
    reachable
}

// Structured MIR loops have a single entry. A jump to an active ancestor
// resumes that loop, even when lowering allocated its source before the header.
pub(super) fn for_back_edges(body: &MirBody) -> HashSet<(BasicBlockId, BasicBlockId)> {
    let mut edges = HashSet::new();
    if !body
        .blocks
        .iter()
        .any(|b| matches!(b.terminator.kind, MirTerminatorKind::For { .. }))
    {
        return edges;
    }
    let blocks: HashMap<_, _> = body.blocks.iter().map(|b| (b.id, b)).collect();
    let Some(&entry) = blocks.keys().min_by_key(|id| id.0) else {
        return edges;
    };
    let mut stack = vec![(entry, false)];
    let mut seen = HashSet::new();
    let mut active = HashSet::new();
    while let Some((id, leaving)) = stack.pop() {
        if leaving {
            active.remove(&id);
            continue;
        }
        if !seen.insert(id) {
            continue;
        }
        let Some(block) = blocks.get(&id) else {
            continue;
        };
        active.insert(id);
        stack.push((id, true));
        for target in successors(&block.terminator.kind) {
            if active.contains(&target) {
                if matches!(
                    blocks[&target].terminator.kind,
                    MirTerminatorKind::For { .. }
                ) {
                    edges.insert((id, target));
                }
            } else {
                stack.push((target, false));
            }
        }
    }
    edges
}

fn successors(kind: &MirTerminatorKind) -> Vec<BasicBlockId> {
    match kind {
        MirTerminatorKind::Goto(target) => vec![*target],
        MirTerminatorKind::Branch {
            then_block,
            else_block,
            ..
        } => vec![*then_block, *else_block],
        MirTerminatorKind::Switch {
            cases, otherwise, ..
        } => cases
            .iter()
            .map(|(_, target)| *target)
            .chain(std::iter::once(*otherwise))
            .collect(),
        MirTerminatorKind::For {
            body_block,
            exit_block,
            ..
        }
        | MirTerminatorKind::ParFor {
            body_block,
            exit_block,
            ..
        }
        | MirTerminatorKind::Spmd {
            body_block,
            exit_block,
            ..
        } => vec![*body_block, *exit_block],
        MirTerminatorKind::TryCatch {
            try_block,
            catch_block,
            ..
        } => vec![*try_block, *catch_block],
        MirTerminatorKind::Await { resume, .. } => vec![*resume],
        MirTerminatorKind::Return(_) | MirTerminatorKind::Unreachable => Vec::new(),
    }
}
