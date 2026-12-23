//! Order of work on the elimination tree. Small subtrees run as one task each, in sequence;
//! the nodes above them are tasks of their own, started when their last child finishes.
use crate::par;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Tasks per thread that a balanced tree is cut into.
const TASKS_PER_THREAD: usize = 8;
/// Work (multiply-adds) below which a subtree is never split.
const SMALLEST_TASK: f64 = 1e6;

pub(super) struct Schedule {
    parents: Vec<Option<usize>>,
    children: Vec<Vec<usize>>,
    /// Work of each node with all its descendants.
    subtree: Vec<f64>,
    total: f64,
}

impl Schedule {
    /// Children must come before their parents.
    pub fn new(parents: &[Option<usize>], work: &[f64]) -> Self {
        let mut children = vec![Vec::new(); parents.len()];
        let mut subtree = work.to_vec();
        for (s, parent) in parents.iter().enumerate() {
            if let Some(p) = *parent {
                debug_assert!(p > s);
                children[p].push(s);
                subtree[p] += subtree[s];
            }
        }
        Self {
            parents: parents.to_vec(),
            children,
            subtree,
            total: work.iter().sum(),
        }
    }

    fn cut(&self, threads: usize) -> f64 {
        (self.total / (threads * TASKS_PER_THREAD) as f64).max(SMALLEST_TASK)
    }

    /// Root of a subtree that runs as one task.
    fn is_batch(&self, s: usize, cut: f64) -> bool {
        self.subtree[s] <= cut && self.parents[s].is_none_or(|p| self.subtree[p] > cut)
    }

    /// The nodes of a subtree, parents before children.
    fn descendants(&self, root: usize) -> Vec<usize> {
        let mut nodes = vec![root];
        let mut next = 0;
        while next < nodes.len() {
            nodes.extend(&self.children[nodes[next]]);
            next += 1;
        }
        nodes
    }

    /// Runs `visit(node, children, parallel)` on every node after its children. `parallel`
    /// tells a node above the cut that it may split its own work.
    pub fn upward(&self, visit: impl Fn(usize, &[usize], bool) + Sync) {
        let threads = par::threads();
        if threads <= 1 {
            for s in 0..self.parents.len() {
                visit(s, &self.children[s], false);
            }
            return;
        }
        let cut = self.cut(threads);
        let waiting: Vec<AtomicUsize> = self
            .children
            .iter()
            .map(|c| AtomicUsize::new(c.len()))
            .collect();
        let run = |mut s: usize| loop {
            if self.subtree[s] <= cut {
                for node in self.descendants(s).into_iter().rev() {
                    visit(node, &self.children[node], false);
                }
            } else {
                visit(s, &self.children[s], true);
            }
            match self.parents[s] {
                // The last child to finish carries on with the parent.
                Some(p) if waiting[p].fetch_sub(1, Ordering::AcqRel) == 1 => s = p,
                _ => break,
            }
        };
        let run = &run;
        rayon::scope(|scope| {
            for s in (0..self.parents.len()).rev() {
                let leaf = self.subtree[s] > cut && self.children[s].is_empty();
                if leaf || self.is_batch(s, cut) {
                    scope.spawn(move |_| run(s));
                }
            }
        });
    }

    /// Runs `visit(node, parent)` on every node after its parent.
    pub fn downward(&self, visit: impl Fn(usize, Option<usize>) + Sync) {
        let threads = par::threads();
        let roots = (0..self.parents.len()).filter(|&s| self.parents[s].is_none());
        if threads <= 1 {
            for s in (0..self.parents.len()).rev() {
                visit(s, self.parents[s]);
            }
            return;
        }
        let cut = self.cut(threads);
        let visit = &visit;
        rayon::scope(|scope| {
            for root in roots {
                scope.spawn(move |scope| self.descend(root, cut, visit, scope));
            }
        });
    }

    fn descend<'s>(
        &'s self,
        mut s: usize,
        cut: f64,
        visit: &'s (impl Fn(usize, Option<usize>) + Sync),
        scope: &rayon::Scope<'s>,
    ) {
        loop {
            if self.subtree[s] <= cut {
                for node in self.descendants(s) {
                    visit(node, self.parents[node]);
                }
                return;
            }
            visit(s, self.parents[s]);
            let Some((&last, others)) = self.children[s].split_last() else {
                return;
            };
            for &child in others {
                scope.spawn(move |scope| self.descend(child, cut, visit, scope));
            }
            s = last;
        }
    }
}
