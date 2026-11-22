//! Exact parent edges recorded by a selected class product.

use super::*;

type Classes = HashMap<ClassIdentity, SelectedReceiverClassDeclaration>;
type Declaration = Arc<SelectedReceiverMethodDeclaration>;

/// Walk in declared parent order, visiting shared ancestors once. An edge
/// back to an active definition is a cycle; a completed shared definition is
/// legal. The intrinsic handle is the only undeclared terminal.
pub(super) fn selected_lineage<'a>(
    root: &'a ClassIdentity,
    classes: &'a Classes,
) -> Option<Vec<&'a ClassIdentity>> {
    let mut pending = vec![(root, false)];
    let mut active = HashSet::new();
    let mut finished = HashSet::new();
    let mut lineage = Vec::new();
    while let Some((name, leaving)) = pending.pop() {
        if leaving {
            active.remove(name);
            finished.insert(name);
        } else if !finished.contains(name) {
            if !active.insert(name) {
                return None;
            }
            lineage.push(name);
            pending.push((name, true));
            let parents = if name.is(runmat_types::standard::HANDLE) {
                &[][..]
            } else {
                classes.get(name)?.direct_superclasses.as_slice()
            };
            if parents.len() > 1 && parents.iter().collect::<HashSet<_>>().len() != parents.len() {
                return None;
            }
            if parents
                .iter()
                .any(|parent| classes.get(parent).is_some_and(|class| class.is_sealed))
            {
                return None;
            }
            pending.extend(parents.iter().rev().map(|parent| (parent, false)));
        }
    }
    Some(lineage)
}

pub(super) fn select_methods(
    branch: &[&ClassIdentity],
    classes: &Classes,
    declarations: &HashMap<ClassMethodOwner, Declaration>,
) -> Option<HashMap<MethodName, Declaration>> {
    let mut by_name = HashMap::<_, Vec<_>>::new();
    for (owner, method) in declarations {
        by_name.entry(&owner.method).or_default().push(method);
    }
    by_name
        .into_iter()
        .map(|(name, group)| {
            let method = resolve(branch, classes, group.into_iter()).ok()??;
            Some((name.clone(), Arc::clone(method)))
        })
        .collect()
}

pub(super) fn select_method<'a>(
    root: &ClassIdentity,
    classes: &Classes,
    declarations: impl Iterator<Item = &'a Declaration>,
) -> Result<Option<&'a SelectedReceiverMethodDeclaration>, ()> {
    let branch = selected_lineage(root, classes).ok_or(())?;
    Ok(resolve(&branch, classes, declarations)?.map(Arc::as_ref))
}

/// Non-method declarations still occupy name-keyed storage. Until distinct
/// same-named branch members have owner-keyed storage, decline them instead
/// of picking a parent according to graph traversal order.
pub(super) fn has_unambiguous_storage(branch: &[&ClassIdentity], classes: &Classes) -> bool {
    if !has_branch_point(branch, classes) {
        return true;
    }
    let (mut properties, mut events) = (HashSet::new(), HashSet::new());
    branch
        .iter()
        .filter_map(|class| classes.get(*class))
        .all(|class| {
            class.properties.keys().all(|name| properties.insert(name))
                && class.events.keys().all(|name| events.insert(name))
        })
}

pub(super) fn has_branch_point(branch: &[&ClassIdentity], classes: &Classes) -> bool {
    branch.iter().any(|name| {
        classes
            .get(*name)
            .is_some_and(|class| class.direct_superclasses.len() > 1)
    })
}

fn resolve<'a>(
    branch: &[&ClassIdentity],
    classes: &Classes,
    declarations: impl Iterator<Item = &'a Declaration>,
) -> Result<Option<&'a Declaration>, ()> {
    let mut candidates =
        declarations.filter(|method| branch.contains(&&method.owner.declaring_class));
    let Some(first) = candidates.next() else {
        return Ok(None);
    };
    let Some(second) = candidates.next() else {
        return Ok(Some(first));
    };
    let owner = |method: &'a Declaration| &method.owner.declaring_class;
    let candidates: Vec<_> = [first, second].into_iter().chain(candidates).collect();
    if !has_branch_point(branch, classes) {
        // Preserve the existing nearest declaration in a single-parent
        // chain, without rebuilding ancestry for inherited overrides.
        return Ok(branch.iter().find_map(|name| {
            candidates
                .iter()
                .copied()
                .find(|method| owner(method) == *name)
        }));
    }
    let mut winner = None;
    for candidate in &candidates {
        let ancestors = selected_lineage(owner(candidate), classes).ok_or(())?;
        if candidates.iter().any(|other| {
            other.is_sealed && owner(candidate) != owner(other) && ancestors.contains(&owner(other))
        }) {
            return Err(());
        }
        if candidates
            .iter()
            .all(|other| ancestors.contains(&owner(other)))
        {
            if winner.replace(*candidate).is_some() {
                return Err(());
            }
        }
    }
    let mut sealed = candidates.iter().copied().filter(|method| method.is_sealed);
    if let Some(method) = sealed.next() {
        return if method.is_abstract || sealed.next().is_some() {
            Err(())
        } else {
            Ok(Some(method))
        };
    }
    // Parent declaration order is not precedence between unrelated
    // definitions. A plain conflict must have a real descendant override.
    winner.map(Some).ok_or(())
}
