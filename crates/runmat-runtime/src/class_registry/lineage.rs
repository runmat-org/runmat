//! Walk the checked class registry's ordered direct-parent edges.

use super::{ClassIdentity, MethodName, RegisteredRuntimeClass, RuntimeMethod};
use std::collections::{HashMap, HashSet};

pub(super) struct Lineage<'a> {
    pub ordered: Vec<&'a ClassIdentity>,
    pub initialization: Vec<&'a RegisteredRuntimeClass>,
    pub cyclic: bool,
    pub repeated_parent: bool,
    pub missing: bool,
    pub branching: bool,
}

/// Keep diagnostic order (class first) separate from initialization order
/// (all parents first). In either order a shared diamond ancestor occurs once.
pub(super) fn walk<'a>(
    root: &'a ClassIdentity,
    lookup: impl Fn(&ClassIdentity) -> Option<&'a RegisteredRuntimeClass>,
) -> Lineage<'a> {
    let mut lineage = Lineage {
        ordered: Vec::new(),
        initialization: Vec::new(),
        cyclic: false,
        repeated_parent: false,
        missing: false,
        branching: false,
    };
    let mut pending = vec![(root, None)];
    let mut visited = HashMap::new();
    while let Some((name, leaving)) = pending.pop() {
        if let Some(class) = leaving {
            visited.insert(name, true);
            lineage.initialization.push(class);
            continue;
        }
        match visited.get(name) {
            Some(true) => continue,
            Some(false) => {
                lineage.cyclic = true;
                continue;
            }
            None => {}
        }
        lineage.ordered.push(name);
        let Some(class) = lookup(name) else {
            lineage.missing = true;
            visited.insert(name, true);
            continue;
        };
        visited.insert(name, false);
        pending.push((name, Some(class)));
        let parents = &class.parent.names;
        if parents.len() > 1 {
            lineage.branching = true;
            lineage.repeated_parent |=
                parents.iter().collect::<HashSet<_>>().len() != parents.len();
        }
        pending.extend(parents.iter().rev().map(|parent| (parent, None)));
    }
    lineage
}

pub(super) fn method<'a>(
    class: &'a ClassIdentity,
    method: &MethodName,
    lookup: impl Fn(&ClassIdentity) -> Option<&'a RegisteredRuntimeClass>,
    ordinary_only: bool,
) -> Result<Option<(&'a ClassIdentity, &'a RuntimeMethod)>, ()> {
    let lineage = walk(class, &lookup);
    let candidates = lineage.ordered.into_iter().filter_map(|owner| {
        let method = lookup(owner)?.methods.get(method)?;
        (!ordinary_only || method.role == runmat_types::ClassMethodRole::Ordinary)
            .then_some((owner, method))
    });
    if !lineage.branching {
        return Ok(candidates.into_iter().next());
    }
    let candidates = candidates.collect::<Vec<_>>();
    if candidates.len() <= 1 {
        return Ok(candidates.first().copied());
    }
    let mut effective = None;
    for &(owner, declared) in &candidates {
        let branch = walk(owner, &lookup);
        if candidates.iter().any(|(other, method)| {
            owner != *other && method.is_sealed && branch.ordered.contains(other)
        }) {
            return Err(());
        }
        if candidates
            .iter()
            .all(|(other, _)| branch.ordered.contains(other))
        {
            effective = Some((owner, declared));
        }
    }
    let mut sealed = candidates
        .iter()
        .copied()
        .filter(|(_, method)| method.is_sealed);
    if let Some(sealed_method) = sealed.next() {
        return if sealed_method.1.is_abstract || sealed.next().is_some() {
            Err(())
        } else {
            Ok(Some(sealed_method))
        };
    }
    effective.map(Some).ok_or(())
}
