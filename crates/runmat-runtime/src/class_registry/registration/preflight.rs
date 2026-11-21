use super::*;
use std::collections::HashSet;

use super::super::lineage;
type Batch = BTreeMap<ClassIdentity, CheckedClassRegistration<DirectSuperclasses>>;

#[derive(Clone, Copy)]
pub(super) enum ParentAdmission {
    Open,
    Closed,
}

fn class<'a>(
    name: &ClassIdentity,
    proposed: &'a Batch,
    existing: &'a RuntimeClassState,
) -> Option<&'a RegisteredRuntimeClass> {
    proposed
        .get(name)
        .map(|registration| &registration.class)
        .or_else(|| existing.classes.get(name))
}

fn sealed(name: &ClassIdentity, proposed: &Batch, existing: &RuntimeClassState) -> bool {
    proposed
        .get(name)
        .map(|registration| registration.is_sealed)
        .unwrap_or_else(|| existing.sealed.contains(name))
}

/// Validate known proposed+existing edges without copying class Values. Open
/// source declarations may retain unresolved external parents; closed
/// executable admission requires its proposed ancestry to be complete. The
/// returned order visits every proposed parent before its child.
pub(super) fn validate(
    proposed: &Batch,
    existing: &RuntimeClassState,
    parent_admission: ParentAdmission,
) -> Result<Vec<ClassIdentity>, crate::RuntimeError> {
    let lookup = |name: &ClassIdentity| class(name, proposed, existing);
    let mut checked = HashSet::new();
    let mut emitted = HashSet::new();
    let mut order = Vec::with_capacity(proposed.len());
    for name in proposed.keys().chain(existing.classes.keys()) {
        if !checked.insert(name) {
            continue;
        }
        let branch = lineage::walk(name, lookup);
        if branch.cyclic {
            return Err(error(
                "RunMat:ClassInheritanceCycle",
                "class registration would create an inheritance cycle",
            ));
        }
        if branch.repeated_parent {
            return Err(error(
                "RunMat:ClassDuplicateParent",
                "class definition repeats a direct superclass",
            ));
        }
        if !branch
            .initialization
            .iter()
            .any(|entry| proposed.contains_key(&entry.name))
        {
            continue;
        }
        if branch.missing
            && matches!(parent_admission, ParentAdmission::Closed)
            && branch.ordered.iter().any(|name| {
                lookup(name).is_none() && !super::super::has_intrinsic_implicit_constructor(name)
            })
        {
            return Err(error(
                "RunMat:ClassParentMissing",
                "class inheritance references an unregistered parent",
            ));
        }
        let current = lookup(name).expect("registration includes this class");
        for parent in &current.parent.names {
            if sealed(parent, proposed, existing) {
                return Err(error(
                    "RunMat:ClassSealed",
                    &format!("Cannot subclass sealed class '{}'.", parent),
                ));
            }
        }
        let is_abstract = proposed
            .get(name)
            .map(|registration| registration.is_abstract)
            .unwrap_or_else(|| existing.abstract_classes.contains(name));
        validate_handle_compatibility(current, &branch, lookup)?;
        if branch.branching {
            validate_branch(current, &branch, lookup, is_abstract)?;
        } else {
            validate_single_parent(current, &branch, is_abstract)?;
        }
        for ancestor in branch.initialization {
            if proposed.contains_key(&ancestor.name) && emitted.insert(ancestor.name.clone()) {
                order.push(ancestor.name.clone());
            }
        }
    }
    Ok(order)
}

fn validate_single_parent(
    current: &RegisteredRuntimeClass,
    branch: &lineage::Lineage<'_>,
    is_abstract: bool,
) -> Result<(), crate::RuntimeError> {
    let mut inherited_sealed = HashSet::new();
    let mut required_abstract = HashSet::new();
    for ancestor in branch
        .initialization
        .iter()
        .filter(|entry| entry.name != current.name)
    {
        for (name, method) in &ancestor.methods {
            if method.is_sealed {
                inherited_sealed.insert(name.clone());
            }
            if method.is_abstract {
                required_abstract.insert(name.clone());
            } else {
                required_abstract.remove(name);
            }
        }
    }
    if let Some(conflict) = current
        .methods
        .keys()
        .find(|method| inherited_sealed.contains(*method))
    {
        return Err(error(
            "RunMat:MethodSealed",
            &format!(
                "Class '{}' cannot override sealed method '{}'.",
                current.name, conflict
            ),
        ));
    }
    if !is_abstract {
        for (name, method) in &current.methods {
            if method.is_abstract {
                required_abstract.insert(name.clone());
            } else {
                required_abstract.remove(name);
            }
        }
        if let Some(missing) = required_abstract.into_iter().next() {
            return Err(error(
                "RunMat:AbstractMethodMissing",
                &format!(
                    "Class '{}' must implement abstract method '{}'.",
                    current.name, missing
                ),
            ));
        }
    }
    Ok(())
}

fn validate_branch<'a>(
    current: &'a RegisteredRuntimeClass,
    branch: &lineage::Lineage<'a>,
    lookup: impl Fn(&ClassIdentity) -> Option<&'a RegisteredRuntimeClass>,
    is_abstract: bool,
) -> Result<(), crate::RuntimeError> {
    let (mut properties, mut events, mut methods) =
        (HashSet::new(), HashSet::new(), HashSet::new());
    for ancestor in &branch.initialization {
        if ancestor
            .properties
            .keys()
            .any(|name| !properties.insert(name))
            || ancestor.events.keys().any(|name| !events.insert(name))
        {
            return Err(error(
                "RunMat:ClassMemberAmbiguous",
                "multiple inheritance has conflicting property or event names",
            ));
        }
        methods.extend(
            ancestor
                .methods
                .values()
                .filter(|method| method.role == runmat_types::ClassMethodRole::Ordinary)
                .map(|method| &method.name),
        );
    }
    for method in methods {
        let effective = lineage::method(&current.name, method, &lookup, true).map_err(|()| {
            error(
                "RunMat:ClassMemberAmbiguous",
                "multiple inheritance has a conflicting or sealed method",
            )
        })?;
        if !is_abstract && effective.is_some_and(|(_, method)| method.is_abstract) {
            return Err(error(
                "RunMat:AbstractMethodMissing",
                &format!(
                    "Class '{}' must implement abstract method '{}'.",
                    current.name, method
                ),
            ));
        }
    }
    Ok(())
}

fn validate_handle_compatibility<'a>(
    current: &'a RegisteredRuntimeClass,
    branch: &lineage::Lineage<'a>,
    lookup: impl Fn(&ClassIdentity) -> Option<&'a RegisteredRuntimeClass>,
) -> Result<(), crate::RuntimeError> {
    let handle = runmat_types::standard::HANDLE;
    let is_handle = branch.ordered.iter().any(|name| name.is(handle));
    let declared = current.parent.handle_compatible;
    if is_handle && declared == Some(false) {
        return Err(error(
            "RunMat:ClassHandleIncompatible",
            "HandleCompatible=false excludes handle ancestry",
        ));
    }
    if (declared == Some(true) || (is_handle && current.parent.names.len() > 1))
        && current.parent.names.iter().any(|parent| {
            lookup(parent).is_some_and(|parent| {
                parent.parent.handle_compatible != Some(true)
                    && !lineage::walk(&parent.name, &lookup)
                        .ordered
                        .iter()
                        .any(|name| name.is(handle))
            })
        })
    {
        return Err(error(
            "RunMat:ClassHandleIncompatible",
            "a handle-compatible class requires handle-compatible parents",
        ));
    }
    Ok(())
}
