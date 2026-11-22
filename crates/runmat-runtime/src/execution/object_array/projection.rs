//! Identity-preserving projections into admitted successor slot generations.
use super::*;
/// Identity-preserving successor slots; source roots cover borrowed children
/// until the successor has its own published registration.
pub(crate) fn copy_source(
    source: &ObjectArray,
    runtime: Option<&RuntimeContext>,
) -> Result<RootedValue, RuntimeError> {
    let _roots = crate::execution::structure::replacement::lease(
        &Value::ObjectArray(source.clone()),
        runtime,
    )?;
    let mut output = ObjectArrayConstruction::new_retaining_shape(
        runtime,
        Class::from_array(source),
        source.len(),
        source.shape_owner(),
        source.selected_provenance().iter(),
        source.has_unselected_provenance(),
    )?;
    for value in source.data() {
        output.push(value.clone())?;
    }
    output.finish()
}

pub(crate) fn select(
    source: &ObjectArray,
    indices: impl Iterator<Item = usize> + Clone,
    shape: &[usize],
    runtime: Option<&RuntimeContext>,
) -> Result<RootedValue, RuntimeError> {
    let _roots = crate::execution::structure::replacement::lease(
        &Value::ObjectArray(source.clone()),
        runtime,
    )?;
    let count = indices.clone().count();
    let family = source.builtin_family_for_projection();
    let needs_provenance = count == 0 && family.is_none();
    let capacity = if needs_provenance {
        source
            .len()
            .checked_add(source.selected_provenance().len())
            .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?
    } else {
        0
    };
    let class = if let Some(family) = family {
        let class = if count == 0 {
            family
                .leaf_class(source.class_name())
                .unwrap_or(family.root())
        } else {
            family
                .common_class(indices.clone().map(|index| source.data().get(index)))
                .ok_or_else(|| {
                    crate::runtime_error::semantic_error(
                        "IndexOutOfBounds",
                        "Object array selection is out of bounds or contains an invalid class",
                    )
                })?
        };
        Class::BuiltinFamily(family, class)
    } else {
        Class::Owner(source.class_name_owner())
    };
    let mut output = ObjectArrayConstruction::with_capacity(
        runtime,
        class,
        count,
        shape,
        capacity,
        source.has_unselected_provenance(),
    )?;
    if needs_provenance {
        for facts in source.selected_provenance() {
            output.push_provenance(facts.clone())?;
        }
        for child in source.data() {
            output.checkpoint()?;
            match crate::object::protocol::selected_receiver_facts(child)? {
                Some(facts) => output.push_provenance(facts)?,
                None => output.mark_unselected(),
            }
        }
    }
    for index in indices {
        let child = source.data().get(index).ok_or_else(|| {
            crate::runtime_error::semantic_error(
                "IndexOutOfBounds",
                "Object array index is out of bounds",
            )
        })?;
        output.push(child.clone())?;
    }
    output.finish()
}
