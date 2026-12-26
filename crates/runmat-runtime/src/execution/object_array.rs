//! One admitted ObjectArray destination. Borrowed source children
//! must remain rooted until publication. Checkpoints fence cancellation; index
//! initialization and class preparation are synchronous, not async work bounds.
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPlan,
        HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::{execution::RootedValue, RuntimeError};
use runmat_value::{
    BuiltinObjectArrayFamily, ObjectArray, ObjectArrayBuildError, ObjectArrayBuilder,
    PreparedObjectClassName, SelectedObjectClassFacts, SharedClassIdentity, SharedShape, Value,
};
use std::rc::Rc;
mod shape;
mod construction;
mod projection;
pub(crate) use construction::{Class, ObjectArrayConstruction};
pub(crate) use projection::{copy_source, select};
pub(crate) mod indices;
pub(crate) use shape::reshape;
#[cfg(test)]
mod tests;

/// Use the declarations retained by the value, even if the original
/// class file has since been shadowed on the search path.
pub(crate) fn require_array_class(value: &Value) -> Result<(), RuntimeError> {
    if let Some(facts) = crate::object::protocol::selected_receiver_facts(value)? {
        if facts
            .ancestry()
            .iter()
            .any(|base| base.is(runmat_types::standard::MIXIN_SCALAR))
        {
            return Err(crate::runtime_error::semantic_error(
                "ScalarClassArray",
                format!("Instances of {} must remain scalar", facts.class()),
            ));
        }
    }
    Ok(())
}

fn allocation(runtime: Option<&RuntimeContext>, source: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        runtime,
        "RunMat:ObjectArray:Allocation",
        "object array backing admission failed",
        source,
    )
}

pub(crate) fn is_current_builtin_layer_class(
    runtime: Option<&RuntimeContext>,
    class: &runmat_types::ClassIdentity,
) -> bool {
    runmat_types::standard::is_layer_array_class(class)
        && if let Some(runtime) = runtime {
            crate::class_registry::issue_builtin_class_in_context(runtime, class).is_some()
        } else {
            crate::class_registry::issue_builtin_class_ordinary(class).is_some()
        }
}
fn build_error(runtime: Option<&RuntimeContext>, source: ObjectArrayBuildError) -> RuntimeError {
    match source {
        ObjectArrayBuildError::Allocation(source) => allocation(runtime, source.into()),
        source => crate::runtime_error::semantic_error_with_source(
            "ObjectArrayConstruction",
            "object array construction failed",
            source,
        ),
    }
}

/// Concatenation and indexed assignment must agree on a declared ancestor.
/// Retained products prevent later search path changes from granting membership.
pub(crate) fn common_authored_class<'a>(
    values: impl Iterator<Item = &'a Value> + Clone,
) -> Result<Option<runmat_types::ClassIdentity>, RuntimeError> {
    use crate::object::protocol::selected_receiver_facts;
    fn count(value: &Value) -> usize {
        match value {
            Value::ObjectArray(array) if array.is_empty() => array.selected_provenance().len(),
            Value::ObjectArray(array) => array.len(),
            _ => 1,
        }
    }
    fn member(
        value: &Value,
        index: usize,
    ) -> Result<Option<Rc<SelectedObjectClassFacts>>, RuntimeError> {
        match value {
            Value::ObjectArray(array) if array.is_empty() => {
                if array.has_unselected_provenance() {
                    return Ok(None);
                }
                Ok(array.selected_provenance().get(index).cloned())
            }
            Value::ObjectArray(array) => selected_receiver_facts(&array.data()[index]),
            _ => selected_receiver_facts(value),
        }
    }
    let Some(first) = values.clone().next() else {
        return Ok(None);
    };
    let Some(facts) = member(first, 0)? else {
        return Ok(None);
    };
    let mixin = runmat_types::standard::MIXIN_HETEROGENEOUS.owned();
    'candidate: for candidate in facts.ancestry() {
        if candidate == &mixin || !facts.declarations().inherits_from(candidate, &mixin) {
            continue;
        }
        let Some(definition) = facts.declarations().class_declarations().get(candidate) else {
            continue;
        };
        for value in values.clone() {
            let Some(declared) = crate::object::indexing::class_name_from_base(value) else {
                return Ok(None);
            };
            let n = count(value);
            if n == 0 {
                return Ok(None);
            }
            for index in 0..n {
                let Some(item) = member(value, index)? else {
                    return Ok(None);
                };
                let view = crate::class_registry::checked_receiver_facts(&item)?;
                if !view.class_is_or_subclass(item.class(), declared)
                    || !view.class_is_or_subclass(declared, candidate)
                    || item.declarations().class_declarations().get(candidate) != Some(definition)
                {
                    continue 'candidate;
                }
            }
        }
        return Ok(Some(candidate.clone()));
    }
    Ok(None)
}
