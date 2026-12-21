//! Lazily initialize a constant on its first read in each execution environment.
use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult};
use runmat_value::{ObjectInstance, Value};
use std::collections::HashMap;
use uuid::Uuid;

#[derive(Default)]
pub struct Values(HashMap<Uuid, Option<RootedValue>>);

impl std::fmt::Debug for Values {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Values")
            .field("entries", &self.0.len())
            .finish_non_exhaustive()
    }
}

impl Values {
    /// A thread worker owns the values across its successive host sessions.
    pub fn swap_with(&mut self, runtime: &RuntimeContext) {
        std::mem::swap(self, &mut *runtime.state().pool_constants.borrow_mut());
    }
}

fn identity(object: &ObjectInstance) -> Option<Uuid> {
    Uuid::parse_str(object.properties().get("InitializerID")?.string_text()?).ok()
}

pub(crate) fn valid_fields(object: &ObjectInstance) -> bool {
    match object.properties().get("Value") {
        Some(target) if target.is_function_handle() => identity(object).is_some(),
        Some(_) => object.properties().len() == 1,
        None => false,
    }
}

struct Pending<'a>(&'a RuntimeContext, Uuid);
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        // Failed or cancelled initializers must be retryable.
        let mut values = self.0.state().pool_constants.borrow_mut();
        if matches!(values.0.get(&self.1), Some(None)) {
            values.0.remove(&self.1);
        }
    }
}

pub(super) async fn get(runtime: &RuntimeContext, object: &ObjectInstance) -> BuiltinResult<Value> {
    let props = object.properties();
    let target = props.get("Value").ok_or_else(|| {
        crate::runtime_error::semantic_error("ConstantMissingValue", "The constant has no value")
    })?;
    let Some(id) = identity(object) else {
        return Ok(target.clone());
    };
    {
        let mut values = runtime.state().pool_constants.borrow_mut();
        if let Some(entry) = values.0.get(&id) {
            return entry.as_ref().map(|r| r.value().clone()).ok_or_else(|| {
                crate::runtime_error::semantic_error(
                    "ConstantRecursiveInitialization",
                    "A constant cannot read itself during initialization",
                )
            });
        }
        values.0.insert(id, None);
    }
    let _pending = Pending(runtime, id);
    let args = crate::call::BuiltinArguments::from_borrowed(&[], Some(runtime))?;
    let result = crate::call::feval::invoke_retained(Some(runtime), target.clone(), args, 1, None)
        .await?
        .try_into_single()?;
    let value = result.value().clone();
    runtime
        .state()
        .pool_constants
        .borrow_mut()
        .0
        .insert(id, Some(result));
    Ok(value)
}
