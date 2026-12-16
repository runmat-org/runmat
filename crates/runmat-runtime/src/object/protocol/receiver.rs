use std::future::Future;

use runmat_gc_api::{Trace, Tracer};
use runmat_value::Value;

use super::{ObjectAccessContext, ObjectProtocol, ProtocolResolution};
use crate::execution::RootedValue;
use crate::object::indexing::ObjectSubscriptPath;
use crate::runtime_error::semantic_error;
use crate::RuntimeError;

#[derive(Clone, Debug)]
pub struct PreparedSubscriptReceiver {
    receiver: RootedValue,
    end: ProtocolResolution,
}

impl PreparedSubscriptReceiver {
    pub fn receiver(&self) -> &Value {
        &self.receiver
    }
}

impl Trace for PreparedSubscriptReceiver {
    fn trace(&self, tracer: &mut dyn Tracer) {
        self.receiver.value().trace(tracer);
    }
}

pub fn prepare_subscript_receiver(
    root: Value,
    materialized_prefix: Option<ObjectSubscriptPath>,
    access: ObjectAccessContext,
) -> impl Future<Output = Result<PreparedSubscriptReceiver, RuntimeError>> {
    let runtime = crate::context::legacy::active();
    async move {
        prepare_subscript_receiver_with_context(runtime.as_ref(), root, materialized_prefix, access)
            .await
    }
}

pub fn prepare_subscript_receiver_in_context<'runtime>(
    runtime: &'runtime crate::context::RuntimeContext,
    root: Value,
    materialized_prefix: Option<ObjectSubscriptPath>,
    access: ObjectAccessContext,
) -> impl Future<Output = Result<PreparedSubscriptReceiver, RuntimeError>> + use<'runtime> {
    prepare_subscript_receiver_with_context(Some(runtime), root, materialized_prefix, access)
}

/// Borrow the prepared destination's proof through the canonical path owner.
pub(crate) fn prepare_subscript_receiver_with_borrowed_access<'a>(
    runtime: &'a crate::context::RuntimeContext,
    root: Value,
    materialized_prefix: Option<ObjectSubscriptPath>,
    access: &'a ObjectAccessContext,
) -> impl Future<Output = Result<PreparedSubscriptReceiver, RuntimeError>> + 'a {
    super::context::scope(
        Some(runtime),
        prepare_subscript_receiver_in_scope(Some(runtime), root, materialized_prefix, access),
    )
}

fn prepare_subscript_receiver_with_context<'runtime>(
    runtime: Option<&'runtime crate::context::RuntimeContext>,
    root: Value,
    materialized_prefix: Option<ObjectSubscriptPath>,
    access: ObjectAccessContext,
) -> impl Future<Output = Result<PreparedSubscriptReceiver, RuntimeError>> + use<'runtime> {
    let work = async move {
        prepare_subscript_receiver_in_scope(runtime, root, materialized_prefix, &access).await
    };
    super::context::scope(runtime, work)
}

async fn prepare_subscript_receiver_in_scope(
    runtime: Option<&crate::context::RuntimeContext>,
    root: Value,
    materialized_prefix: Option<ObjectSubscriptPath>,
    access: &ObjectAccessContext,
) -> Result<PreparedSubscriptReceiver, RuntimeError> {
    let _root = match runtime {
        Some(context) => crate::execution::RootedValueLease::for_values_iterator_in_context(
            std::iter::once(&root),
            context,
        )?,
        None => crate::execution::RootedValueLease::for_values(std::iter::once(&root))
            .map_err(|error| error.into_runtime_error())?,
    };
    let receiver = match materialized_prefix {
        Some(prefix) => {
            super::path_execution::read_single_with_borrowed_access(runtime, root, prefix, access)
                .await?
        }
        None => RootedValue::in_optional_context(root, runtime)?,
    };
    let end = super::resolve_object_protocol(&receiver, ObjectProtocol::End, access)?;
    Ok(PreparedSubscriptReceiver { receiver, end })
}

pub fn resolve_subscript_end<'prepared>(
    prepared: &'prepared PreparedSubscriptReceiver,
    component_index: usize,
    component_count: usize,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'prepared> {
    let runtime = crate::context::legacy::active();
    async move {
        resolve_subscript_end_with_context(
            runtime.as_ref(),
            prepared,
            component_index,
            component_count,
        )
        .await
    }
}

pub fn resolve_subscript_end_in_context<'runtime, 'prepared>(
    runtime: &'runtime crate::context::RuntimeContext,
    prepared: &'prepared PreparedSubscriptReceiver,
    component_index: usize,
    component_count: usize,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'runtime, 'prepared> {
    resolve_subscript_end_with_context(Some(runtime), prepared, component_index, component_count)
}

fn resolve_subscript_end_with_context<'runtime, 'prepared>(
    runtime: Option<&'runtime crate::context::RuntimeContext>,
    prepared: &'prepared PreparedSubscriptReceiver,
    component_index: usize,
    component_count: usize,
) -> impl Future<Output = Result<RootedValue, RuntimeError>> + use<'runtime, 'prepared> {
    let work = resolve_subscript_end_in_scope(runtime, prepared, component_index, component_count);
    super::context::scope(runtime, work)
}

async fn resolve_subscript_end_in_scope(
    runtime: Option<&crate::context::RuntimeContext>,
    prepared: &PreparedSubscriptReceiver,
    component_index: usize,
    component_count: usize,
) -> Result<RootedValue, RuntimeError> {
    if let Some(method) = &prepared.end {
        return super::invoke_prepared_object_end_with_context(
            runtime,
            method,
            prepared.receiver.value().clone(),
            component_index,
            component_count,
        )
        .await;
    }
    let shape = crate::builtins::common::shape::stored_dimensions_borrowed(&prepared.receiver);
    let extent = crate::indexing::shape::selector_extent(&shape, component_count, component_index)?;
    RootedValue::new(exact_double(extent)?).map_err(|error| error.into_runtime_error())
}

fn exact_double(value: usize) -> Result<Value, RuntimeError> {
    let value = u64::try_from(value)
        .map_err(|_| semantic_error("ObjectEndIndexOverflow", "object end extent is too large"))?;
    if value > (1u64 << 53) {
        return Err(semantic_error(
            "ObjectEndIndexOverflow",
            "object end extent exceeds exact double range",
        ));
    }
    Ok(Value::Num(value as f64))
}

#[cfg(test)]
mod tests;
