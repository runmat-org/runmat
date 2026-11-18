//! Pad whole structure elements through canonical field-column construction.
use super::controls::{Options, Pattern};
use super::*;
use crate::context::host_allocation::{HostAllocationPlan, HostTypedWorkspace};
use crate::execution::RootedValue;
use runmat_value::{StructArray, StructValue};

#[derive(Clone, Copy)]
enum Source<'a> {
    Scalar(&'a StructValue),
    Array(&'a StructArray),
}
impl<'a> Source<'a> {
    fn new(value: &'a Value) -> BuiltinResult<Self> {
        match value {
            Value::Struct(value) => Ok(Self::Scalar(value)),
            Value::StructArray(value) => Ok(Self::Array(value)),
            _ => Err(invalid("expected structure input")),
        }
    }
    fn shape(self) -> &'a [usize] {
        match self {
            Self::Scalar(_) => &[1, 1],
            Self::Array(value) => value.shape(),
        }
    }
    fn len(self) -> usize {
        match self {
            Self::Scalar(_) => 1,
            Self::Array(value) => value.len(),
        }
    }
    fn fields(self) -> usize {
        match self {
            Self::Scalar(value) => value.fields.len(),
            Self::Array(value) => value.field_names().len(),
        }
    }
    fn name(self, index: usize) -> &'a str {
        match self {
            Self::Scalar(value) => value.fields.get_index(index).expect("field ordinal").0,
            Self::Array(value) => value.field_names().nth(index).expect("field ordinal"),
        }
    }
    fn names(self) -> impl ExactSizeIterator<Item = &'a str> + Clone {
        (0..self.fields()).map(move |index| self.name(index))
    }
    fn field(self, name: &str, index: usize) -> Option<&'a Value> {
        match self {
            Self::Scalar(value) if index == 0 => value.fields.get(name),
            Self::Array(value) => value
                .field_values(name)
                .and_then(|values| values.get(index)),
            _ => None,
        }
    }
}
enum Indices {
    Exact(HostTypedWorkspace<usize>),
    Ordinary(Vec<usize>),
}
impl Indices {
    fn values(&self) -> &[usize] {
        match self {
            Self::Exact(value) => value.as_slice(),
            Self::Ordinary(value) => value,
        }
    }
    fn values_mut(&mut self) -> &mut [usize] {
        match self {
            Self::Exact(value) => value.as_mut_slice(),
            Self::Ordinary(value) => value,
        }
    }
}
pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: Options<'_>,
) -> BuiltinResult<RootedValue> {
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    let authority = || match &owner {
        Some(owner) => owner
            .check(runtime.expect("owner has runtime"))
            .map_err(|cause| allocation(runtime, cause)),
        None => check(runtime, None),
    };
    authority()?;
    let source = RootedValue::in_optional_context(value.clone(), runtime)?;
    let fill = options
        .fill
        .map(|value| RootedValue::in_optional_context(value.clone(), runtime))
        .transpose()?;
    let input = Source::new(source.value())?;
    let custom = match fill.as_ref().map(RootedValue::value) {
        None => None,
        Some(Value::Tensor(value)) if value.len() == 0 => None,
        Some(Value::Struct(value)) => Some(value),
        _ => {
            return Err(invalid(
                "structure FillValue must be a scalar structure with matching fields, or []",
            ))
        }
    };
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    if let Some(custom) = custom {
        if custom.fields.len() != input.fields() {
            return Err(invalid("structure fill field count must match the input"));
        }
        for name in input.names() {
            authority()?;
            if !custom.fields.contains_key(name) {
                return Err(invalid("structure fill field names must match the input"));
            }
            if let Some(budget) = &mut budget {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            authority()?;
        }
    }
    let Some(plan) = super::geometry::prepare(
        runtime,
        input.shape(),
        input.len(),
        target,
        options,
        |_, _| Ok(0),
    )
    .await?
    else {
        return RootedValue::in_optional_context(source.value().clone(), runtime);
    };
    authority()?;
    if input.fields() == 0 || plan.count == 0 {
        let result = crate::execution::structure::construct_generated_structure(
            runtime,
            input.names(),
            plan.shape(),
            |_, _| Err(invalid("empty structure initializer was called")),
        )?;
        plan.checkpoint(runtime)?;
        authority()?;
        return Ok(result);
    }
    let bytes = HostTypedWorkspace::<usize>::quoted_bytes(plan.count)
        .map_err(|cause| allocation(runtime, cause))?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(bytes, 0).map_err(|cause| allocation(runtime, cause))?,
    )
    .map_err(|cause| allocation(runtime, cause))?;
    plan.checkpoint(runtime)?;
    authority()?;
    let mut indices = match &receipt {
        Some(receipt) => Indices::Exact(
            receipt
                .temporary_typed::<usize>(runtime.expect("receipt has runtime"), plan.count)
                .map_err(|cause| allocation(runtime, cause))?,
        ),
        None => {
            check(runtime, None)?;
            Indices::Ordinary(vec![0usize; plan.count])
        }
    };
    let mut needs_fill = false;
    for index in 0..plan.count {
        check(runtime, receipt.as_ref())?;
        let input = plan.source_index(runtime, index, &mut budget).await?;
        needs_fill |= input.is_none();
        indices.values_mut()[index] = input.unwrap_or(usize::MAX);
        check(runtime, receipt.as_ref())?;
        authority()?;
    }
    if needs_fill && options.pattern != Pattern::Constant {
        return Err(invalid(
            "nonconstant structure padding lost its source element",
        ));
    }
    let default = if needs_fill && custom.is_none() {
        Some(RootedValue::in_optional_context(
            crate::aggregate::structure::operations::empty_numeric_in_context(runtime)?,
            runtime,
        )?)
    } else {
        None
    };
    plan.checkpoint(runtime)?;
    check(runtime, receipt.as_ref())?;
    authority()?;
    let result = crate::execution::structure::construct_generated_structure(
        runtime,
        input.names(),
        plan.shape(),
        |name, index| {
            let selected = indices.values()[index];
            if selected != usize::MAX {
                return input
                    .field(name, selected)
                    .ok_or_else(|| invalid("structure input lost a selected field"));
            }
            if let Some(custom) = custom {
                return custom
                    .fields
                    .get(name)
                    .ok_or_else(|| invalid("structure fill lost a matching field"));
            }
            default
                .as_ref()
                .map(RootedValue::value)
                .ok_or_else(|| invalid("structure padding requires a fill value"))
        },
    )?;
    plan.checkpoint(runtime)?;
    check(runtime, receipt.as_ref())?;
    authority()?;
    Ok(result)
}
