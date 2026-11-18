//! Whole-container padding with canonical UTF16 and Cell page layouts.
use super::controls::{Options, Pattern};
use super::geometry::Plan;
use super::*;
use crate::context::host_allocation::HostAllocationPlan;
use crate::execution::RootedValue;
use runmat_value::{
    CellArray, CharArray, ExactArrayStorage, ExactArrayStorageBuilder, NumericDType, SharedShape,
    StringArray, StringElement, Utf16CodeUnit,
};

fn default_fill(value: Option<&Value>) -> bool {
    value.is_none() || matches!(value, Some(Value::Tensor(value)) if value.len()==0)
}
fn quote<T>(count: usize, rank: usize) -> Result<u64, HostAllocationError> {
    let raw = ExactArrayStorage::<T>::requested_bytes(count)?
        .checked_add(SharedShape::requested_bytes_for_rank(rank)?)
        .ok_or(HostAllocationError::Overflow)?;
    HostAllocationPlan::retained_exact_output_bytes(
        u64::try_from(raw).map_err(|_| HostAllocationError::Overflow)?,
        usize::from(count != 0) + 1,
    )
}
fn shape(runtime: Option<&RuntimeContext>, plan: &Plan<'_>) -> BuiltinResult<SharedShape> {
    plan.checkpoint(runtime)?;
    match &plan.receipt {
        Some(receipt) => {
            let permit = receipt
                .output_permit(runtime.expect("receipt has runtime"))
                .map_err(|cause| allocation(runtime, cause))?;
            SharedShape::new_admitted_from_slice(plan.shape(), &permit)
                .map_err(|cause| allocation(runtime, cause.into()))
        }
        None => Ok(SharedShape::new_unmanaged(plan.shape().to_vec())),
    }
}
// Value slots contain only clones of independently rooted source/fill values.
// Their original roots stay live until the completed container is rooted; no
// newly allocated GC identity can appear in this private initialized prefix.
enum Slots<T> {
    Exact(ExactArrayStorageBuilder<T>),
    Ordinary(Vec<T>),
}
impl<T> Slots<T> {
    fn new(runtime: Option<&RuntimeContext>, plan: &Plan<'_>) -> BuiltinResult<Self> {
        plan.checkpoint(runtime)?;
        match &plan.receipt {
            Some(receipt) => {
                let permit = receipt
                    .output_permit(runtime.expect("receipt has runtime"))
                    .map_err(|cause| allocation(runtime, cause))?;
                ExactArrayStorage::try_begin(plan.count, &permit)
                    .map(Self::Exact)
                    .map_err(|cause| allocation(runtime, cause.into()))
            }
            None => Ok(Self::Ordinary(Vec::with_capacity(plan.count))),
        }
    }
    fn push(&mut self, value: T) -> BuiltinResult<()> {
        match self {
            Self::Exact(values) => values
                .try_push(value)
                .map_err(|_| invalid("output exceeded its admitted element count")),
            Self::Ordinary(values) => {
                values.push(value);
                Ok(())
            }
        }
    }
    fn finish(self) -> BuiltinResult<ExactArrayStorage<T>> {
        match self {
            Self::Exact(values) => values
                .try_finish()
                .map_err(|_| invalid("output did not initialize every admitted element")),
            Self::Ordinary(values) => Ok(ExactArrayStorage::shared_unbounded(values)),
        }
    }
}

fn character_fill(value: Option<&Value>) -> BuiltinResult<Utf16CodeUnit> {
    if default_fill(value) {
        Ok(Utf16CodeUnit::from_raw(0))
    } else {
        crate::builtins::strings::core::char::scalar_code_unit(value.expect("custom fill"))
    }
}
fn validate_string_fill(value: Option<&Value>) -> BuiltinResult<()> {
    if default_fill(value) {
        return Ok(());
    }
    match value.expect("custom fill") {
        Value::String(_)=>Ok(()),
        Value::StringArray(value) if value.data().len()==1=>Ok(()),
        Value::CharArray(value) if value.rows==1 && value.shape().iter().skip(2).all(|&extent|extent==1)=>value.validate_layout().map_err(invalid),
        _=>Err(invalid("string FillValue currently requires a string scalar or character row vector; other scalar conversions remain unqualified")),
    }
}
fn admitted_string(
    runtime: Option<&RuntimeContext>,
    value: &StringElement,
) -> BuiltinResult<StringElement> {
    if value.is_missing() {
        return Ok(StringElement::Missing);
    }
    crate::call::argument_text::convert(&Value::String(value.clone()), runtime)
        .map(StringElement::Text)
}
fn string_fill(
    runtime: Option<&RuntimeContext>,
    value: Option<&Value>,
) -> BuiltinResult<StringElement> {
    if default_fill(value) {
        return Ok(StringElement::Missing);
    }
    match value.expect("validated custom string fill") {
        Value::String(value) => admitted_string(runtime, value),
        Value::StringArray(value) => admitted_string(runtime, &value.data()[0]),
        value @ Value::CharArray(_) => {
            crate::call::argument_text::convert(value, runtime).map(StringElement::Text)
        }
        _ => unreachable!("validated string fill"),
    }
}
fn validate_cell_fill(value: Option<&Value>) -> BuiltinResult<()> {
    if default_fill(value) {
        return Ok(());
    }
    match value.expect("custom fill") {Value::Cell(value) if value.data().len()==1=>value.validate_layout().map_err(invalid),_=>Err(invalid("cell FillValue currently requires a scalar cell; noncell fill conversion remains unqualified"))}
}
fn cell_fill(
    runtime: Option<&RuntimeContext>,
    value: Option<&Value>,
) -> BuiltinResult<RootedValue> {
    if !default_fill(value) {
        let Value::Cell(value) = value.expect("validated cell fill") else {
            unreachable!()
        };
        return RootedValue::in_optional_context(value.data()[0].clone(), runtime);
    }
    let retained = HostAllocationPlan::retained_tensor_bytes(NumericDType::F64, &[0, 0])
        .map_err(|cause| allocation(runtime, cause))?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(0, retained).map_err(|cause| allocation(runtime, cause))?,
    )
    .map_err(|cause| allocation(runtime, cause))?;
    let value = if let Some(receipt) = &receipt {
        let output = receipt
            .exact_output_tensor(
                runtime.expect("receipt has runtime"),
                NumericDType::F64,
                &[0, 0],
            )
            .map_err(|cause| allocation(runtime, cause))?;
        Value::Tensor(
            output
                .into_tensor()
                .map_err(|cause| allocation(runtime, cause.into()))?,
        )
    } else {
        Value::Tensor(runmat_value::Tensor::new(vec![], vec![0, 0]).map_err(invalid)?)
    };
    check(runtime, receipt.as_ref())?;
    RootedValue::in_optional_context(value, runtime)
}

pub(super) async fn evaluate(
    runtime: Option<&RuntimeContext>,
    value: &Value,
    target: &Value,
    options: Options<'_>,
) -> BuiltinResult<RootedValue> {
    let source = RootedValue::in_optional_context(value.clone(), runtime)?;
    let fill_owner = options
        .fill
        .map(|value| RootedValue::in_optional_context(value.clone(), runtime))
        .transpose()?;
    let fill_value = fill_owner.as_ref().map(RootedValue::value);
    let (input_shape, len, quote): (
        &[usize],
        usize,
        fn(usize, usize) -> Result<u64, HostAllocationError>,
    ) = match source.value() {
        Value::CharArray(value) => {
            value.validate_layout().map_err(invalid)?;
            character_fill(fill_value)?;
            (
                if value.shape().is_empty() {
                    &[0, 0]
                } else {
                    value.shape()
                },
                value.data().len(),
                quote::<Utf16CodeUnit>,
            )
        }
        Value::String(_) => {
            validate_string_fill(fill_value)?;
            (&[1, 1], 1, quote::<StringElement>)
        }
        Value::StringArray(value) => {
            value.validate_layout().map_err(invalid)?;
            validate_string_fill(fill_value)?;
            (value.shape(), value.data().len(), quote::<StringElement>)
        }
        Value::Cell(value) => {
            value.validate_layout().map_err(invalid)?;
            validate_cell_fill(fill_value)?;
            (
                if value.shape().is_empty() {
                    &[0, 0]
                } else {
                    value.shape()
                },
                value.data().len(),
                quote::<Value>,
            )
        }
        _ => return Err(invalid("expected character, string or cell input")),
    };
    let Some(plan) =
        super::geometry::prepare(runtime, input_shape, len, target, options, quote).await?
    else {
        return RootedValue::in_optional_context(source.value().clone(), runtime);
    };
    let output_shape = shape(runtime, &plan)?;
    let admitted = plan.receipt.is_some();
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let result = match source.value() {
        Value::CharArray(value) => {
            let fill = character_fill(fill_value)?;
            let mut output = Slots::new(runtime, &plan)?;
            for physical in 0..plan.count {
                let linear =
                    CharArray::column_major_position(output_shape[0], output_shape[1], physical)
                        .ok_or_else(|| invalid("invalid output character page geometry"))?;
                let input = plan.source_index(runtime, linear, &mut budget).await?;
                output.push(match input {
                    Some(input) => value
                        .column_major_value_at(input)
                        .ok_or_else(|| invalid("invalid source character page geometry"))?,
                    None => fill,
                })?;
            }
            let output = output.finish()?;
            Value::CharArray(
                if admitted {
                    CharArray::from_admitted(output, output_shape)
                } else {
                    CharArray::from_shared_storage(output, output_shape)
                }
                .map_err(invalid)?,
            )
        }
        Value::String(_) | Value::StringArray(_) => {
            let fill = string_fill(runtime, fill_value)?;
            let mut output = Slots::new(runtime, &plan)?;
            for linear in 0..plan.count {
                let input = plan.source_index(runtime, linear, &mut budget).await?;
                let value = match input {
                    Some(input) => admitted_string(
                        runtime,
                        match source.value() {
                            Value::String(value) => value,
                            Value::StringArray(value) => &value.data()[input],
                            _ => unreachable!(),
                        },
                    )?,
                    None => fill.clone(),
                };
                plan.checkpoint(runtime)?;
                output.push(value)?;
            }
            let output = output.finish()?;
            Value::StringArray(
                if admitted {
                    StringArray::from_admitted(output, output_shape)
                } else {
                    StringArray::from_shared_storage(output, output_shape)
                }
                .map_err(invalid)?,
            )
        }
        Value::Cell(value) => {
            let fill = if options.pattern == Pattern::Constant {
                Some(cell_fill(runtime, fill_value)?)
            } else {
                None
            };
            let mut output = Slots::new(runtime, &plan)?;
            for physical in 0..plan.count {
                let linear =
                    CharArray::column_major_position(output_shape[0], output_shape[1], physical)
                        .ok_or_else(|| invalid("invalid output cell page geometry"))?;
                let input = plan.source_index(runtime, linear, &mut budget).await?;
                output.push(match input {
                    Some(input) => value
                        .get_column_major(input)
                        .ok_or_else(|| invalid("invalid source cell page geometry"))?
                        .clone(),
                    None => fill
                        .as_ref()
                        .ok_or_else(|| invalid("nonconstant cell padding has no source element"))?
                        .value()
                        .clone(),
                })?;
            }
            let output = output.finish()?;
            let value = Value::Cell(
                if admitted {
                    CellArray::from_admitted(output, output_shape)
                } else {
                    CellArray::from_shared_storage(output, output_shape)
                }
                .map_err(invalid)?,
            );
            let result = RootedValue::in_optional_context(value, runtime)?;
            plan.checkpoint(runtime)?;
            return Ok(result);
        }
        _ => unreachable!("validated container input"),
    };
    let result = RootedValue::in_optional_context(result, runtime)?;
    plan.checkpoint(runtime)?;
    Ok(result)
}
