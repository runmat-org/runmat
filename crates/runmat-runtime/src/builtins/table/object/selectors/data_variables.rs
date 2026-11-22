//! DataVariables name operands and the managed transform selector.
use super::*;
use crate::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
    HostTypedWorkspace,
};
use crate::execution::{CpuCooperationBudget, RootedValue};
use std::borrow::Cow;

/// Names can be supplied in an array of any shape. This is deliberately
/// distinct from a numeric or logical selector, which must be a vector.
#[derive(Clone, Copy)]
pub(super) enum DataVariableNames<'a> {
    Single(&'a Value),
    Strings(&'a [runmat_value::StringElement]),
    Cells(&'a [Value]),
}

impl<'a> DataVariableNames<'a> {
    pub(super) fn from_selector(value: &'a Value) -> Option<Self> {
        match value {
            Value::String(_) | Value::CharArray(_) => Some(Self::Single(value)),
            Value::StringArray(array) => Some(Self::Strings(array.data())),
            Value::Cell(array) => Some(Self::Cells(array.data())),
            _ => None,
        }
    }

    pub(super) fn len(self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Strings(values) => values.len(),
            Self::Cells(values) => values.len(),
        }
    }

    pub(super) fn name(self, index: usize) -> Cow<'a, Value> {
        match self {
            Self::Single(value) => {
                debug_assert_eq!(index, 0);
                Cow::Borrowed(value)
            }
            Self::Strings(values) => Cow::Owned(Value::String(values[index].clone())),
            Self::Cells(values) => Cow::Borrowed(&values[index]),
        }
    }
}

fn allocation(runtime: &RuntimeContext, cause: HostAllocationError) -> crate::RuntimeError {
    let mut error = host_allocation_runtime_error(
        Some(runtime),
        "RunMat:clip:AllocationFailed",
        "clip: DataVariables selection admission failed",
        cause,
    );
    error.gpu_gather_retry = crate::GpuGatherRetry::Never;
    error
}

pub(in crate::builtins::table) fn borrowed_text_equals(
    value: &Value,
    expected: &str,
    insensitive: bool,
) -> BuiltinResult<bool> {
    match value {
        Value::String(value) => value
            .as_str()
            .map(|value| {
                if insensitive {
                    value.eq_ignore_ascii_case(expected)
                } else {
                    value == expected
                }
            })
            .ok_or_else(|| invalid_variable("DataVariables: missing text is not a variable name")),
        Value::StringArray(value) if value.data().len() == 1 => value.data()[0]
            .as_str()
            .map(|value| {
                if insensitive {
                    value.eq_ignore_ascii_case(expected)
                } else {
                    value == expected
                }
            })
            .ok_or_else(|| invalid_variable("DataVariables: missing text is not a variable name")),
        Value::CharArray(value)
            if value.shape().iter().skip(2).all(|&extent| extent == 1)
                && value
                    .shape()
                    .iter()
                    .take(2)
                    .filter(|&&extent| extent > 1)
                    .count()
                    <= 1 =>
        {
            let fold = |unit: u16| {
                if insensitive && unit <= 127 {
                    (unit as u8).to_ascii_lowercase() as u16
                } else {
                    unit
                }
            };
            Ok(value
                .data()
                .iter()
                .map(|unit| fold(unit.raw()))
                .eq(expected.encode_utf16().map(fold)))
        }
        _ => Err(invalid_variable(
            "DataVariables: expected a text scalar or character vector",
        )),
    }
}

pub(in crate::builtins::table) struct DataVariableMask<'a> {
    names: &'a StringArray,
    bits: HostTypedWorkspace<u8>,
    receipt: HostAllocationReceipt,
}
impl DataVariableMask<'_> {
    pub(in crate::builtins::table) fn name(&self, index: usize) -> &str {
        self.names.data()[index]
            .as_str()
            .expect("validated variable name")
    }
    pub(in crate::builtins::table) fn selected(&self, index: usize) -> bool {
        self.bits.as_slice()[index] != 0
    }
    pub(in crate::builtins::table) async fn selected_count(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<usize> {
        let mut count = 0;
        let mut budget = runtime.cpu_cooperation();
        for &selected in self.bits.as_slice() {
            count += usize::from(selected != 0);
            step(runtime, self, &mut budget).await?;
        }
        Ok(count)
    }
    pub(in crate::builtins::table) fn checkpoint(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<()> {
        self.receipt
            .checkpoint(runtime)
            .map_err(|cause| allocation(runtime, cause))
    }
}

async fn step(
    runtime: &RuntimeContext,
    mask: &DataVariableMask<'_>,
    budget: &mut CpuCooperationBudget,
) -> BuiltinResult<()> {
    mask.checkpoint(runtime)?;
    budget
        .checkpoint(1)
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
    mask.checkpoint(runtime)
}

fn numeric_index(value: NumericScalar, width: usize) -> BuiltinResult<usize> {
    match value {
        NumericScalar::F64(value) => one_based_to_zero(value, width, "variable"),
        NumericScalar::F32(value) => one_based_to_zero(value as f64, width, "variable"),
        value => one_based_integer_to_zero(
            &value.into_int_value().expect("native integer"),
            width,
            "variable",
        ),
    }
}

async fn mark_name(
    runtime: &RuntimeContext,
    mask: &mut DataVariableMask<'_>,
    value: &Value,
    budget: &mut CpuCooperationBudget,
) -> BuiltinResult<()> {
    for index in 0..mask.names.data().len() {
        let found = borrowed_text_equals(value, mask.name(index), false)?;
        step(runtime, mask, budget).await?;
        if found {
            return mark_index(mask, index);
        }
    }
    Err(invalid_variable("DataVariables: unknown variable name"))
}
fn mark_index(mask: &mut DataVariableMask<'_>, index: usize) -> BuiltinResult<()> {
    if mask.bits.as_slice()[index] != 0 {
        return Err(invalid_variable(
            "DataVariables: duplicate variable selection",
        ));
    }
    mask.bits.as_mut_slice()[index] = 1;
    Ok(())
}

fn type_matches(selector: &Value, value: &Value) -> BuiltinResult<bool> {
    for kind in [
        "all",
        "numeric",
        "float",
        "floating",
        "integer",
        "logical",
        "string",
        "text",
        "cell",
        "datetime",
        "duration",
        "categorical",
        "table",
    ] {
        if borrowed_text_equals(selector, kind, true)? {
            return Ok(vartype_matches(value, kind));
        }
    }
    borrowed_text_equals(
        selector,
        crate::builtins::introspection::class_identity::class_name_view(value),
        true,
    )
}

pub(in crate::builtins::table) async fn managed_data_variable_mask<'a>(
    runtime: &RuntimeContext,
    selector: &Value,
    object: &'a ObjectInstance,
    check_owner: impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<DataVariableMask<'a>> {
    check_owner()?;
    let variables = table_variables_ref(object)?
        .ok_or_else(|| invalid_variable("DataVariables: missing variable storage"))?;
    let properties = match object
        .property(TABLE_PROPERTIES_FIELD)
        .or_else(|| object.property(PROPERTIES_MEMBER))
    {
        Some(Value::Struct(properties)) => properties,
        _ => {
            return Err(invalid_variable(
                "DataVariables: missing canonical variable-name metadata",
            ))
        }
    };
    let names = match properties.fields.get(VARIABLE_NAMES) {
        Some(Value::StringArray(names)) => names,
        _ => {
            return Err(invalid_variable(
                "DataVariables: canonical variable names require string-array storage",
            ))
        }
    };
    let width = names.data().len();
    if width != variables.fields.len() {
        return Err(invalid_variable(
            "DataVariables: variable-name count disagrees with storage",
        ));
    }
    let bytes = HostTypedWorkspace::<u8>::quoted_bytes(width)
        .map_err(|cause| allocation(runtime, cause))?;
    let receipt = HostAllocationReceipt::admit(
        Some(runtime),
        HostAllocationPlan::new(bytes, 0).map_err(|cause| allocation(runtime, cause))?,
    )
    .map_err(|cause| allocation(runtime, cause))?
    .ok_or_else(|| allocation(runtime, HostAllocationError::StaleAuthority))?;
    let bits = receipt
        .temporary_typed::<u8>(runtime, width)
        .map_err(|cause| allocation(runtime, cause))?;
    let mut mask = DataVariableMask {
        names,
        bits,
        receipt,
    };
    let mut budget = runtime.cpu_cooperation();
    for (index, name) in names.data().iter().enumerate() {
        let name = name
            .as_str()
            .ok_or_else(|| invalid_variable("DataVariables: missing variable name"))?;
        if !variables.fields.contains_key(name) {
            return Err(invalid_variable(
                "DataVariables: variable names disagree with storage",
            ));
        }
        for prior in &names.data()[..index] {
            if prior.as_str() == Some(name) {
                return Err(invalid_variable(
                    "DataVariables: duplicate variable-name metadata",
                ));
            }
            step(runtime, &mask, &mut budget).await?;
        }
        step(runtime, &mask, &mut budget).await?;
    }
    if matches!(
        selector,
        Value::String(_) | Value::CharArray(_) | Value::StringArray(_)
    ) && borrowed_text_equals(selector, ":", false).unwrap_or(false)
    {
        for index in 0..width {
            mask.bits.as_mut_slice()[index] = 1;
            step(runtime, &mask, &mut budget).await?;
        }
        return Ok(mask);
    }
    if selector.is_function_handle() {
        check_owner()?;
        let target = RootedValue::in_context(selector.clone(), runtime)?;
        let callable = RepeatableCallable::select_deferred_rooted(Some(runtime), target)?;
        for index in 0..width {
            let check = || {
                check_owner()?;
                mask.checkpoint(runtime)
            };
            check()?;
            let column = variables
                .fields
                .get(mask.name(index))
                .expect("validated variable name");
            let arguments = RootedValues::try_initialize_in_context(1, runtime, |_| {
                Ok::<_, crate::RuntimeError>(column.clone())
            })?;
            let chosen =
                invoke_data_variable_predicate(Some(runtime), &callable, arguments, check).await?;
            mask.bits.as_mut_slice()[index] = u8::from(chosen);
            step(runtime, &mask, &mut budget).await?;
        }
        return Ok(mask);
    }
    if let Some(names) = DataVariableNames::from_selector(selector) {
        for index in 0..names.len() {
            check_owner()?;
            mark_name(runtime, &mut mask, names.name(index).as_ref(), &mut budget).await?;
        }
        mask.checkpoint(runtime)?;
        return Ok(mask);
    }
    match selector {
        Value::Object(value) if value.is_class(runmat_types::standard::PATTERN) => {
            let source = pattern_source(value)
                .ok_or_else(|| invalid_variable("DataVariables: invalid pattern object"))?;
            let check = |mask: &DataVariableMask<'_>| {
                check_owner()?;
                mask.checkpoint(runtime)
            };
            let Some(pattern) = source
                .finite_whole(&mut WholePatternWork::new(
                    Some(runtime),
                    Some(&mut budget),
                    || check(&mask),
                ))
                .await?
            else {
                crate::context::host_allocation::require_unbounded_workspace(
                    Some(runtime),
                    "DataVariables",
                    "pattern compilation has no exact finite workspace owner",
                )?;
                // A policy change cannot upgrade this already-managed mask
                // to permission for unrestricted regex compilation.
                return Err(allocation(runtime, HostAllocationError::StaleAuthority));
            };
            for index in 0..width {
                let selected = {
                    let mut work =
                        WholePatternWork::new(Some(runtime), Some(&mut budget), || check(&mask));
                    pattern.matches(mask.name(index), &mut work).await?
                };
                mask.bits.as_mut_slice()[index] = u8::from(selected);
                step(runtime, &mask, &mut budget).await?;
            }
        }
        Value::Object(value) if value.is_class(VARTYPE_CLASS) => {
            let kind = value.property("Type");
            for index in 0..width {
                let column = variables
                    .fields
                    .get(mask.name(index))
                    .expect("validated variable name");
                mask.bits.as_mut_slice()[index] = u8::from(match kind {
                    Some(kind) => type_matches(kind, column)?,
                    None => true,
                });
                step(runtime, &mask, &mut budget).await?;
            }
        }
        Value::Bool(value) => {
            if *value {
                if width == 0 {
                    return Err(invalid_variable(
                        "DataVariables: logical true exceeds variable count",
                    ));
                }
                mark_index(&mut mask, 0)?;
            }
        }
        Value::LogicalArray(value) => {
            if value.shape.iter().filter(|&&extent| extent > 1).count() > 1
                || value.data.len() > width
            {
                return Err(invalid_variable(
                    "DataVariables: invalid logical selector geometry",
                ));
            }
            for (index, chosen) in value.data.iter().enumerate() {
                mask.bits.as_mut_slice()[index] = u8::from(*chosen != 0);
                step(runtime, &mask, &mut budget).await?;
            }
        }
        Value::Num(value) => mark_index(&mut mask, one_based_to_zero(*value, width, "variable")?)?,
        Value::Int(value) => mark_index(
            &mut mask,
            one_based_integer_to_zero(value, width, "variable")?,
        )?,
        Value::Tensor(value) => {
            if value.shape().iter().filter(|&&extent| extent > 1).count() > 1 {
                return Err(invalid_variable(
                    "DataVariables: numeric indices must be a vector",
                ));
            }
            for index in 0..value.len() {
                mark_index(
                    &mut mask,
                    numeric_index(
                        value
                            .numeric_value_at(index)
                            .expect("numeric index storage"),
                        width,
                    )?,
                )?;
                step(runtime, &mask, &mut budget).await?;
            }
        }
        _ => {
            return Err(invalid_variable(
                "DataVariables: unsupported variable selector",
            ))
        }
    }
    mask.checkpoint(runtime)?;
    Ok(mask)
}
