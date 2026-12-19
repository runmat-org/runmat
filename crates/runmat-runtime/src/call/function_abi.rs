//! Executor-neutral function-entry and function-output semantics.

use crate::builtins::common::validation;
use crate::object::cell::expand_all_cell_values;
use crate::runtime_error::semantic_error;
use crate::RuntimeError;
use runmat_types::{
    FunctionArgDefaultValue, FunctionArgDim, FunctionArgSizeSpec, FunctionArgValidationLiteral,
    FunctionArgValidator, FunctionInputTarget,
};
use runmat_value::{CellArray, IntValue, Tensor, Value};
mod retained;
pub use retained::{prepare_function_inputs_for_targets_rooted, prepare_function_inputs_rooted};

/// Borrowed semantic contract for one fixed function input.
///
/// Executors project their local/binding identity to a fixed-input index and
/// borrow the shared constraint vocabulary; Runtime owns the behavior.
#[derive(Clone, Copy, Debug)]
pub struct FunctionInputSpec<'a> {
    pub input_index: usize,
    pub size: Option<&'a FunctionArgSizeSpec>,
    pub class_name: Option<&'a str>,
    pub validators: &'a [FunctionArgValidator],
    pub default_value: Option<&'a FunctionArgDefaultValue>,
}

#[derive(Clone, Debug)]
pub struct PreparedFunctionInputs {
    /// In declaration order. The executor's separate target layout
    /// distinguishes an ignored input from an omitted, unassigned binding.
    pub fixed: runmat_value::ExactArrayStorage<Option<Value>>,
    pub varargin: Option<CellArray>,
    pub nargin: usize,
    // Physical final slots/varargin retire before the original root forest.
    _sources: crate::call::BuiltinArguments,
}

impl PreparedFunctionInputs {
    /// Retain the original supplied argument owner for a direct invocation
    /// ABI. Ignored positions do not use the fixed local storage.
    pub fn retain_supplied_arguments(&self) -> crate::call::BuiltinArguments {
        self._sources.fork()
    }
}

pub fn prepare_function_inputs(
    function_name: &str,
    supplied: &[Value],
    fixed_input_count: usize,
    accepts_varargin: bool,
    specs: &[FunctionInputSpec<'_>],
) -> Result<PreparedFunctionInputs, RuntimeError> {
    let preparation = prepare_function_inputs_async(
        function_name,
        supplied,
        fixed_input_count,
        accepts_varargin,
        specs,
    );
    #[cfg(not(target_arch = "wasm32"))]
    {
        pollster::block_on(preparation)
    }
    #[cfg(target_arch = "wasm32")]
    {
        futures::executor::block_on(preparation)
    }
}

pub async fn prepare_function_inputs_async(
    function_name: &str,
    supplied: &[Value],
    fixed_input_count: usize,
    accepts_varargin: bool,
    specs: &[FunctionInputSpec<'_>],
) -> Result<PreparedFunctionInputs, RuntimeError> {
    let context = crate::context::legacy::active();
    let values = match context.as_ref() {
        Some(runtime) => crate::execution::RootedValues::try_initialize_in_context(
            supplied.len(),
            runtime,
            |index| Ok::<_, crate::RuntimeError>(supplied[index].clone()),
        )?,
        None => crate::execution::RootedValues::new(supplied.to_vec())
            .map_err(|error| error.into_runtime_error())?,
    };
    prepare_function_inputs_rooted(
        function_name,
        values.into(),
        fixed_input_count,
        accepts_varargin,
        specs,
        context.as_ref(),
    )
    .await
}

/// Compatibility for callers that already own an ordinary Vec. Contextual
/// publication adopts its physical backing; selected rooted entries never
/// shed their existing exact owner into this adapter.
pub async fn prepare_function_inputs_owned(
    function_name: &str,
    supplied: Vec<Value>,
    fixed_input_count: usize,
    accepts_varargin: bool,
    specs: &[FunctionInputSpec<'_>],
) -> Result<PreparedFunctionInputs, RuntimeError> {
    let context = crate::context::legacy::active();
    let supplied = match context.as_ref() {
        Some(runtime) => crate::execution::RootedValues::in_context(supplied, runtime)?,
        None => crate::execution::RootedValues::new(supplied)
            .map_err(|error| error.into_runtime_error())?,
    };
    prepare_function_inputs_rooted(
        function_name,
        supplied.into(),
        fixed_input_count,
        accepts_varargin,
        specs,
        context.as_ref(),
    )
    .await
}

pub fn collect_function_outputs(
    function_name: &str,
    fixed_outputs: &[Value],
    varargout: Option<&Value>,
    requested_outputs: usize,
) -> Result<Vec<Value>, RuntimeError> {
    if requested_outputs > fixed_outputs.len() && varargout.is_none() {
        return Err(semantic_error(
            "TooManyOutputs",
            format!(
                "semantic function {function_name} expected {} outputs, got {requested_outputs}",
                fixed_outputs.len()
            ),
        ));
    }
    let mut values = fixed_outputs
        .iter()
        .take(requested_outputs)
        .cloned()
        .collect::<Vec<_>>();
    if values.len() < requested_outputs {
        if let Some(varargout) = varargout {
            let expanded = match varargout {
                Value::Cell(cell) => expand_all_cell_values(cell)?,
                _ => Vec::new(),
            };
            let available = expanded.len();
            values.extend(expanded.into_iter().take(requested_outputs - values.len()));
            if values.len() < requested_outputs {
                let needed = requested_outputs - fixed_outputs.len();
                return Err(semantic_error(
                    "VarargoutMismatch",
                    format!(
                        "Function '{function_name}' returned {available} varargout values, {needed} requested"
                    ),
                ));
            }
        }
    }
    values.resize(requested_outputs, Value::Num(0.0));
    Ok(values)
}

fn default_value(default: &FunctionArgDefaultValue) -> Value {
    match default {
        FunctionArgDefaultValue::Number(value) => Value::Num(*value),
        FunctionArgDefaultValue::Integer(value) => Value::Int(IntValue::from(value)),
        FunctionArgDefaultValue::Bool(value) => Value::Bool(*value),
        FunctionArgDefaultValue::String(value) => Value::string(value.clone()),
        FunctionArgDefaultValue::EmptyArray => Value::Tensor(
            Tensor::new(Vec::new(), vec![0, 0]).expect("empty default tensor is always valid"),
        ),
    }
}

async fn validate_input(
    function_name: &str,
    input_index: usize,
    value: &mut Value,
    spec: &FunctionInputSpec<'_>,
) -> Result<(), RuntimeError> {
    if let Some(size) = spec.size {
        let (rows, columns) = validation::value_shape_2d(value);
        let matches = |r, c| dim_matches(&size.rows, r) && dim_matches(&size.cols, c);
        if !matches(rows, columns) && matches(columns, rows) && validation::value_is_vector(value)?
        {
            // Argument declarations may reorient a vector before validators
            // run. Reshaping preserves the element order and complex signs.
            *value = crate::builtins::array::shape::reshape::reshape_value(
                value.clone(),
                &[columns, rows],
            )?;
        } else if !matches(rows, columns) {
            return Err(semantic_error(
                "ArgumentValidationSize",
                format!(
                    "Function '{function_name}' argument #{} failed size validation",
                    input_index + 1
                ),
            ));
        }
    }
    if let Some(class_name) = spec.class_name {
        if !validation::value_matches_class(value, class_name) {
            return Err(semantic_error(
                "ArgumentValidationClass",
                format!(
                    "Function '{function_name}' argument #{} failed class validation (expected {class_name})",
                    input_index + 1
                ),
            ));
        }
    }
    for validator in spec.validators {
        if !validator_passes(value, validator).await? {
            let error = semantic_error(
                "ArgumentValidationFunction",
                format!(
                    "Function '{function_name}' argument #{} failed {} validation",
                    input_index + 1,
                    validator_name(validator)
                ),
            );
            return Err(crate::runtime_error::matlab_error(
                error,
                &format!("validators:{}", validator_name(validator)),
            ));
        }
    }
    Ok(())
}

fn dim_matches(dim: &FunctionArgDim, actual: usize) -> bool {
    matches!(dim, FunctionArgDim::Any)
        || matches!(dim, FunctionArgDim::Exact(expected) if *expected == actual)
}

async fn validator_passes(
    value: &Value,
    validator: &FunctionArgValidator,
) -> Result<bool, RuntimeError> {
    use FunctionArgValidator as V;
    Ok(match validator {
        V::A(names) => validation::must_be_a(value, names.clone())?,
        V::Column => validation::value_is_column(value),
        V::Finite => {
            validation::ensure_resident_extension(
                value,
                &runmat_builtins::MUST_BE_FINITE_RESIDENT_EXTENSION,
                "mustBeFinite",
            )?;
            validation::value_is_finite_async(value).await?
        }
        V::Float => validation::value_is_float(value),
        V::Folder => validation::value_is_folder_async(value)
            .await
            .unwrap_or(false),
        V::File => validation::value_is_file_async(value)
            .await
            .unwrap_or(false),
        V::NumericOrLogical => validation::value_is_numeric_or_logical(value),
        V::Numeric => validation::value_is_numeric(value),
        V::Text => validation::value_is_text(value),
        V::TextScalar => validation::value_is_text_scalar(value),
        V::NonzeroLengthText => validation::value_is_nonzero_length_text(value),
        V::Nonempty => !validation::value_is_empty(value),
        V::ScalarOrEmpty => validation::value_is_scalar_or_empty(value),
        V::Real => validation::value_is_real_async(value).await?,
        V::Integer => {
            validation::ensure_resident_extension(
                value,
                &runmat_builtins::MUST_BE_INTEGER_RESIDENT_EXTENSION,
                "mustBeInteger",
            )?;
            validation::value_is_integer_async(value).await?
        }
        V::Vector { allow_all_empties } => {
            validation::value_satisfies_vector_validator(value, *allow_all_empties)?
        }
        V::Positive => validation::value_is_positive_async(value).await?,
        V::Negative => validation::value_is_negative_async(value).await?,
        V::Nonnegative => validation::value_is_nonnegative_async(value).await?,
        V::Nonmissing => validation::value_is_nonmissing_async(value).await?,
        V::NonNan => {
            validation::ensure_resident_extension(
                value,
                &runmat_builtins::MUST_BE_NON_NAN_RESIDENT_EXTENSION,
                "mustBeNonNan",
            )?;
            validation::value_is_non_nan_async(value).await?
        }
        V::Nonzero => {
            validation::ensure_resident_extension(
                value,
                &runmat_builtins::MUST_BE_NONZERO_RESIDENT_EXTENSION,
                "mustBeNonzero",
            )?;
            validation::value_is_nonzero_async(value).await?
        }
        V::Nonpositive => validation::value_is_nonpositive_async(value).await?,
        V::Nonsparse => validation::value_satisfies_nonsparse_validator(value).unwrap_or(false),
        V::Sparse => validation::value_satisfies_sparse_validator(value).unwrap_or(false),
        V::ValidVariableName => validation::isvarname_value(value),
        V::UnderlyingType(names) => {
            validation::value_underlying_type_matches(value, names.clone())?
        }
        V::Member(literals) => {
            let allowed = literals.iter().map(literal_atom).collect::<Vec<_>>();
            validation::value_is_member_atoms_async(value, &allowed).await?
        }
        V::InRange(lower, upper, inclusivity) => {
            validation::value_is_in_range_documented_async(
                value,
                &Value::Num(*lower),
                &Value::Num(*upper),
                validation::RangeInclusivity {
                    lower: inclusivity.lower,
                    upper: inclusivity.upper,
                },
            )
            .await?
        }
        V::GreaterThanOrEqual(threshold) => {
            validation::value_is_greater_than_or_equal_values_async(value, &Value::Num(*threshold))
                .await?
        }
        V::LessThanOrEqual(threshold) => {
            validation::value_is_less_than_or_equal_values_async(value, &Value::Num(*threshold))
                .await?
        }
        V::GreaterThan(threshold) => {
            validation::value_is_greater_than_values_async(value, &Value::Num(*threshold)).await?
        }
        V::LessThan(threshold) => {
            validation::value_is_less_than_values_async(value, &Value::Num(*threshold)).await?
        }
    })
}

fn literal_atom(literal: &FunctionArgValidationLiteral) -> validation::ValidationAtom {
    match literal {
        FunctionArgValidationLiteral::Number(value) => validation::ValidationAtom::Number(*value),
        FunctionArgValidationLiteral::Integer(value) => {
            validation::ValidationAtom::Integer(IntValue::from(value))
        }
        FunctionArgValidationLiteral::Text(value) => {
            validation::ValidationAtom::Text(value.clone())
        }
        FunctionArgValidationLiteral::Bool(value) => validation::ValidationAtom::Bool(*value),
    }
}

fn validator_name(validator: &FunctionArgValidator) -> &'static str {
    use FunctionArgValidator as V;
    match validator {
        V::A(_) => "mustBeA",
        V::Column => "mustBeColumn",
        V::Finite => "mustBeFinite",
        V::Float => "mustBeFloat",
        V::Folder => "mustBeFolder",
        V::File => "mustBeFile",
        V::NumericOrLogical => "mustBeNumericOrLogical",
        V::Numeric => "mustBeNumeric",
        V::Text => "mustBeText",
        V::TextScalar => "mustBeTextScalar",
        V::NonzeroLengthText => "mustBeNonzeroLengthText",
        V::Nonempty => "mustBeNonempty",
        V::ScalarOrEmpty => "mustBeScalarOrEmpty",
        V::Real => "mustBeReal",
        V::Integer => "mustBeInteger",
        V::Vector { .. } => "mustBeVector",
        V::Positive => "mustBePositive",
        V::Negative => "mustBeNegative",
        V::Nonnegative => "mustBeNonnegative",
        V::Nonmissing => "mustBeNonmissing",
        V::NonNan => "mustBeNonNan",
        V::Nonzero => "mustBeNonzero",
        V::Nonpositive => "mustBeNonpositive",
        V::Nonsparse => "mustBeNonsparse",
        V::Sparse => "mustBeSparse",
        V::ValidVariableName => "mustBeValidVariableName",
        V::UnderlyingType(_) => "mustBeUnderlyingType",
        V::Member(_) => "mustBeMember",
        V::InRange(_, _, _) => "mustBeInRange",
        V::GreaterThanOrEqual(_) => "mustBeGreaterThanOrEqual",
        V::LessThanOrEqual(_) => "mustBeLessThanOrEqual",
        V::GreaterThan(_) => "mustBeGreaterThan",
        V::LessThan(_) => "mustBeLessThan",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepares_defaults_varargin_and_nargin() {
        let positive = [FunctionArgValidator::Positive];
        let default = FunctionArgDefaultValue::Number(3.0);
        let specs = [FunctionInputSpec {
            input_index: 1,
            size: None,
            class_name: None,
            validators: &positive,
            default_value: Some(&default),
        }];
        let prepared = prepare_function_inputs("sample", &[Value::Num(1.0)], 2, true, &specs)
            .expect("prepare inputs");
        assert_eq!(
            prepared.fixed,
            vec![Some(Value::Num(1.0)), Some(Value::Num(3.0))]
        );
        assert_eq!(prepared.nargin, 1);
        assert_eq!(prepared.varargin.unwrap().data().len(), 0);

        use FunctionInputTarget::{Bind, Ignore};
        let targets = [Ignore, Bind(7_u32), Ignore];
        let prepare = |values, spec: &[FunctionInputSpec<'_>], minimum| {
            let supplied = crate::execution::RootedValues::new(values).unwrap();
            futures::executor::block_on(prepare_function_inputs_for_targets_rooted(
                "sample",
                supplied.into(),
                &targets,
                minimum,
                true,
                spec,
                None,
            ))
        };
        let prepared = prepare(
            vec![
                Value::Num(-100.0),
                Value::Num(8.0),
                Value::Num(-101.0),
                Value::Num(12.0),
            ],
            &specs,
            2,
        )
        .expect("ignored values retain their caller positions but do not initialize slots");
        assert_eq!(prepared.fixed, vec![None, Some(Value::Num(8.0)), None]);
        assert_eq!(prepared.nargin, 4);
        assert_eq!(prepared.varargin.unwrap().data(), &[Value::Num(12.0)]);

        let prepared = prepare(vec![Value::Num(-100.0)], &specs, 0).unwrap();
        assert_eq!(prepared.fixed, vec![None, Some(Value::Num(3.0)), None]);
        assert_eq!(prepared.nargin, 1);
        assert_eq!(prepared.varargin.unwrap().data().len(), 0);
        assert_eq!(
            prepare(vec![Value::Num(-100.0)], &specs, 2)
                .unwrap_err()
                .identifier(),
            Some("RunMat:NotEnoughInputs"),
        );
        let invalid = [FunctionInputSpec {
            input_index: 0,
            ..specs[0]
        }];
        assert_eq!(
            prepare(vec![Value::Num(4.0), Value::Num(8.0)], &invalid, 2)
                .unwrap_err()
                .identifier(),
            Some("RunMat:InvalidInputSlot"),
        );
        assert_eq!(
            prepare(vec![], &[], 3).unwrap_err().identifier(),
            Some("RunMat:InvalidInputSlot"),
        );
    }

    #[test]
    fn preserves_omitted_unassigned_inputs_and_rejects_validation_failures() {
        let positive = [FunctionArgValidator::Positive];
        let specs = [FunctionInputSpec {
            input_index: 0,
            size: None,
            class_name: None,
            validators: &positive,
            default_value: None,
        }];
        assert_eq!(
            prepare_function_inputs("sample", &[], 1, false, &specs)
                .unwrap()
                .fixed,
            vec![None]
        );
        let error =
            prepare_function_inputs("sample", &[Value::Num(-1.0)], 1, false, &specs).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:ArgumentValidationFunction")
        );
    }

    #[test]
    fn collects_fixed_and_variadic_outputs_exactly() {
        let cell = CellArray::new(vec![Value::Num(2.0), Value::Num(3.0)], 1, 2).unwrap();
        assert_eq!(
            collect_function_outputs("sample", &[Value::Num(1.0)], Some(&Value::Cell(cell)), 3,)
                .unwrap(),
            vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)]
        );
    }
}
