//! MATLAB-compatible `round` builtin with GPU-aware semantics for RunMat.

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, RoundTie, ROUND_DECIMAL_MODE_ALIAS_EXTENSION, ROUND_ERROR_INTERNAL,
    ROUND_ERROR_INVALID_ARGUMENT, ROUND_ERROR_INVALID_DIGITS, ROUND_ERROR_INVALID_INPUT,
    ROUND_ERROR_INVALID_MODE, ROUND_ERROR_TOO_MANY_OUTPUTS, ROUND_TYPED_INTEGER_DIGITS_EXTENSION,
};
#[cfg(test)]
use runmat_builtins::{ROUND_DESCRIPTOR, ROUND_EXTENSIONS, ROUND_INTEGER_CAPABILITIES};
use runmat_macros::runtime_builtin;
use runmat_value::ComplexStorage;
use runmat_value::{CharArray, ComplexTensor, NumericStorage, Tensor, Value};

use super::digits::{
    decimal_f32 as round_with_decimals_f32, decimal_f64 as round_with_decimals,
    significant_f32 as round_with_significant_f32, significant_f64 as round_with_significant,
};
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, FusionError,
    FusionKernelTemplate, GpuOpKind, ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType,
    ShapeRequirements,
};
use crate::builtins::common::{gpu_helpers, tensor};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueLease};
use crate::{BuiltinResult, RuntimeError};

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::rounding::round")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "round",
    op_kind: GpuOpKind::Elementwise,
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[
        ProviderHook::Unary {
            name: "unary_round",
        },
        ProviderHook::Custom("round_digits"),
    ],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Providers may execute round directly on the device; digit-aware rounding uses the round_digits hook when available.",
};

const FUSION_SEMANTICS: crate::builtins::common::spec::FusionSemanticDeclaration =
    crate::builtins::common::spec::FusionSemanticDeclaration {
        binding: runmat_builtins::BuiltinBindingIdentity {
            builtin: runmat_builtins::ROUND_CATALOG_ENTRY.identity,
            variant: "default",
        },
        revision: 1,
        admit: None,
        admit_static: None,
        required_real_unary: None,
        required_arithmetic: None,
        helpers: &[crate::builtins::common::spec::FusionMathHelper::Round],
        scalar_operation: None,
    };

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::rounding::round", semantics = FUSION_SEMANTICS)]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "round",
    shape: ShapeRequirements::BroadcastCompatible,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: Some(FusionKernelTemplate {
        scalar_precisions: &[ScalarType::F32, ScalarType::F64],
        wgsl_body: crate::builtins::common::spec::FusionExprBuilder::new(|ctx, writer| {
            if ctx.inputs.len() != 1 { return Err(FusionError::Message("round digit forms require their parsed runtime strategy")); }
            let input = ctx.inputs.first().ok_or(FusionError::MissingInput(0))?;
            let helper = crate::builtins::common::spec::FusionMathHelper::Round.entrypoint(ctx.scalar_ty)?;
            writer.write_formatted(format_args!("{helper}({input})"))
        }),
    }),
    reduction: None,
    emits_nan: false,
    notes: "Plain round(X) uses the shared ties-away rounding helper; digit forms retain their parsed runtime strategy.",
};

const BUILTIN_NAME: &str = "round";

fn builtin_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    super::unary::error_with_detail(BUILTIN_NAME, error, detail.as_ref())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoundStrategy {
    Integer,
    Decimals(i32),
    Significant(i32),
    Directed(i32, bool, RoundTie),
}

impl RoundStrategy {
    fn provider_digits(self) -> Option<(i32, bool)> {
        match self {
            RoundStrategy::Integer | RoundStrategy::Directed(..) => None,
            RoundStrategy::Decimals(digits) => Some((digits, false)),
            RoundStrategy::Significant(digits) => Some((digits, true)),
        }
    }
}

#[runtime_builtin(
    name = "round",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::rounding::round",
    context = true
)]
async fn round_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let _inputs = RootedValueLease::for_values(std::iter::once(&value).chain(rest.iter()))
        .map_err(|error| error.into_runtime_error())?;
    super::unary::reject_excess_outputs(BUILTIN_NAME, &ROUND_ERROR_TOO_MANY_OUTPUTS)?;
    if crate::builtins::duration::is_duration_object(&value) {
        return super::unary::round_duration(
            runtime.as_ref(),
            BUILTIN_NAME,
            &ROUND_ERROR_INVALID_ARGUMENT,
            &value,
            rest.view(),
            f64::round,
        );
    }
    if rest
        .first()
        .is_some_and(crate::builtins::common::validation::value_has_native_integer_class)
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &ROUND_TYPED_INTEGER_DIGITS_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let strategy = parse_arguments(rest.view())?;
    if !matches!(strategy, RoundStrategy::Integer) && has_exact_integer_storage(&value) {
        return Err(builtin_error_with_detail(
            &ROUND_ERROR_INVALID_INPUT,
            "integer inputs support only the round(X) form",
        ));
    }
    crate::builtins::common::validation::reject_typed_complex_integer(&value, BUILTIN_NAME)?;
    if let Value::SparseTensor(matrix) = &value {
        if matrix.integer_storage().is_some() {
            if strategy != RoundStrategy::Integer {
                return Err(builtin_error_with_detail(
                    &ROUND_ERROR_INVALID_INPUT,
                    "integer inputs support only the round(X) form",
                ));
            }
            return super::unary::root_output(value);
        }
        crate::context::host_allocation::require_unbounded_workspace(
            runtime.as_ref(),
            BUILTIN_NAME,
            "sparse rounding requires host workspace",
        )?;
        let result =
            crate::builtins::common::elementwise::sparse::map_stored(matrix, |r, j, _, single| {
                let round = |x: f64| {
                    if single {
                        f64::from(round_scalar_f32(x as f32, strategy))
                    } else {
                        round_scalar(x, strategy)
                    }
                };
                (round(r), round(j))
            })
            .map_err(|e| builtin_error_with_detail(&ROUND_ERROR_INVALID_INPUT, e))?;
        return super::unary::root_output(result);
    }
    if matches!(strategy, RoundStrategy::Directed(..)) {
        return round_value(value, strategy).await;
    }
    if strategy == RoundStrategy::Integer {
        return super::preparation::unary(
            runtime.as_ref(),
            &runmat_builtins::ROUND_CATALOG_ENTRY,
            value,
            |value| round_value(value, strategy),
        )
        .await;
    }
    let (digits, significant) = strategy.provider_digits().expect("parsed digit strategy");
    let mode = if significant {
        runmat_accelerate_api::RoundDigitsMode::Significant
    } else {
        runmat_accelerate_api::RoundDigitsMode::Decimals
    };
    super::preparation::digits(runtime.as_ref(), value, digits, mode, rest.len(), |value| {
        round_value(value, strategy)
    })
    .await
}

async fn round_value(value: Value, strategy: RoundStrategy) -> BuiltinResult<RootedValue> {
    match value {
        Value::GpuTensor(handle) => super::unary::root_output(round_gpu(handle, strategy).await?),
        value => super::unary::root_output(round_host_value(value, strategy)?),
    }
}

fn round_host_value(value: Value, strategy: RoundStrategy) -> BuiltinResult<Value> {
    match value {
        Value::SparseTensor(s)
            if !matches!(
                s.numeric_dtype(),
                Some(runmat_value::NumericDType::F64 | runmat_value::NumericDType::F32) | None
            ) =>
        {
            Ok(Value::SparseTensor(s))
        }
        Value::SparseTensor(s) => {
            crate::builtins::math::elementwise::sparse::map_sparse_components(
                &s,
                "round",
                true,
                |x, y| (round_scalar(x, strategy), round_scalar(y, strategy)),
            )
        }
        Value::Complex(re, im) => Ok(Value::Complex(
            round_scalar(re, strategy),
            round_scalar(im, strategy),
        )),
        Value::ComplexTensor(ct) => round_complex_tensor(ct, strategy),
        Value::CharArray(ca) => round_char_array(ca, strategy),
        Value::LogicalArray(logical) => {
            let tensor = tensor::logical_to_tensor(&logical)
                .map_err(|err| builtin_error_with_detail(&ROUND_ERROR_INVALID_INPUT, err))?;
            Ok(round_tensor(tensor, strategy).map(tensor::tensor_into_value)?)
        }
        Value::String(_) | Value::StringArray(_) => Err(builtin_error_with_detail(
            &ROUND_ERROR_INVALID_INPUT,
            "expected numeric or logical input",
        )),
        other => round_numeric(other, strategy),
    }
}

fn has_exact_integer_storage(value: &Value) -> bool {
    crate::builtins::common::validation::value_has_native_integer_class(value)
}

async fn round_gpu(handle: GpuTensorHandle, strategy: RoundStrategy) -> BuiltinResult<Value> {
    enum RoundingHookFailure {
        Digits(runmat_accelerate_api::ProviderExecutionError),
        Unary(anyhow::Error),
    }
    let provider = super::unary::input_provider(&handle, BUILTIN_NAME, &ROUND_ERROR_INTERNAL)?;
    if matches!(strategy, RoundStrategy::Integer)
        && runmat_accelerate_api::handle_integer_type(&handle).is_some()
    {
        return Ok(Value::GpuTensor(handle));
    }
    if !matches!(strategy, RoundStrategy::Directed(..))
        && !runmat_accelerate_api::handle_is_logical(&handle)
    {
        let storage = runmat_accelerate_api::handle_storage(&handle);
        let provider_result = {
            let _metadata = gpu_helpers::ResidencyRestoreGuard::new(&handle);
            match strategy.provider_digits() {
                Some((digits, significant)) => provider
                    .round_digits(&handle, digits, significant)
                    .await
                    .map_err(RoundingHookFailure::Digits),
                None if runmat_accelerate_api::handle_storage(&handle)
                    == runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved =>
                {
                    provider
                        .round_digits(&handle, 0, false)
                        .await
                        .map_err(RoundingHookFailure::Digits)
                }
                None => provider
                    .unary_round(&handle)
                    .await
                    .map_err(RoundingHookFailure::Unary),
            }
        };
        match provider_result {
            Ok(output) => {
                return super::unary::validate_provider_output_with_storage(
                    provider,
                    &handle,
                    output,
                    storage,
                    BUILTIN_NAME,
                    &ROUND_ERROR_INTERNAL,
                )
            }
            Err(RoundingHookFailure::Digits(error))
                if runmat_accelerate_api::is_unsupported_provider_error(&error) => {}
            Err(RoundingHookFailure::Unary(error))
                if gpu_helpers::provider_hook_allows_host_fallback(&error) => {}
            Err(RoundingHookFailure::Digits(error)) => {
                return Err(crate::runtime_error::with_provider_execution_source(
                    builtin_error_with_detail(
                        &ROUND_ERROR_INTERNAL,
                        format!("provider rounding failed: {error}"),
                    ),
                    error,
                ));
            }
            Err(RoundingHookFailure::Unary(error)) => {
                return Err(builtin_error_with_detail(
                    &ROUND_ERROR_INTERNAL,
                    format!("provider rounding failed: {error}"),
                ))
            }
        }
    }
    let host = {
        let _metadata = gpu_helpers::ResidencyRestoreGuard::new(&handle);
        gpu_helpers::download_value_preserving_residency_async(provider, &handle).await?
    };
    let rounded = round_host_value(host, strategy)?;
    gpu_helpers::restore_class_preserving_value(&handle, rounded, BUILTIN_NAME)
}

fn round_numeric(value: Value, strategy: RoundStrategy) -> BuiltinResult<Value> {
    match value {
        Value::Num(n) => Ok(Value::Num(round_scalar(n, strategy))),
        // MATLAB integer values are already integral. Preserve their exact
        // class and bits instead of routing 64-bit values through f64.
        Value::Int(i) => Ok(Value::Int(i)),
        Value::Bool(b) => Ok(Value::Num(round_scalar(
            if b { 1.0 } else { 0.0 },
            strategy,
        ))),
        Value::Tensor(t) => round_tensor(t, strategy).map(tensor::tensor_into_value),
        other => {
            let tensor = tensor::value_into_tensor_for("round", other)
                .map_err(|err| builtin_error_with_detail(&ROUND_ERROR_INVALID_INPUT, err))?;
            Ok(round_tensor(tensor, strategy).map(tensor::tensor_into_value)?)
        }
    }
}

fn round_tensor(tensor: Tensor, strategy: RoundStrategy) -> BuiltinResult<Tensor> {
    let shape = tensor.shape().to_vec();
    let storage = match tensor
        .into_numeric_storage()
        .map_err(|err| builtin_error_with_detail(&ROUND_ERROR_INTERNAL, err))?
    {
        NumericStorage::F64(values) => NumericStorage::F64(
            values
                .into_iter()
                .map(|value| round_scalar(value, strategy))
                .collect(),
        ),
        NumericStorage::F32(values) => NumericStorage::F32(
            values
                .into_iter()
                .map(|value| round_scalar_f32(value, strategy))
                .collect(),
        ),
        storage => storage,
    };
    Tensor::from_numeric_storage(storage, shape)
        .map_err(|err| builtin_error_with_detail(&ROUND_ERROR_INTERNAL, err))
}

fn round_complex_tensor(ct: ComplexTensor, strategy: RoundStrategy) -> BuiltinResult<Value> {
    let (storage, shape) = ct.into_complex_storage_and_shape();
    let storage = match storage {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            values
                .into_iter()
                .map(|(re, im)| (round_scalar(re, strategy), round_scalar(im, strategy)))
                .collect(),
        ),
        ComplexStorage::F32(values) => ComplexStorage::F32(
            values
                .into_iter()
                .map(|(re, im)| {
                    (
                        round_scalar_f32(re, strategy),
                        round_scalar_f32(im, strategy),
                    )
                })
                .collect(),
        ),
        ComplexStorage::Integer(storage) => ComplexStorage::Integer(storage),
    };
    let tensor = ComplexTensor::from_complex_storage(storage, shape)
        .map_err(|e| builtin_error_with_detail(&ROUND_ERROR_INTERNAL, e))?;
    Ok(Value::ComplexTensor(tensor))
}

fn round_char_array(ca: CharArray, strategy: RoundStrategy) -> BuiltinResult<Value> {
    let mut data = Vec::with_capacity(ca.data().len());
    for ch in ca.to_column_major() {
        data.push(round_scalar(u32::from(ch.raw()) as f64, strategy));
    }
    let tensor = Tensor::new(data, ca.shape)
        .map_err(|e| builtin_error_with_detail(&ROUND_ERROR_INTERNAL, e))?;
    Ok(Value::Tensor(tensor))
}

fn round_scalar(value: f64, strategy: RoundStrategy) -> f64 {
    if !value.is_finite() {
        return value;
    }
    match strategy {
        RoundStrategy::Directed(d, s, tie) => super::digits::directed_f64(value, d, s, tie),
        RoundStrategy::Integer => value.round(),
        RoundStrategy::Decimals(n) => round_with_decimals(value, n),
        RoundStrategy::Significant(n) => round_with_significant(value, n),
    }
}

fn round_scalar_f32(value: f32, strategy: RoundStrategy) -> f32 {
    if !value.is_finite() {
        return value;
    }
    match strategy {
        RoundStrategy::Directed(d, s, tie) => super::digits::directed_f32(value, d, s, tie),
        RoundStrategy::Integer => value.round(),
        RoundStrategy::Decimals(digits) => round_with_decimals_f32(value, digits),
        RoundStrategy::Significant(digits) => round_with_significant_f32(value, digits),
    }
}

fn parse_arguments(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<RoundStrategy> {
    if (2..=4).contains(&args.len())
        && tensor::value_to_string(&args[args.len() - 2]).is_some_and(|s| RoundTie::option(&s))
    {
        let direction = tensor::value_to_string(&args[args.len() - 1])
            .and_then(|s| RoundTie::parse(&s))
            .ok_or_else(|| {
                builtin_error_with_detail(&ROUND_ERROR_INVALID_MODE, "unknown TieBreaker direction")
            })?;
        let base = parse_positional(args.range(..args.len() - 2)?)?;
        let (digits, significant) = base.provider_digits().unwrap_or((0, false));
        return Ok(RoundStrategy::Directed(digits, significant, direction));
    }
    parse_positional(args)
}

fn parse_positional(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<RoundStrategy> {
    match args.len() {
        0 => Ok(RoundStrategy::Integer),
        1 => {
            let digits = parse_digits(&args[0])?;
            Ok(RoundStrategy::Decimals(digits))
        }
        2 => {
            let digits = parse_digits(&args[0])?;
            let mode = parse_mode(&args[1])?;
            match mode {
                RoundMode::Decimals => Ok(RoundStrategy::Decimals(digits)),
                RoundMode::Significant => {
                    if digits <= 0 {
                        return Err(builtin_error_with_detail(
                            &ROUND_ERROR_INVALID_DIGITS,
                            "N must be a positive integer for 'significant' rounding",
                        ));
                    }
                    Ok(RoundStrategy::Significant(digits))
                }
            }
        }
        _ => Err(builtin_error_with_detail(
            &ROUND_ERROR_INVALID_ARGUMENT,
            "too many input arguments",
        )),
    }
}

fn parse_digits(value: &Value) -> BuiltinResult<i32> {
    let err =
        || builtin_error_with_detail(&ROUND_ERROR_INVALID_DIGITS, "N must be an integer scalar");
    let raw = if let Some(i) = tensor::scalar_integer_value(value) {
        i.try_to_i64().ok_or_else(|| {
            builtin_error_with_detail(&ROUND_ERROR_INVALID_DIGITS, "integer overflow in N")
        })?
    } else {
        match value {
            Value::Num(n) => {
                if !n.is_finite() {
                    return Err(err());
                }
                let rounded = n.round();
                if (rounded - n).abs() > f64::EPSILON {
                    return Err(err());
                }
                rounded as i64
            }
            Value::Bool(b) => {
                if *b {
                    1
                } else {
                    0
                }
            }
            other => {
                return Err(builtin_error_with_detail(
                    &ROUND_ERROR_INVALID_DIGITS,
                    format!("N must be numeric, got {}", crate::value_text!(other)),
                ))
            }
        }
    };
    if raw > i32::MAX as i64 || raw < i32::MIN as i64 {
        return Err(builtin_error_with_detail(
            &ROUND_ERROR_INVALID_DIGITS,
            "integer overflow in N",
        ));
    }
    Ok(raw as i32)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoundMode {
    Decimals,
    Significant,
}

fn parse_mode(value: &Value) -> BuiltinResult<RoundMode> {
    let Some(text) = tensor::value_to_string(value) else {
        return Err(builtin_error_with_detail(
            &ROUND_ERROR_INVALID_MODE,
            "mode must be a character vector or string scalar",
        ));
    };
    let lowered = text.trim().to_ascii_lowercase();
    match lowered.as_str() {
        "significant" => Ok(RoundMode::Significant),
        "decimals" => Ok(RoundMode::Decimals),
        "decimal" => {
            crate::compatibility::ensure_builtin_extension_enabled(
                &ROUND_DECIMAL_MODE_ALIAS_EXTENSION,
                BUILTIN_NAME,
            )?;
            Ok(RoundMode::Decimals)
        }
        other => Err(builtin_error_with_detail(
            &ROUND_ERROR_INVALID_MODE,
            format!("unknown rounding mode '{other}'"),
        )),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::common::spec::FusionExprContext;
    use crate::builtins::common::test_support;
    use futures::executor::block_on;
    use runmat_builtins::{
        BuiltinIntegerBackendRule, BuiltinIntegerInputAvailability, BuiltinIntegerOutputClassRule,
    };
    use runmat_value::{IntValue, IntegerStorage, Tensor};

    #[test]
    fn fusion_plain_form_uses_shared_helper_and_rejects_digit_controls() {
        let template = FUSION_SPEC.elementwise.as_ref().unwrap();
        for (scalar_ty, helper) in [
            (ScalarType::F32, "rm_round_f32"),
            (ScalarType::F64, "rm_round_f64"),
        ] {
            let expression = template
                .wgsl_body
                .render(&FusionExprContext {
                    scalar_ty,
                    inputs: &[crate::builtins::common::spec::FusionExprInput::text("x")],
                    constants: &[],
                })
                .unwrap();
            assert_eq!(expression, format!("{helper}(x)"));
            assert!(template
                .wgsl_body
                .render(&FusionExprContext {
                    scalar_ty,
                    inputs: &[
                        crate::builtins::common::spec::FusionExprInput::text("x"),
                        crate::builtins::common::spec::FusionExprInput::text("2"),
                    ],
                    constants: &[]
                })
                .is_err());
        }
    }

    fn round_builtin(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
        block_on(super::round_builtin(
            None,
            value,
            crate::builtins::common::test_support::builtin_arguments(rest),
        ))
        .map(|owned| owned.value().clone())
    }

    fn assert_error_contains(err: &crate::RuntimeError, needle: &str) {
        assert!(
            err.message().contains(needle),
            "unexpected error: {}",
            err.message()
        );
    }

    #[test]
    fn round_rejects_excess_outputs() {
        let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
        let error = round_builtin(Value::Num(1.25), Vec::new())
            .expect_err("round must reject excess outputs");
        assert_eq!(error.identifier(), Some("RunMat:round:TooManyOutputs"));
    }

    #[test]
    fn round_typed_digit_parser_rejects_unrepresentable_uint64() {
        assert_eq!(
            parse_digits(&Value::Int(IntValue::I32(-3))).expect("digits"),
            -3
        );
        assert!(parse_digits(&Value::Int(IntValue::U64(u64::MAX))).is_err());
    }

    #[test]
    fn round_compatibility_policy_guards_typed_digits_and_decimal_alias() {
        let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
        let typed = round_builtin(Value::Num(1234.0), vec![Value::Int(IntValue::I8(-2))])
            .expect_err("strict mode must reject typed N");
        assert_eq!(
            typed.identifier(),
            Some("RunMat:compatibility:RoundTypedIntegerDigitsExtension")
        );

        let alias = round_builtin(
            Value::Num(1.25),
            vec![Value::Num(1.0), Value::from("decimal")],
        )
        .expect_err("strict mode must reject the decimal alias");
        assert_eq!(
            alias.identifier(),
            Some("RunMat:compatibility:RoundDecimalModeAliasExtension")
        );

        let documented = round_builtin(
            Value::Num(1.25),
            vec![Value::Num(1.0), Value::from("decimals")],
        )
        .expect("documented mode remains available");
        assert_eq!(documented, Value::Num(1.3));
    }

    #[test]
    fn round_runmat_mode_accepts_decimal_alias() {
        let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
        let result = round_builtin(
            Value::Num(1.25),
            vec![Value::Num(1.0), Value::from("decimal")],
        )
        .expect("RunMat mode accepts the alias");
        assert_eq!(result, Value::Num(1.3));
    }

    #[test]
    fn round_descriptor_signatures_cover_core_forms() {
        let labels: Vec<&str> = ROUND_DESCRIPTOR
            .signatures
            .iter()
            .map(|sig| sig.label)
            .collect();
        assert!(labels.contains(&"Y = round(X)"));
        assert!(labels.contains(&"Y = round(X, N)"));
        assert!(labels.contains(&"Y = round(X, N, mode)"));
    }

    #[test]
    fn round_catalog_integer_capabilities_cover_data_and_digits() {
        assert_eq!(ROUND_EXTENSIONS.len(), 2);
        assert_eq!(ROUND_INTEGER_CAPABILITIES.len(), 2);
        assert_eq!(
            ROUND_INTEGER_CAPABILITIES[0].output_class,
            BuiltinIntegerOutputClassRule::PreserveInput
        );
        assert_eq!(
            ROUND_INTEGER_CAPABILITIES[0].backend,
            BuiltinIntegerBackendRule::HostAndGpu
        );
        assert_eq!(
            ROUND_INTEGER_CAPABILITIES[1].inputs[0].availability,
            BuiltinIntegerInputAvailability::RunMatOnly
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_scalar_defaults() {
        let sparse =
            runmat_value::SparseTensor::new_f32(3, 1, vec![0, 2], vec![0, 2], vec![-0.1, 1.5])
                .unwrap();
        let Value::SparseTensor(result) =
            round_builtin(Value::SparseTensor(sparse), vec![]).unwrap()
        else {
            panic!("expected sparse output")
        };
        assert_eq!(result.nnz(), 1);
        assert_eq!(result.row_indices[0], 2);
        assert_eq!(
            result.numeric_dtype(),
            Some(runmat_value::NumericDType::F32)
        );
        let result = round_builtin(Value::Num(1.7), Vec::new()).expect("round");
        match result {
            Value::Num(v) => assert_eq!(v, 2.0),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_scalar_negative_half() {
        let result = round_builtin(Value::Num(-2.5), Vec::new()).expect("round");
        match result {
            Value::Num(v) => assert_eq!(v, -3.0),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_integer_scalars_preserve_class_and_exact_64_bit_values() {
        let signed = Value::Int(IntValue::I64(i64::MIN));
        assert_eq!(
            round_builtin(signed.clone(), Vec::new()).expect("round"),
            signed
        );

        let unsigned = Value::Int(IntValue::U64(u64::MAX));
        assert_eq!(
            round_builtin(unsigned.clone(), Vec::new()).expect("round"),
            unsigned
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_integer_inputs_reject_digit_rounding_forms() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let scalar = round_builtin(
            Value::Int(IntValue::U64(u64::MAX)),
            vec![Value::Int(IntValue::I32(-1))],
        )
        .expect_err("integer scalar digit round must fail");
        assert_error_contains(&scalar, "integer inputs support only");
        assert_eq!(scalar.identifier(), ROUND_ERROR_INVALID_INPUT.identifier);

        let tensor = Tensor::new_integer(IntegerStorage::I64(vec![1, i64::MAX]), vec![1, 2])
            .expect("integer tensor");
        let array = round_builtin(Value::Tensor(tensor), vec![Value::Int(IntValue::I32(1))])
            .expect_err("integer array digit round must fail");
        assert_error_contains(&array, "integer inputs support only");
        assert_eq!(array.identifier(), ROUND_ERROR_INVALID_INPUT.identifier);
    }

    #[test]
    fn round_preserves_native_single_and_exact_integer_tensor_storage() {
        let single =
            Tensor::from_numeric_storage(NumericStorage::F32(vec![1.25, -2.75]), vec![1, 2])
                .unwrap();
        let Value::Tensor(single) =
            round_builtin(Value::Tensor(single), Vec::new()).expect("round single")
        else {
            panic!("expected single tensor");
        };
        assert_eq!(
            single.into_numeric_storage(),
            Ok(NumericStorage::F32(vec![1.0, -3.0]))
        );

        let integer = Tensor::new_integer(
            IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
            vec![1, 2],
        )
        .unwrap();
        let Value::Tensor(integer) =
            round_builtin(Value::Tensor(integer), Vec::new()).expect("round integer")
        else {
            panic!("expected integer tensor");
        };
        assert_eq!(
            integer.integer_storage(),
            Some(&IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX,]))
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_tensor_decimals() {
        use crate::builtins::duration::{
            duration_format_from_value, duration_object_from_days_tensor,
            duration_tensor_from_duration_value,
        };
        let d = duration_object_from_days_tensor(
            None,
            Tensor::new(
                vec![0.5 / 86400., -90. / 86400., f64::NAN, f64::INFINITY],
                vec![2, 2],
            )
            .unwrap(),
            "hh:mm",
        )
        .unwrap();
        for (args, expected) in [
            (vec![], [1., -90.]),
            (vec![Value::from("minutes")], [0., -120.]),
        ] {
            let result = round_builtin(d.clone(), args).unwrap();
            assert_eq!(duration_format_from_value(&result).unwrap(), "hh:mm");
            let days = duration_tensor_from_duration_value(&result).unwrap();
            assert_eq!(days.shape(), &[2, 2]);
            let raw = days.materialize_f64();
            assert!(raw[2].is_nan() && raw[3] == f64::INFINITY);
            for (day, second) in raw.iter().zip(expected) {
                assert!((day * 86400. - second).abs() < 1e-12);
            }
        }
        assert!(round_builtin(d, vec![Value::from("months")]).is_err());
        let tensor = Tensor::new(vec![1.2345, 2.499, 3.5001], vec![3, 1]).unwrap();
        let result = round_builtin(Value::Tensor(tensor), vec![Value::Num(2.0)]).expect("round");
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[3, 1]);
                let expected = [1.23, 2.5, 3.5];
                for (a, b) in t.materialize_f64().iter().zip(expected.iter()) {
                    assert!((a - b).abs() < 1e-12, "expected {b}, got {a}");
                }
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_tensor_negative_decimals() {
        let tensor = Tensor::new(vec![123.0, 149.9, 150.0], vec![3, 1]).unwrap();
        let result = round_builtin(Value::Tensor(tensor), vec![Value::Num(-2.0)]).expect("round");
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.materialize_f64(), vec![100.0, 100.0, 200.0]);
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_scalar_significant() {
        for (direction, positive, negative) in [
            ("even", 2., -2.),
            ("odd", 3., -3.),
            ("fromzero", 3., -3.),
            ("tozero", 2., -2.),
            ("minusinf", 2., -3.),
            ("plusinf", 3., -2.),
        ] {
            for (x, y) in [(2.5, positive), (-2.5, negative)] {
                assert_eq!(
                    round_builtin(
                        Value::Num(x),
                        vec![Value::from("TieBreaker"), Value::from(direction)]
                    )
                    .unwrap(),
                    Value::Num(y)
                );
            }
        }
        assert_eq!(
            round_builtin(
                Value::Num(2.015),
                vec![
                    Value::Num(2.),
                    Value::from("TieBreaker"),
                    Value::from("even")
                ]
            )
            .unwrap(),
            Value::Num(2.02)
        );
        assert!(round_builtin(
            Value::Num(1.),
            vec![Value::from("TieBreaker"), Value::from("invalid")]
        )
        .is_err());
        let result = round_builtin(
            Value::Num(0.0012345),
            vec![Value::Num(3.0), Value::from("significant")],
        )
        .expect("round");
        match result {
            Value::Num(v) => assert!((v - 0.00123).abs() < 1e-12),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_complex_value() {
        let result = round_builtin(Value::Complex(1.2, -3.6), Vec::new()).expect("round");
        match result {
            Value::Complex(re, im) => {
                assert_eq!(re, 1.0);
                assert_eq!(im, -4.0);
            }
            other => panic!("expected complex result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_invalid_mode_errors() {
        let err = round_builtin(
            Value::Num(1.0),
            vec![Value::Num(2.0), Value::from("approx")],
        )
        .unwrap_err();
        assert_error_contains(&err, "unknown rounding mode");
        assert_eq!(err.identifier(), ROUND_ERROR_INVALID_MODE.identifier);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn round_gpu_provider_roundtrip() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![-2.5, -0.2, 0.5, 1.8], vec![4, 1]).unwrap();
            let view = runmat_accelerate_api::HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result = round_builtin(Value::GpuTensor(handle), Vec::new()).expect("round");
            let gathered = test_support::gather(result).expect("gather");
            assert_eq!(gathered.shape(), &[4, 1]);
            assert_eq!(gathered.materialize_f64(), vec![-3.0, 0.0, 1.0, 2.0]);
        });
    }

    #[test]
    fn round_gpu_decimals_stays_resident_when_provider_supports_digits() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![1.2345, 2.499, 149.9, 150.0], vec![4, 1]).unwrap();
            let view = runmat_accelerate_api::HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result =
                round_builtin(Value::GpuTensor(handle), vec![Value::Num(-2.0)]).expect("round");
            assert!(
                matches!(result, Value::GpuTensor(_)),
                "digit-aware round should stay GPU resident"
            );
            let gathered = test_support::gather(result).expect("gather");
            assert_eq!(gathered.shape(), &[4, 1]);
            assert_eq!(gathered.materialize_f64(), vec![0.0, 0.0, 100.0, 200.0]);
        });
    }

    #[test]
    fn round_gpu_significant_stays_resident_when_provider_supports_digits() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![0.0012345, 12.3456, 98765.0], vec![3, 1]).unwrap();
            let view = runmat_accelerate_api::HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result = round_builtin(
                Value::GpuTensor(handle),
                vec![Value::Num(3.0), Value::from("significant")],
            )
            .expect("round");
            assert!(
                matches!(result, Value::GpuTensor(_)),
                "significant round should stay GPU resident"
            );
            let gathered = test_support::gather(result).expect("gather");
            let expected = [0.00123, 12.3, 98800.0];
            for (actual, expected) in gathered.materialize_f64().iter().zip(expected.iter()) {
                assert!(
                    (actual - expected).abs() < 1e-10,
                    "expected {expected}, got {actual}"
                );
            }
        });
    }

    #[test]
    fn round_rejects_provider_storage_changes_without_invalidating_input() {
        test_support::with_test_provider(|provider| {
            let complex = ComplexTensor::new(vec![(1.25, -2.75)], vec![1, 1]).unwrap();
            let input =
                gpu_helpers::upload_complex_tensor(provider, &complex).expect("complex upload");
            let real = Tensor::new(vec![1.0], vec![1, 1]).unwrap();
            let output = gpu_helpers::upload_tensor(provider, &real).expect("real upload");

            assert!(
                crate::builtins::math::rounding::unary::validate_provider_output_with_storage(
                    provider,
                    &input,
                    output,
                    runmat_accelerate_api::GpuTensorStorage::ComplexInterleaved,
                    BUILTIN_NAME,
                    &ROUND_ERROR_INTERNAL,
                )
                .is_err()
            );

            let gathered = block_on(gpu_helpers::gather_value_async(&Value::GpuTensor(
                input.clone(),
            )))
            .expect("input remains live after malformed output rejection");
            let Value::ComplexTensor(gathered) = gathered else {
                panic!("expected complex input to remain intact")
            };
            assert_eq!(gathered, complex);
            let physical = input.allocation_lease().downgrade();
            input.release().expect("release input");
            assert!(physical.acquire().is_none());
        });
    }

    #[test]
    #[cfg(feature = "wgpu")]
    fn round_wgpu_matches_host_for_nearest_digits_and_complex_values() {
        if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
            runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
        )
        .is_err()
        {
            return;
        }
        let provider = runmat_accelerate_api::provider().expect("WGPU provider");

        let real = Tensor::new(vec![-2.5, -0.5, 1.234, 149.9], vec![2, 2]).unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &real).expect("real upload");
        let nearest = block_on(round_gpu(handle, RoundStrategy::Integer)).expect("nearest round");
        assert_eq!(
            test_support::gather(nearest)
                .expect("nearest gather")
                .materialize_f64(),
            vec![-3.0, -1.0, 1.0, 150.0]
        );

        let handle = gpu_helpers::upload_tensor(provider, &real).expect("digits upload");
        let digits = block_on(round_gpu(handle, RoundStrategy::Decimals(1))).expect("digit round");
        assert_eq!(
            test_support::gather(digits)
                .expect("digits gather")
                .materialize_f64(),
            vec![-2.5, -0.5, 1.2, 149.9]
        );

        let complex = ComplexTensor::new(vec![(1.2, -3.6), (-2.5, 0.5)], vec![1, 2]).unwrap();
        let handle =
            gpu_helpers::upload_complex_tensor(provider, &complex).expect("complex upload");
        let output = block_on(round_gpu(handle, RoundStrategy::Integer)).expect("complex round");
        let gathered = block_on(gpu_helpers::gather_value_async(&output)).expect("complex gather");
        let Value::ComplexTensor(gathered) = gathered else {
            panic!("expected complex tensor")
        };
        assert_eq!(
            gathered.into_complex_storage(),
            ComplexStorage::F64(vec![(1.0, -4.0), (-3.0, 1.0)].into())
        );

        let integer = Tensor::new_integer(
            IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX]),
            vec![1, 2],
        )
        .unwrap();
        let handle = gpu_helpers::upload_tensor(provider, &integer).expect("integer upload");
        let expected_buffer = handle.buffer_id();
        let output = block_on(round_gpu(handle, RoundStrategy::Integer)).expect("integer round");
        let Value::GpuTensor(output_handle) = &output else {
            panic!("expected resident integer tensor")
        };
        assert_eq!(output_handle.buffer_id(), expected_buffer);
        let gathered = test_support::gather(output).expect("integer gather");
        assert_eq!(
            gathered.integer_storage(),
            Some(&IntegerStorage::U64(vec![9_007_199_254_740_993, u64::MAX,]))
        );
    }
}
