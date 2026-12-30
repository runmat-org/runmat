//! MATLAB-compatible `ceil` builtin with GPU-aware semantics for RunMat.

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, CEIL_ERROR_INTERNAL, CEIL_ERROR_INVALID_ARGUMENT,
    CEIL_ERROR_INVALID_INPUT, CEIL_ERROR_TOO_MANY_OUTPUTS,
};
#[cfg(test)]
use runmat_builtins::{CEIL_DESCRIPTOR, CEIL_INTEGER_CAPABILITIES};
use runmat_macros::runtime_builtin;
use runmat_value::{
    CharArray, ComplexStorage, ComplexTensor, NumericStorage, ObjectInstance, Tensor, Value,
};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, FusionError,
    FusionKernelTemplate, GpuOpKind, ProviderHook, ReductionNaN, ResidencyPolicy, ScalarType,
    ShapeRequirements,
};
use crate::builtins::common::{gpu_helpers, tensor};
use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueLease, RootedValuesBuilder};
use crate::{BuiltinResult, RuntimeError};

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::rounding::ceil")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "ceil",
    op_kind: GpuOpKind::Elementwise,
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[ProviderHook::Unary { name: "unary_ceil" }],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes:
        "Providers may execute ceil directly on the device; the runtime gathers to the host when unary_ceil is unavailable.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::rounding::ceil")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "ceil",
    shape: ShapeRequirements::BroadcastCompatible,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: Some(FusionKernelTemplate {
        scalar_precisions: &[ScalarType::F32, ScalarType::F64],
        wgsl_body: crate::builtins::common::spec::FusionExprBuilder::new(|ctx, writer| {
            let input = ctx.inputs.first().ok_or(FusionError::MissingInput(0))?;
            writer.write_formatted(format_args!("ceil({input})"))
        }),
    }),
    reduction: None,
    emits_nan: false,
    notes: "Fusion planner emits WGSL `ceil` calls; providers can substitute custom kernels when available.",
};

const BUILTIN_NAME: &str = "ceil";

fn builtin_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    super::unary::error_with_detail(BUILTIN_NAME, error, detail.as_ref())
}

#[runtime_builtin(
    name = "ceil",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::rounding::ceil",
    context = true
)]
async fn ceil_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    super::unary::reject_excess_outputs(BUILTIN_NAME, &CEIL_ERROR_TOO_MANY_OUTPUTS)?;
    if crate::builtins::duration::is_duration_object(&value) {
        return super::unary::round_duration(
            runtime.as_ref(),
            BUILTIN_NAME,
            &CEIL_ERROR_INVALID_ARGUMENT,
            &value,
            rest.view(),
            f64::ceil,
        );
    }
    if !rest.is_empty() {
        return Err(builtin_error_with_detail(
            &CEIL_ERROR_INVALID_ARGUMENT,
            "ceil accepts exactly one input",
        ));
    }
    crate::builtins::common::validation::reject_typed_complex_integer(&value, BUILTIN_NAME)?;
    super::preparation::unary(
        runtime.as_ref(),
        &runmat_builtins::CEIL_CATALOG_ENTRY,
        value,
        ceil_value,
    )
    .await
}

async fn ceil_value(value: Value) -> BuiltinResult<RootedValue> {
    let _input =
        RootedValueLease::for_traced(&value).map_err(|error| error.into_runtime_error())?;
    match value {
        Value::GpuTensor(handle) => super::unary::root_output(ceil_gpu(handle).await?),
        Value::Object(object) if crate::builtins::table::is_tabular_object(&object) => {
            ceil_table(object).await
        }
        other => super::unary::root_output(ceil_host_value(other)?),
    }
}

fn ceil_host_value(value: Value) -> BuiltinResult<Value> {
    match value {
        Value::SparseTensor(s) => super::unary::round_sparse(s, BUILTIN_NAME, apply_ceil_scalar),
        Value::Complex(re, im) => Ok(Value::Complex(apply_ceil_scalar(re), apply_ceil_scalar(im))),
        Value::ComplexTensor(ct) => ceil_complex_tensor(ct),
        Value::CharArray(ca) => ceil_char_array(ca),
        Value::LogicalArray(logical) => {
            let tensor = tensor::logical_to_tensor(&logical)
                .map_err(|err| builtin_error_with_detail(&CEIL_ERROR_INVALID_INPUT, err))?;
            Ok(tensor::tensor_into_value(ceil_tensor(tensor)?))
        }
        Value::String(_) | Value::StringArray(_) => Err(builtin_error_with_detail(
            &CEIL_ERROR_INVALID_INPUT,
            "expected numeric or logical input",
        )),
        other => ceil_numeric(other),
    }
}

async fn ceil_table(object: ObjectInstance) -> BuiltinResult<RootedValue> {
    let variables = crate::builtins::table::table_variables(&object)
        .map_err(|err| builtin_error_with_detail(&CEIL_ERROR_INVALID_INPUT, err.message))?;
    let mut names = Vec::with_capacity(variables.fields.len());
    let mut rounded = RootedValuesBuilder::with_capacity(variables.fields.len());
    for (name, value) in variables.into_fields_unbounded() {
        crate::builtins::common::validation::reject_typed_complex_integer(&value, BUILTIN_NAME)?;
        let value = match value {
            Value::GpuTensor(handle) => ceil_gpu(handle).await?,
            Value::Object(_) => {
                return Err(builtin_error_with_detail(
                    &CEIL_ERROR_INVALID_INPUT,
                    format!("table variable {name} does not support ceil"),
                ))
            }
            other => ceil_host_value(other)?,
        };
        names.push(name);
        rounded.push_owned(super::unary::root_output(value)?);
    }
    let rounded = rounded
        .finish()
        .map_err(|error| error.into_runtime_error())?;
    crate::builtins::table::table_replace_variables_like_owned(&object, names, rounded)
        .map_err(|err| builtin_error_with_detail(&CEIL_ERROR_INTERNAL, err.message))
}

fn ceil_numeric(value: Value) -> BuiltinResult<Value> {
    let tensor = tensor::value_into_tensor_for("ceil", value)
        .map_err(|err| builtin_error_with_detail(&CEIL_ERROR_INVALID_INPUT, err))?;
    let ceiled = ceil_tensor(tensor)?;
    Ok(tensor::tensor_into_value(ceiled))
}

fn ceil_tensor(tensor: Tensor) -> BuiltinResult<Tensor> {
    let shape = tensor.shape().to_vec();
    let storage = tensor
        .into_numeric_storage()
        .map_err(|err| builtin_error_with_detail(&CEIL_ERROR_INTERNAL, err))?;
    let output = match storage {
        NumericStorage::F64(values) => {
            NumericStorage::F64(values.into_iter().map(apply_ceil_scalar).collect())
        }
        NumericStorage::F32(values) => {
            NumericStorage::F32(values.into_iter().map(f32::ceil).collect())
        }
        integer => integer,
    };
    Tensor::from_numeric_storage(output, shape)
        .map_err(|err| builtin_error_with_detail(&CEIL_ERROR_INTERNAL, err))
}

fn ceil_complex_tensor(ct: ComplexTensor) -> BuiltinResult<Value> {
    let (storage, shape) = ct.into_complex_storage_and_shape();
    let storage = match storage {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            values
                .into_iter()
                .map(|(re, im)| (apply_ceil_scalar(re), apply_ceil_scalar(im)))
                .collect(),
        ),
        ComplexStorage::F32(values) => ComplexStorage::F32(
            values
                .into_iter()
                .map(|(re, im)| (re.ceil(), im.ceil()))
                .collect(),
        ),
        ComplexStorage::Integer(_) => {
            return Err(builtin_error_with_detail(
                &CEIL_ERROR_INVALID_INPUT,
                "operations involving complex numbers with integer types are not supported",
            ))
        }
    };
    let tensor = ComplexTensor::from_complex_storage(storage, shape)
        .map_err(|e| builtin_error_with_detail(&CEIL_ERROR_INTERNAL, e))?;
    Ok(Value::ComplexTensor(tensor))
}

fn ceil_char_array(ca: CharArray) -> BuiltinResult<Value> {
    let mut data = Vec::with_capacity(ca.data().len());
    for ch in ca.to_column_major() {
        data.push(apply_ceil_scalar(u32::from(ch.raw()) as f64));
    }
    let tensor = Tensor::new(data, ca.shape)
        .map_err(|e| builtin_error_with_detail(&CEIL_ERROR_INTERNAL, e))?;
    Ok(Value::Tensor(tensor))
}

async fn ceil_gpu(handle: GpuTensorHandle) -> BuiltinResult<Value> {
    let provider = super::unary::input_provider(&handle, BUILTIN_NAME, &CEIL_ERROR_INTERNAL)?;
    if runmat_accelerate_api::handle_integer_type(&handle).is_some() {
        return gpu_helpers::resident_gpu_value(handle);
    }
    if !runmat_accelerate_api::handle_is_logical(&handle)
        && runmat_accelerate_api::handle_storage(&handle)
            == runmat_accelerate_api::GpuTensorStorage::Real
    {
        let result = {
            let _metadata = gpu_helpers::ResidencyRestoreGuard::new(&handle);
            provider.unary_ceil(&handle).await
        };
        match result {
            Ok(output) => {
                return super::unary::validate_provider_output(
                    provider,
                    &handle,
                    output,
                    BUILTIN_NAME,
                    &CEIL_ERROR_INTERNAL,
                )
            }
            Err(error) if gpu_helpers::provider_hook_allows_host_fallback(&error) => {}
            Err(error) => {
                return Err(builtin_error_with_detail(
                    &CEIL_ERROR_INTERNAL,
                    format!("provider unary_ceil failed: {error}"),
                ))
            }
        }
    }
    let host = {
        let _metadata = gpu_helpers::ResidencyRestoreGuard::new(&handle);
        gpu_helpers::download_value_preserving_residency_async(provider, &handle).await?
    };
    let ceiled = ceil_host_value(host)?;
    gpu_helpers::restore_class_preserving_value(&handle, ceiled, BUILTIN_NAME)
}

fn apply_ceil_scalar(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    value.ceil()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::common::test_support;
    use crate::RuntimeError;
    use futures::executor::block_on;
    use runmat_accelerate_api::HostTensorView;
    use runmat_builtins::{
        BuiltinIntegerBackendRule, BuiltinIntegerComputationDomain,
        BuiltinIntegerInputAvailability, BuiltinIntegerOutputClassRule,
    };
    use runmat_value::{CharArray, IntValue, IntegerStorage, LogicalArray, Tensor, Value};

    fn ceil_builtin(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
        block_on(super::ceil_builtin(
            None,
            value,
            crate::builtins::common::test_support::builtin_arguments(rest),
        ))
        .map(|owned| owned.value().clone())
    }

    fn assert_error_contains(error: RuntimeError, needle: &str) {
        assert!(
            error.message().contains(needle),
            "unexpected error: {}",
            error.message()
        );
    }

    #[test]
    fn ceil_tensor_preserves_native_single_storage() {
        let input = Tensor::from_f32(vec![1.25, -1.75], vec![1, 2]).unwrap();
        let output = ceil_tensor(input).unwrap();

        assert_eq!(
            output.into_numeric_storage().unwrap(),
            NumericStorage::F32(vec![2.0, -1.0])
        );
    }

    #[test]
    fn ceil_rejects_excess_outputs() {
        let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
        let error = ceil_builtin(Value::Num(1.25), Vec::new())
            .expect_err("ceil must reject excess outputs");
        assert_eq!(error.identifier(), Some("RunMat:ceil:TooManyOutputs"));
    }

    #[test]
    fn ceil_descriptor_exposes_matlab_form() {
        let labels: Vec<&str> = CEIL_DESCRIPTOR
            .signatures
            .iter()
            .map(|sig| sig.label)
            .collect();
        assert_eq!(labels, vec!["Y = ceil(X)", "Y = ceil(t, unit)"]);
        assert_eq!(CEIL_INTEGER_CAPABILITIES.len(), 1);
        let capability = &CEIL_INTEGER_CAPABILITIES[0];
        assert_eq!(capability.inputs[0].classes.len(), 8);
        assert_eq!(
            capability.inputs[0].availability,
            BuiltinIntegerInputAvailability::Documented
        );
        assert_eq!(
            capability.computation_domain,
            BuiltinIntegerComputationDomain::ExactInteger
        );
        assert_eq!(
            capability.output_class,
            BuiltinIntegerOutputClassRule::PreserveInput
        );
        assert_eq!(capability.backend, BuiltinIntegerBackendRule::HostAndGpu);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_scalar_positive_and_negative() {
        let value = Value::Num(-2.7);
        let result = ceil_builtin(value, Vec::new()).expect("ceil");
        match result {
            Value::Num(v) => assert_eq!(v, -2.0),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_integer_tensor() {
        let tensor = Tensor::new(vec![1.2, 4.7, -3.4, 5.0], vec![2, 2]).unwrap();
        let result = ceil_builtin(Value::Tensor(tensor), Vec::new()).expect("ceil");
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), [2, 2]);
                assert_eq!(t.materialize_f64(), vec![2.0, 5.0, -3.0, 5.0]);
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
        let sparse = runmat_value::SparseTensor::new(
            1_000_000,
            2,
            vec![0, 1, 2],
            vec![2, 999_999],
            vec![-0.7, 3.2],
        )
        .unwrap();
        let Value::SparseTensor(out) =
            ceil_builtin(Value::SparseTensor(sparse), Vec::new()).unwrap()
        else {
            panic!("rounding should preserve sparse storage");
        };
        assert_eq!((out.rows, out.cols), (1_000_000, 2));
        assert_eq!(out.nnz(), 1);
        assert_eq!(out.row_indices[0], 999_999);
        assert_eq!(out.numeric_value_at(0).unwrap().materialize_f64(), 4.);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_complex_value() {
        let result = ceil_builtin(Value::Complex(1.7, -2.3), Vec::new()).expect("ceil");
        match result {
            Value::Complex(re, im) => {
                assert_eq!(re, 2.0);
                assert_eq!(im, -2.0);
            }
            other => panic!("expected complex result, got {other:?}"),
        }
    }

    #[test]
    fn ceil_complex_tensor_preserves_native_single_storage() {
        let input = ComplexTensor::from_complex_storage(
            ComplexStorage::F32(vec![(1.2, -2.3), (-0.1, 4.0)].into()),
            vec![1, 2],
        )
        .unwrap();
        let Value::ComplexTensor(output) = ceil_complex_tensor(input).unwrap() else {
            panic!("expected complex tensor");
        };
        assert_eq!(
            output.into_complex_storage(),
            ComplexStorage::F32(vec![(2.0, -2.0), (-0.0, 4.0)].into())
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_char_array_to_tensor() {
        let chars = CharArray::from_unicode_scalars("AB".chars().collect(), 1, 2).unwrap();
        let result = ceil_builtin(Value::CharArray(chars), Vec::new()).expect("ceil");
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), [1, 2]);
                assert_eq!(t.materialize_f64(), vec![65.0, 66.0]);
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_logical_array_remains_same() {
        let logical = LogicalArray::new(vec![1, 0, 1, 1], vec![2, 2]).unwrap();
        let result = ceil_builtin(Value::LogicalArray(logical), Vec::new()).expect("ceil");
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), [2, 2]);
                assert_eq!(t.materialize_f64(), vec![1.0, 0.0, 1.0, 1.0]);
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_int_value_passthrough() {
        let result = ceil_builtin(Value::Int(IntValue::I32(-4)), Vec::new()).expect("ceil");
        match result {
            Value::Int(IntValue::I32(v)) => assert_eq!(v, -4),
            other => panic!("expected int32 scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_read_typed_integer_storage_exactly() {
        let scalar =
            Tensor::new_integer(IntegerStorage::I64(vec![i64::MAX]), vec![1, 1]).expect("integer");
        assert_eq!(
            ceil_builtin(Value::Tensor(scalar), Vec::new()).expect("ceil"),
            Value::Int(IntValue::I64(i64::MAX))
        );

        let tensor = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 3]), vec![1, 2])
            .expect("integer");
        match ceil_builtin(Value::Tensor(tensor), Vec::new()).expect("ceil") {
            Value::Tensor(out) => {
                assert_eq!(out.shape(), [1, 2]);
                assert_eq!(
                    out.integer_storage(),
                    Some(&IntegerStorage::U64(vec![u64::MAX, 3]))
                );
            }
            other => panic!("expected typed integer tensor, got {other:?}"),
        }
    }

    #[test]
    fn ceil_table_preserves_every_integer_variable_class() {
        let columns = vec![
            Tensor::new_integer(IntegerStorage::I8(vec![-3, 4]), vec![2, 1]).unwrap(),
            Tensor::new_integer(IntegerStorage::I16(vec![-3, 4]), vec![2, 1]).unwrap(),
            Tensor::new_integer(IntegerStorage::I32(vec![-3, 4]), vec![2, 1]).unwrap(),
            Tensor::new_integer(IntegerStorage::I64(vec![i64::MIN, i64::MAX]), vec![2, 1]).unwrap(),
            Tensor::new_integer(IntegerStorage::U8(vec![3, 4]), vec![2, 1]).unwrap(),
            Tensor::new_integer(IntegerStorage::U16(vec![3, 4]), vec![2, 1]).unwrap(),
            Tensor::new_integer(IntegerStorage::U32(vec![3, 4]), vec![2, 1]).unwrap(),
            Tensor::new_integer(IntegerStorage::U64(vec![0, u64::MAX]), vec![2, 1]).unwrap(),
        ];
        let names = (0..columns.len())
            .map(|index| format!("V{index}"))
            .collect::<Vec<_>>();
        let expected = columns.clone();
        let input = crate::builtins::table::table_from_columns(
            names,
            columns.into_iter().map(Value::Tensor).collect(),
        )
        .unwrap();
        let output = block_on(super::ceil_builtin(
            None,
            input,
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .unwrap();
        let Value::Object(output) = output.value() else {
            panic!("expected table output");
        };
        let variables = crate::builtins::table::table_variables(output).unwrap();
        for (value, expected) in variables.fields.values().zip(expected) {
            assert_eq!(value, &Value::Tensor(expected));
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_gpu_provider_roundtrip() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![0.2, 1.9, -0.1, -3.8], vec![2, 2]).unwrap();
            let view = HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result = ceil_builtin(Value::GpuTensor(handle), Vec::new()).expect("ceil");
            let gathered = test_support::gather(result).expect("gather");
            assert_eq!(gathered.shape(), [2, 2]);
            assert_eq!(gathered.materialize_f64(), vec![1.0, 2.0, 0.0, -3.0]);
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_nan_and_inf_preserved() {
        let tensor =
            Tensor::new(vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY], vec![3, 1]).unwrap();
        let result = ceil_builtin(Value::Tensor(tensor), Vec::new()).expect("ceil");
        match result {
            Value::Tensor(t) => {
                assert!(t.materialize_f64()[0].is_nan());
                assert!(
                    t.materialize_f64()[1].is_infinite()
                        && t.materialize_f64()[1].is_sign_positive()
                );
                assert!(
                    t.materialize_f64()[2].is_infinite()
                        && t.materialize_f64()[2].is_sign_negative()
                );
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_string_input_errors() {
        let err = ceil_builtin(Value::from("hello"), Vec::new()).unwrap_err();
        assert_error_contains(err, "numeric");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_rejects_non_matlab_extra_forms() {
        let digits = ceil_builtin(Value::Num(1.2), vec![Value::Num(2.0)]).unwrap_err();
        assert_error_contains(digits, "exactly one input");
        let like =
            ceil_builtin(Value::Num(1.2), vec![Value::from("like"), Value::Num(0.0)]).unwrap_err();
        assert_error_contains(like, "exactly one input");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn ceil_bool_value() {
        let result = ceil_builtin(Value::Bool(true), Vec::new()).expect("ceil");
        match result {
            Value::Num(v) => assert_eq!(v, 1.0),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[cfg(feature = "wgpu")]
    fn ceil_wgpu_matches_cpu() {
        let _ = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
            runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
        );
        let t = Tensor::new(vec![0.3, 1.1, -0.2, -1.7], vec![2, 2]).unwrap();
        let cpu = ceil_numeric(Value::Tensor(t.clone())).unwrap();
        let view = HostTensorView {
            data: &t.materialize_f64(),
            shape: t.shape(),
        };
        let h = runmat_accelerate_api::provider()
            .unwrap()
            .upload(&view)
            .unwrap();
        let gpu = block_on(ceil_gpu(h)).unwrap();
        let gathered = test_support::gather(gpu).expect("gather");
        match (cpu, gathered) {
            (Value::Tensor(ct), gt) => {
                assert_eq!(gt.shape(), ct.shape());
                assert_eq!(gt.materialize_f64(), ct.materialize_f64());
            }
            (Value::Num(c), gt) => {
                assert_eq!(gt.materialize_f64(), vec![c]);
            }
            other => panic!("unexpected comparison {other:?}"),
        }
    }

    #[test]
    #[cfg(feature = "wgpu")]
    fn ceil_wgpu_preserves_all_integer_handles_and_exact_storage() {
        if runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
            runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
        )
        .is_err()
        {
            return;
        }
        let provider = runmat_accelerate_api::provider().expect("WGPU provider");
        let inputs = vec![
            Tensor::new_integer(IntegerStorage::I8(vec![i8::MIN, i8::MAX]), vec![1, 2]).unwrap(),
            Tensor::new_integer(IntegerStorage::I16(vec![i16::MIN, i16::MAX]), vec![1, 2]).unwrap(),
            Tensor::new_integer(IntegerStorage::I32(vec![i32::MIN, i32::MAX]), vec![1, 2]).unwrap(),
            Tensor::new_integer(IntegerStorage::I64(vec![i64::MIN, i64::MAX]), vec![1, 2]).unwrap(),
            Tensor::new_integer(IntegerStorage::U8(vec![0, u8::MAX]), vec![1, 2]).unwrap(),
            Tensor::new_integer(IntegerStorage::U16(vec![0, u16::MAX]), vec![1, 2]).unwrap(),
            Tensor::new_integer(IntegerStorage::U32(vec![0, u32::MAX]), vec![1, 2]).unwrap(),
            Tensor::new_integer(IntegerStorage::U64(vec![0, u64::MAX]), vec![1, 2]).unwrap(),
        ];
        for input in inputs {
            let expected = input.clone();
            let handle = gpu_helpers::upload_tensor(provider, &input).expect("integer upload");
            let buffer_id = handle.buffer_id();
            let Value::GpuTensor(output) = block_on(super::ceil_gpu(handle)).unwrap() else {
                panic!("expected resident integer output");
            };
            assert_eq!(
                output.buffer_id(),
                buffer_id,
                "integer ceil must be identity"
            );
            let gathered = test_support::gather(Value::GpuTensor(output)).expect("gather");
            assert_eq!(gathered, expected);
        }
    }
}
