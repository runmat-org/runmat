//! MATLAB-compatible `floor` builtin with GPU-aware semantics for RunMat.

use runmat_accelerate_api::GpuTensorHandle;
use runmat_builtins::{
    BuiltinErrorDescriptor, FLOOR_ERROR_INTERNAL, FLOOR_ERROR_INVALID_ARGUMENT,
    FLOOR_ERROR_INVALID_INPUT, FLOOR_ERROR_TOO_MANY_OUTPUTS,
};
#[cfg(test)]
use runmat_builtins::{FLOOR_DESCRIPTOR, FLOOR_INTEGER_CAPABILITIES};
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

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::math::rounding::floor")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "floor",
    op_kind: GpuOpKind::Elementwise,
    supported_precisions: &[ScalarType::F32, ScalarType::F64],
    broadcast: BroadcastSemantics::Matlab,
    provider_hooks: &[ProviderHook::Unary { name: "unary_floor" }],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes:
        "Providers may execute floor directly on the device; the runtime gathers to the host when unary_floor is unavailable.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::math::rounding::floor")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "floor",
    shape: ShapeRequirements::BroadcastCompatible,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: Some(FusionKernelTemplate {
        scalar_precisions: &[ScalarType::F32, ScalarType::F64],
        wgsl_body: crate::builtins::common::spec::FusionExprBuilder::new(|ctx, writer| {
            let input = ctx.inputs.first().ok_or(FusionError::MissingInput(0))?;
            writer.write_formatted(format_args!("floor({input})"))
        }),
    }),
    reduction: None,
    emits_nan: false,
    notes: "Fusion planner emits WGSL `floor` calls; providers can substitute custom kernels when available.",
};

const BUILTIN_NAME: &str = "floor";

fn builtin_error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl AsRef<str>,
) -> RuntimeError {
    super::unary::error_with_detail(BUILTIN_NAME, error, detail.as_ref())
}

#[runtime_builtin(
    name = "floor",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::rounding::floor",
    context = true
)]
async fn floor_builtin(
    runtime: Option<RuntimeContext>,
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    super::unary::reject_excess_outputs(BUILTIN_NAME, &FLOOR_ERROR_TOO_MANY_OUTPUTS)?;
    if crate::builtins::duration::is_duration_object(&value) {
        return super::unary::round_duration(
            runtime.as_ref(),
            BUILTIN_NAME,
            &FLOOR_ERROR_INVALID_ARGUMENT,
            &value,
            rest.view(),
            f64::floor,
        );
    }
    if !rest.is_empty() {
        return Err(builtin_error_with_detail(
            &FLOOR_ERROR_INVALID_ARGUMENT,
            "floor accepts exactly one input",
        ));
    }
    crate::builtins::common::validation::reject_typed_complex_integer(&value, BUILTIN_NAME)?;
    super::preparation::unary(
        runtime.as_ref(),
        &runmat_builtins::FLOOR_CATALOG_ENTRY,
        value,
        floor_value,
    )
    .await
}

async fn floor_value(value: Value) -> BuiltinResult<RootedValue> {
    let _input =
        RootedValueLease::for_traced(&value).map_err(|error| error.into_runtime_error())?;
    match value {
        Value::GpuTensor(handle) => super::unary::root_output(floor_gpu(handle).await?),
        Value::Object(object) if crate::builtins::table::is_tabular_object(&object) => {
            floor_table(object).await
        }
        other => super::unary::root_output(floor_host_value(other)?),
    }
}

async fn floor_table(object: ObjectInstance) -> BuiltinResult<RootedValue> {
    let variables = crate::builtins::table::table_variables(&object)
        .map_err(|err| builtin_error_with_detail(&FLOOR_ERROR_INVALID_INPUT, err.message))?;
    let mut names = Vec::with_capacity(variables.fields.len());
    let mut rounded = RootedValuesBuilder::with_capacity(variables.fields.len());
    for (name, value) in variables.into_fields_unbounded() {
        crate::builtins::common::validation::reject_typed_complex_integer(&value, BUILTIN_NAME)?;
        let value = match value {
            Value::GpuTensor(handle) => floor_gpu(handle).await?,
            Value::Object(_) => {
                return Err(builtin_error_with_detail(
                    &FLOOR_ERROR_INVALID_INPUT,
                    format!("table variable {name} does not support floor"),
                ))
            }
            other => floor_host_value(other)?,
        };
        names.push(name);
        rounded.push_owned(super::unary::root_output(value)?);
    }
    let rounded = rounded
        .finish()
        .map_err(|error| error.into_runtime_error())?;
    crate::builtins::table::table_replace_variables_like_owned(&object, names, rounded)
        .map_err(|err| builtin_error_with_detail(&FLOOR_ERROR_INTERNAL, err.message))
}

fn floor_host_value(value: Value) -> BuiltinResult<Value> {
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
                "floor",
                true,
                |x, y| (x.floor(), y.floor()),
            )
        }
        Value::Complex(re, im) => Ok(Value::Complex(
            apply_floor_scalar(re),
            apply_floor_scalar(im),
        )),
        Value::ComplexTensor(ct) => floor_complex_tensor(ct),
        Value::CharArray(ca) => floor_char_array(ca),
        Value::LogicalArray(logical) => {
            let tensor = tensor::logical_to_tensor(&logical)
                .map_err(|err| builtin_error_with_detail(&FLOOR_ERROR_INVALID_INPUT, err))?;
            Ok(tensor::tensor_into_value(floor_tensor(tensor)?))
        }
        Value::String(_) | Value::StringArray(_) => Err(builtin_error_with_detail(
            &FLOOR_ERROR_INVALID_INPUT,
            "expected numeric or logical input",
        )),
        other => floor_numeric(other),
    }
}

fn floor_numeric(value: Value) -> BuiltinResult<Value> {
    let tensor = tensor::value_into_tensor_for("floor", value)
        .map_err(|err| builtin_error_with_detail(&FLOOR_ERROR_INVALID_INPUT, err))?;
    let floored = floor_tensor(tensor)?;
    Ok(tensor::tensor_into_value(floored))
}

fn floor_tensor(tensor: Tensor) -> BuiltinResult<Tensor> {
    let shape = tensor.shape().to_vec();
    let storage = tensor
        .into_numeric_storage()
        .map_err(|err| builtin_error_with_detail(&FLOOR_ERROR_INTERNAL, err))?;
    let output = match storage {
        NumericStorage::F64(values) => {
            NumericStorage::F64(values.into_iter().map(apply_floor_scalar).collect())
        }
        NumericStorage::F32(values) => {
            NumericStorage::F32(values.into_iter().map(f32::floor).collect())
        }
        integer => integer,
    };
    Tensor::from_numeric_storage(output, shape)
        .map_err(|err| builtin_error_with_detail(&FLOOR_ERROR_INTERNAL, err))
}

fn floor_complex_tensor(ct: ComplexTensor) -> BuiltinResult<Value> {
    let (storage, shape) = ct.into_complex_storage_and_shape();
    let storage = match storage {
        ComplexStorage::F64(values) => ComplexStorage::F64(
            values
                .into_iter()
                .map(|(re, im)| (apply_floor_scalar(re), apply_floor_scalar(im)))
                .collect(),
        ),
        ComplexStorage::F32(values) => ComplexStorage::F32(
            values
                .into_iter()
                .map(|(re, im)| (re.floor(), im.floor()))
                .collect(),
        ),
        ComplexStorage::Integer(_) => {
            return Err(builtin_error_with_detail(
                &FLOOR_ERROR_INVALID_INPUT,
                "operations involving complex numbers with integer types are not supported",
            ))
        }
    };
    let tensor = ComplexTensor::from_complex_storage(storage, shape)
        .map_err(|e| builtin_error_with_detail(&FLOOR_ERROR_INTERNAL, e))?;
    Ok(Value::ComplexTensor(tensor))
}

fn floor_char_array(ca: CharArray) -> BuiltinResult<Value> {
    let mut data = Vec::with_capacity(ca.data().len());
    for ch in ca.to_column_major() {
        data.push(apply_floor_scalar(u32::from(ch.raw()) as f64));
    }
    let tensor = Tensor::new(data, ca.shape)
        .map_err(|e| builtin_error_with_detail(&FLOOR_ERROR_INTERNAL, e))?;
    Ok(Value::Tensor(tensor))
}

async fn floor_gpu(handle: GpuTensorHandle) -> BuiltinResult<Value> {
    let provider = super::unary::input_provider(&handle, BUILTIN_NAME, &FLOOR_ERROR_INTERNAL)?;
    if runmat_accelerate_api::handle_integer_type(&handle).is_some() {
        return gpu_helpers::resident_gpu_value(handle);
    }
    if !runmat_accelerate_api::handle_is_logical(&handle)
        && runmat_accelerate_api::handle_storage(&handle)
            == runmat_accelerate_api::GpuTensorStorage::Real
    {
        let result = {
            let _metadata = gpu_helpers::ResidencyRestoreGuard::new(&handle);
            provider.unary_floor(&handle).await
        };
        match result {
            Ok(output) => {
                return super::unary::validate_provider_output(
                    provider,
                    &handle,
                    output,
                    BUILTIN_NAME,
                    &FLOOR_ERROR_INTERNAL,
                )
            }
            Err(error) if gpu_helpers::provider_hook_allows_host_fallback(&error) => {}
            Err(error) => {
                return Err(builtin_error_with_detail(
                    &FLOOR_ERROR_INTERNAL,
                    format!("provider unary_floor failed: {error}"),
                ))
            }
        }
    }
    let host = {
        let _metadata = gpu_helpers::ResidencyRestoreGuard::new(&handle);
        gpu_helpers::download_value_preserving_residency_async(provider, &handle).await?
    };
    let floored = floor_host_value(host)?;
    gpu_helpers::restore_class_preserving_value(&handle, floored, BUILTIN_NAME)
}

fn apply_floor_scalar(value: f64) -> f64 {
    if !value.is_finite() {
        return value;
    }
    value.floor()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::common::test_support;
    use crate::builtins::math::rounding::unary;
    use crate::RuntimeError;
    use futures::executor::block_on;
    use runmat_accelerate_api::HostTensorView;
    use runmat_builtins::{
        BuiltinIntegerBackendRule, BuiltinIntegerComputationDomain,
        BuiltinIntegerInputAvailability, BuiltinIntegerOutputClassRule,
    };
    use runmat_value::{
        ComplexStorage, ComplexTensor, IntValue, IntegerStorage, LogicalArray, Tensor, Value,
    };

    fn floor_builtin(value: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
        block_on(super::floor_builtin(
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
    fn floor_tensor_preserves_native_single_storage() {
        let input = Tensor::from_f32(vec![1.75, -1.25], vec![1, 2]).unwrap();
        let output = floor_tensor(input).unwrap();

        assert_eq!(
            output.into_numeric_storage().unwrap(),
            NumericStorage::F32(vec![1.0, -2.0])
        );
    }

    #[test]
    fn floor_rejects_excess_outputs() {
        let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
        let error = floor_builtin(Value::Num(1.25), Vec::new())
            .expect_err("floor must reject excess outputs");
        assert_eq!(error.identifier(), Some("RunMat:floor:TooManyOutputs"));
    }

    #[test]
    fn floor_descriptor_exposes_matlab_form() {
        let labels: Vec<&str> = FLOOR_DESCRIPTOR
            .signatures
            .iter()
            .map(|sig| sig.label)
            .collect();
        assert_eq!(labels, vec!["Y = floor(X)", "Y = floor(t, unit)"]);
        assert_eq!(FLOOR_INTEGER_CAPABILITIES.len(), 1);
        let capability = &FLOOR_INTEGER_CAPABILITIES[0];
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
    fn floor_scalar_positive_and_negative() {
        let value = Value::Num(-2.7);
        let result = floor_builtin(value, Vec::new()).expect("floor");
        match result {
            Value::Num(v) => assert_eq!(v, -3.0),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn floor_integer_tensor() {
        let tensor = Tensor::new(vec![1.2, 4.7, -3.4, 5.0], vec![2, 2]).unwrap();
        let result = floor_builtin(Value::Tensor(tensor), Vec::new()).expect("floor");
        match result {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), [2, 2]);
                assert_eq!(t.materialize_f64(), vec![1.0, 4.0, -4.0, 5.0]);
            }
            other => panic!("expected tensor result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn floor_complex_value() {
        let result = floor_builtin(Value::Complex(1.7, -2.3), Vec::new()).expect("floor");
        match result {
            Value::Complex(re, im) => {
                assert_eq!(re, 1.0);
                assert_eq!(im, -3.0);
            }
            other => panic!("expected complex result, got {other:?}"),
        }
    }

    #[test]
    fn floor_complex_tensor_preserves_native_single_storage() {
        let input = ComplexTensor::from_complex_storage(
            ComplexStorage::F32(vec![(1.7, -2.3), (-0.1, 4.0)].into()),
            vec![1, 2],
        )
        .unwrap();
        let Value::ComplexTensor(output) = floor_complex_tensor(input).unwrap() else {
            panic!("expected complex tensor");
        };
        assert_eq!(
            output.into_complex_storage(),
            ComplexStorage::F32(vec![(1.0, -3.0), (-1.0, 4.0)].into())
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn floor_char_array_to_tensor() {
        let chars = CharArray::from_unicode_scalars("AB".chars().collect(), 1, 2).unwrap();
        let result = floor_builtin(Value::CharArray(chars), Vec::new()).expect("floor");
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
    fn floor_logical_array_remains_same() {
        let logical = LogicalArray::new(vec![1, 0, 1, 1], vec![2, 2]).unwrap();
        let result = floor_builtin(Value::LogicalArray(logical), Vec::new()).expect("floor");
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
    fn floor_int_value_passthrough() {
        let result = floor_builtin(Value::Int(IntValue::I32(-4)), Vec::new()).expect("floor");
        match result {
            Value::Int(IntValue::I32(v)) => assert_eq!(v, -4),
            other => panic!("expected int32 scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn floor_read_typed_integer_storage_exactly() {
        let scalar =
            Tensor::new_integer(IntegerStorage::I64(vec![i64::MAX]), vec![1, 1]).expect("integer");
        assert_eq!(
            floor_builtin(Value::Tensor(scalar), Vec::new()).expect("floor"),
            Value::Int(IntValue::I64(i64::MAX))
        );

        let tensor = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 3]), vec![1, 2])
            .expect("integer");
        match floor_builtin(Value::Tensor(tensor), Vec::new()).expect("floor") {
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
    fn floor_table_preserves_every_integer_variable_class() {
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
        let output = block_on(super::floor_builtin(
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

    #[test]
    fn floor_resident_integer_is_an_exact_identity() {
        test_support::with_test_provider(|provider| {
            let input =
                Tensor::new_integer(IntegerStorage::U64(vec![0, u64::MAX]), vec![1, 2]).unwrap();
            let handle = gpu_helpers::upload_tensor(provider, &input).expect("integer upload");
            let buffer_id = handle.buffer_id();
            let Value::GpuTensor(output) = block_on(super::floor_gpu(handle)).unwrap() else {
                panic!("expected resident integer output");
            };
            assert_eq!(output.buffer_id(), buffer_id);
            assert_eq!(
                test_support::gather(Value::GpuTensor(output)).unwrap(),
                input
            );
        });
    }

    #[test]
    fn floor_rejects_aliased_or_mistyped_native_outputs_without_freeing_input() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![1.25], vec![1, 1]).unwrap();
            let input = gpu_helpers::upload_tensor(provider, &tensor).expect("input upload");
            assert!(unary::validate_provider_output(
                provider,
                &input,
                input.clone(),
                BUILTIN_NAME,
                &FLOOR_ERROR_INTERNAL,
            )
            .is_err());
            assert_eq!(
                test_support::gather(Value::GpuTensor(input.clone()))
                    .expect("input remains live")
                    .materialize_f64(),
                vec![1.25]
            );

            let logical = provider
                .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                    data: &[1],
                    shape: &[1, 1],
                })
                .expect("logical upload");
            let logical_physical = logical.allocation_lease().downgrade();
            assert!(unary::validate_provider_output(
                provider,
                &input,
                logical,
                BUILTIN_NAME,
                &FLOOR_ERROR_INTERNAL,
            )
            .is_err());

            assert!(logical_physical.acquire().is_none());

            let integer_tensor =
                Tensor::new_integer(IntegerStorage::U8(vec![1]), vec![1, 1]).unwrap();
            let integer =
                gpu_helpers::upload_tensor(provider, &integer_tensor).expect("integer upload");
            let integer_physical = integer.allocation_lease().downgrade();
            assert!(unary::validate_provider_output(
                provider,
                &input,
                integer,
                BUILTIN_NAME,
                &FLOOR_ERROR_INTERNAL,
            )
            .is_err());
            assert!(integer_physical.acquire().is_none());
            input.allocation_lease().validate_live().unwrap();
            let physical = input.allocation_lease().downgrade();
            input.release().expect("release input");
            assert!(physical.acquire().is_none());
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn floor_gpu_provider_roundtrip() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![0.2, 1.9, -0.1, -3.8], vec![2, 2]).unwrap();
            let view = HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result = floor_builtin(Value::GpuTensor(handle), Vec::new()).expect("floor");
            let gathered = test_support::gather(result).expect("gather");
            assert_eq!(gathered.shape(), [2, 2]);
            assert_eq!(gathered.materialize_f64(), vec![0.0, 1.0, -1.0, -4.0]);
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn floor_string_input_errors() {
        let err = floor_builtin(Value::from("hello"), Vec::new()).unwrap_err();
        assert_error_contains(err, "numeric");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn floor_rejects_non_matlab_extra_forms() {
        let digits = floor_builtin(Value::Num(1.2), vec![Value::Num(2.0)]).unwrap_err();
        assert_error_contains(digits, "exactly one input");
        let like =
            floor_builtin(Value::Num(1.2), vec![Value::from("like"), Value::Num(0.0)]).unwrap_err();
        assert_error_contains(like, "exactly one input");
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn floor_bool_value() {
        let result = floor_builtin(Value::Bool(true), Vec::new()).expect("floor");
        match result {
            Value::Num(v) => assert_eq!(v, 1.0),
            other => panic!("expected scalar result, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[cfg(feature = "wgpu")]
    fn floor_wgpu_matches_cpu() {
        let _ = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
            runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
        );
        let t = Tensor::new(vec![0.3, 1.1, -0.2, -1.7], vec![2, 2]).unwrap();
        let cpu = floor_numeric(Value::Tensor(t.clone())).unwrap();
        let view = HostTensorView {
            data: &t.materialize_f64(),
            shape: t.shape(),
        };
        let h = runmat_accelerate_api::provider()
            .unwrap()
            .upload(&view)
            .unwrap();
        let gpu = block_on(floor_gpu(h)).unwrap();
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
}
