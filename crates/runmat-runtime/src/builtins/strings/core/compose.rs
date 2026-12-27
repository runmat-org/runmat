//! MATLAB-compatible `compose` builtin that formats data into text arrays.
use runmat_builtins::{
    BuiltinErrorDescriptor, COMPOSE_DESCRIPTOR, COMPOSE_ERROR_INTERNAL, COMPOSE_ERROR_INVALID_DATA,
    COMPOSE_ERROR_INVALID_FORMAT_SPEC, COMPOSE_ERROR_TOO_MANY_OUTPUTS,
    COMPOSE_RESIDENT_INPUT_EXTENSION,
};
use runmat_macros::runtime_builtin;
use runmat_value::{CellArray, CharArray, StringArray, Value};

use crate::builtins::common::map_control_flow_with_builtin;
use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::strings::core::string::{
    compose_arguments, extract_format_spec, FormatSpecData,
};
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult, RuntimeError};

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::strings::core::compose")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "compose",
    op_kind: GpuOpKind::Custom("format"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "Formatting always executes on the CPU; GPU tensors are gathered before substitution.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::strings::core::compose")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "compose",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: false,
    notes: "Formatting builtin; not eligible for fusion and materialises host text arrays.",
};

const BUILTIN_NAME: &str = "compose";

fn compose_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    compose_error_with_message(error.message, error)
}

fn compose_error_with_message(
    message: impl Into<String>,
    error: &'static BuiltinErrorDescriptor,
) -> RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn remap_compose_flow(mut err: RuntimeError) -> RuntimeError {
    err = map_control_flow_with_builtin(err, BUILTIN_NAME);
    if let Some(message) = err.message.strip_prefix("string: ") {
        err.message = format!("compose: {message}");
        return err;
    }
    if !err.message.starts_with("compose: ") {
        err.message = format!("compose: {}", err.message);
    }
    err
}

#[runtime_builtin(
    name = "compose",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::core::compose"
)]
async fn compose_builtin(
    format_spec: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &COMPOSE_DESCRIPTOR,
        &COMPOSE_ERROR_TOO_MANY_OUTPUTS,
        "compose",
    )?;
    if !rest.is_empty() && matches!(format_spec, Value::Cell(_)) {
        return Err(compose_error_with_message(
            "compose: cellstr formatSpec is supported only by compose(formatSpec)",
            &COMPOSE_ERROR_INVALID_FORMAT_SPEC,
        ));
    }
    if rest.iter().any(|value| matches!(value, Value::Cell(_))) {
        return Err(compose_error_with_message(
            "compose: cell-array data arguments are outside the documented input domain",
            &COMPOSE_ERROR_INVALID_DATA,
        ));
    }
    if matches!(format_spec, Value::GpuTensor(_))
        || rest
            .iter()
            .any(|value| matches!(value, Value::GpuTensor(_)))
    {
        crate::compatibility::ensure_builtin_extension_enabled(
            &COMPOSE_RESIDENT_INPUT_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    let char_format = matches!(format_spec, Value::CharArray(_) | Value::Cell(_));
    let format_value = gather_if_needed_async(&format_spec)
        .await
        .map_err(remap_compose_flow)?;
    let mut gathered_args = Vec::with_capacity(rest.len());
    for arg in rest {
        let gathered = gather_if_needed_async(&arg)
            .await
            .map_err(remap_compose_flow)?;
        gathered_args.push(gathered);
    }

    if gathered_args.is_empty() {
        let spec = extract_format_spec(format_value)
            .await
            .map_err(remap_compose_flow)?;
        let array = format_spec_data_to_string_array(spec)?;
        if char_format {
            return string_array_to_cellstr(array);
        }
        return Ok(Value::StringArray(array));
    }

    let formatted = compose_arguments(format_value, gathered_args)
        .await
        .map_err(remap_compose_flow)?;
    if char_format {
        return string_array_to_cellstr(formatted);
    }
    Ok(Value::StringArray(formatted))
}

fn string_array_to_cellstr(formatted: StringArray) -> BuiltinResult<Value> {
    let shape = formatted.shape.to_vec();
    let values = formatted
        .data()
        .iter()
        .map(|text| match text.as_str() {
            Some(text) => Value::CharArray(CharArray::new_row(text)),
            None => Value::String(runmat_value::StringElement::Missing),
        })
        .collect();
    CellArray::from_column_major(values, shape)
        .map(Value::Cell)
        .map_err(|_| compose_error(&COMPOSE_ERROR_INTERNAL))
}

fn format_spec_data_to_string_array(spec: FormatSpecData) -> BuiltinResult<StringArray> {
    let shape = if spec.shape.is_empty() {
        match spec.specs.len() {
            0 => vec![0, 0],
            1 => vec![1, 1],
            len => vec![len, 1],
        }
    } else {
        spec.shape
    };
    if spec
        .specs
        .iter()
        .any(|s| s.as_str().is_some_and(|text| text.contains('\\')))
    {
        let mut decoded = Vec::with_capacity(spec.specs.len());
        for element in spec.specs.iter() {
            decoded.push(match element.as_str() {
                Some(text) => {
                    crate::builtins::common::format::decode_escape_sequences("compose", text)?
                        .into()
                }
                None => runmat_value::StringElement::Missing,
            });
        }
        return StringArray::from_elements_unbounded(decoded, shape)
            .map_err(|_| compose_error(&COMPOSE_ERROR_INTERNAL));
    }
    StringArray::from_shared_storage(spec.specs, runmat_value::SharedShape::new_unmanaged(shape))
        .map_err(|_| compose_error(&COMPOSE_ERROR_INTERNAL))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::common::test_support;
    use runmat_builtins::{infer_catalog_call, COMPOSE_CATALOG_ENTRY};
    use runmat_types::{
        CallRequest, LiteralContext, OutputSelection, RequestedOutputCount, StorageFact, ValueFact,
        ValueKindFact,
    };
    use runmat_value::{IntValue, IntegerStorage, Tensor};

    fn compose_builtin(format_spec: Value, rest: Vec<Value>) -> BuiltinResult<Value> {
        futures::executor::block_on(super::compose_builtin(
            format_spec,
            crate::builtins::common::test_support::builtin_arguments(rest),
        ))
    }

    fn error_message(err: crate::RuntimeError) -> String {
        err.message().to_string()
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn compose_scalar_numeric() {
        let result = compose_builtin(Value::from("Count %d"), vec![Value::Int(IntValue::I32(7))])
            .expect("compose");
        match result {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 1]);
                assert_eq!(sa.data(), vec!["Count 7".to_string()]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn compose_broadcasts_scalar_spec() {
        let matrix = Tensor::new(vec![1., 3., 2., 4., 5., 6.], vec![2, 3]).unwrap();
        let Value::StringArray(result) =
            compose_builtin(Value::from("%d-%02d"), vec![Value::Tensor(matrix)]).unwrap()
        else {
            panic!("expected strings")
        };
        assert_eq!(result.shape, [2, 2]);
        assert_eq!(
            result.data(),
            vec![
                "1-02".to_string(),
                "3-04".to_string(),
                "5-%02d".to_string(),
                "6-%02d".to_string()
            ]
        );
        let tensor = Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap();
        let result = compose_builtin(Value::from("Item %0.0f"), vec![Value::Tensor(tensor)])
            .expect("compose");
        match result {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 2]);
                assert_eq!(sa.data(), vec!["Item 1".to_string(), "Item 2".to_string()]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn compose_without_values_decodes_escapes_and_preserves_shape() {
        let spec = Value::StringArray(
            StringArray::new(vec![r"a\tb".into(), "beta".into()], vec![1, 2]).unwrap(),
        );
        let result = compose_builtin(spec, Vec::new()).expect("compose");
        match result {
            Value::StringArray(sa) => {
                assert_eq!(sa.shape, vec![1, 2]);
                assert_eq!(sa.data(), vec!["a\tb".to_string(), "beta".to_string()]);
            }
            other => panic!("expected string array, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn compose_mismatched_lengths_errors() {
        let spec = Value::StringArray(
            StringArray::new(vec!["%d".into(), "%d".into()], vec![1, 2]).unwrap(),
        );
        let tensor = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
        let err = error_message(compose_builtin(spec, vec![Value::Tensor(tensor)]).unwrap_err());
        assert!(
            err.starts_with("compose: "),
            "expected compose prefix, got {err}"
        );
        assert!(
            err.contains("format data arguments must be scalars or match formatSpec size"),
            "unexpected error text: {err}"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn compose_gpu_argument() {
        test_support::with_test_provider(|provider| {
            let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
            let tensor = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
            let view = runmat_accelerate_api::HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let result =
                compose_builtin(Value::from("Value %0.0f"), vec![Value::GpuTensor(handle)])
                    .expect("compose");
            match result {
                Value::StringArray(sa) => {
                    assert_eq!(sa.shape, vec![1, 3]);
                    assert_eq!(
                        sa.data(),
                        vec![
                            "Value 1".to_string(),
                            "Value 2".to_string(),
                            "Value 3".to_string()
                        ]
                    );
                }
                other => panic!("expected string array, got {other:?}"),
            }
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[cfg(feature = "wgpu")]
    fn compose_wgpu_numeric_tensor_matches_cpu() {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
        let _ = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
            runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
        );
        let tensor = Tensor::new(vec![1.25, 2.5, 3.75], vec![1, 3]).unwrap();
        let cpu = compose_builtin(
            Value::from("Value %0.2f"),
            vec![Value::Tensor(tensor.clone())],
        )
        .expect("cpu compose");
        let view = runmat_accelerate_api::HostTensorView {
            data: &tensor.materialize_f64(),
            shape: tensor.shape(),
        };
        let provider = runmat_accelerate_api::provider().expect("wgpu provider");
        let handle = provider.upload(&view).expect("gpu upload");
        let gpu = compose_builtin(Value::from("Value %0.2f"), vec![Value::GpuTensor(handle)])
            .expect("gpu compose");
        match (cpu, gpu) {
            (Value::StringArray(expect), Value::StringArray(actual)) => {
                assert_eq!(actual.shape, expect.shape);
                assert_eq!(actual.data(), expect.data());
            }
            other => panic!("unexpected results {other:?}"),
        }
    }

    #[test]
    fn compose_formats_all_integer_classes_and_wide_values_without_f64_materialization() {
        let cases = vec![
            (IntegerStorage::I8(vec![i8::MIN]), i8::MIN.to_string()),
            (IntegerStorage::I16(vec![i16::MIN]), i16::MIN.to_string()),
            (IntegerStorage::I32(vec![i32::MIN]), i32::MIN.to_string()),
            (IntegerStorage::I64(vec![i64::MIN]), i64::MIN.to_string()),
            (IntegerStorage::U8(vec![u8::MAX]), u8::MAX.to_string()),
            (IntegerStorage::U16(vec![u16::MAX]), u16::MAX.to_string()),
            (IntegerStorage::U32(vec![u32::MAX]), u32::MAX.to_string()),
            (IntegerStorage::U64(vec![u64::MAX]), u64::MAX.to_string()),
        ];
        for (storage, expected) in cases {
            let wide_unsigned = matches!(&storage, IntegerStorage::U64(_));
            let tensor = Tensor::new_integer(storage, vec![1, 1]).expect("integer tensor");
            for extensions in [false, true] {
                let _compat = crate::compatibility::push_runmat_extensions_enabled(extensions);
                let check = |fmt: &str, want: &str| {
                    let Value::StringArray(result) =
                        compose_builtin(Value::from(fmt), vec![Value::Tensor(tensor.clone())])
                            .expect("compose")
                    else {
                        panic!("expected strings")
                    };
                    assert_eq!(result.data(), vec![want.to_owned()]);
                };
                if wide_unsigned {
                    check("%u", &expected);
                }
                check(
                    "%d",
                    if wide_unsigned && !extensions {
                        "1.844674e+19"
                    } else {
                        &expected
                    },
                );
            }
        }
    }

    #[test]
    fn compose_resident_input_is_mode_gated_before_gather() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![1.0], vec![1, 1]).expect("tensor");
            let handle = provider
                .upload(&runmat_accelerate_api::HostTensorView {
                    data: &tensor.materialize_f64(),
                    shape: tensor.shape(),
                })
                .expect("upload");
            let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
            let error = compose_builtin(Value::from("%d"), vec![Value::GpuTensor(handle)])
                .expect_err("resident compose is extension");
            assert_eq!(
                error.identifier(),
                COMPOSE_RESIDENT_INPUT_EXTENSION.error_identifier
            );
        });
    }

    #[test]
    fn compose_rejects_cell_data_before_nested_integer_or_resident_conversion() {
        let wide = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), vec![1, 1])
            .expect("wide integer");
        let cell = runmat_value::CellArray::new(vec![Value::Tensor(wide)], 1, 1).expect("cell");
        let error = compose_builtin(Value::from("%d"), vec![Value::Cell(cell)])
            .expect_err("cell data is outside compose's public domain");
        assert_eq!(error.identifier(), COMPOSE_ERROR_INVALID_DATA.identifier);
    }

    #[test]
    fn compose_char_format_returns_cellstr_while_string_format_returns_string_array() {
        let matrix = Tensor::new(vec![1., 3., 2., 4.], vec![2, 2]).unwrap();
        let Value::Cell(grid) = compose_builtin(
            Value::CharArray(CharArray::new_row("%d")),
            vec![Value::Tensor(matrix)],
        )
        .unwrap() else {
            panic!("expected cellstr")
        };
        assert_eq!(
            grid.get(0, 1).unwrap(),
            Value::CharArray(CharArray::new_row("2"))
        );
        let char_spec = Value::CharArray(CharArray::new_row("%d"));
        let Value::Cell(cell) =
            compose_builtin(char_spec, vec![Value::Int(IntValue::I32(7))]).expect("cellstr")
        else {
            panic!("expected cellstr");
        };
        assert!(
            matches!(&cell.data()[0], Value::CharArray(value) if runmat_value::decode_utf16_code_units(value.data()).expect("valid UTF-16 fixture") == "7")
        );
        assert!(matches!(
            compose_builtin(Value::from("%d"), vec![Value::Int(IntValue::I32(7))])
                .expect("strings"),
            Value::StringArray(_)
        ));
        assert!(matches!(
            compose_builtin(Value::CharArray(CharArray::new_row("plain")), Vec::new())
                .expect("zero-data cellstr"),
            Value::Cell(_)
        ));
    }

    #[test]
    fn compose_cellstr_format_spec_is_unary_only() {
        let cell = CellArray::new(vec![Value::CharArray(CharArray::new_row("plain"))], 1, 1)
            .expect("cellstr");
        assert!(matches!(
            compose_builtin(Value::Cell(cell.clone()), Vec::new()).expect("unary cellstr"),
            Value::Cell(_)
        ));
        let error = compose_builtin(Value::Cell(cell), vec![Value::Num(1.0)])
            .expect_err("cellstr formatting is not public");
        assert_eq!(
            error.identifier(),
            COMPOSE_ERROR_INVALID_FORMAT_SPEC.identifier
        );
    }

    #[test]
    fn compose_catalog_preserves_unary_string_shape() {
        let input = ValueFact::scalar(ValueKindFact::String);
        let request = CallRequest {
            arguments: vec![input.clone()],
            literals: LiteralContext::new(Vec::new()),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
        };
        let inferred = infer_catalog_call(&COMPOSE_CATALOG_ENTRY, &request);
        assert!(
            inferred.diagnostics.is_empty(),
            "{:?}",
            inferred.diagnostics
        );
        assert_eq!(inferred.outputs.len(), 1);
        assert_eq!(inferred.outputs[0].kind, ValueKindFact::String);
        assert_eq!(inferred.outputs[0].shape, input.shape);
        assert_eq!(inferred.outputs[0].storage, StorageFact::Dense);
    }
}
