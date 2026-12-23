use super::*;
use runmat_accelerate_api::HostTensorView;
use runmat_value::{CellArray, IntegerStorage};

fn network(weights: Value, output_size: Value) -> Value {
    let input = super::super::super::object(
        runmat_builtins::FEATURE_INPUT_LAYER_CLASS.display_name(),
        [
            ("InputSize", Value::Num(2.0)),
            ("Name", Value::String("input".into())),
        ],
    )
    .expect("fixture object");
    let dense = super::super::super::object(
        runmat_builtins::FULLY_CONNECTED_LAYER_CLASS.display_name(),
        [
            ("OutputSize", output_size),
            ("Weights", weights),
            (
                "Bias",
                Value::Tensor(Tensor::new(vec![0.0], vec![1, 1]).unwrap()),
            ),
            ("Name", Value::String("dense".into())),
        ],
    )
    .expect("fixture object");
    super::super::super::object(
        model::DLNETWORK_CLASS.display_name(),
        [(
            "Layers",
            Value::Cell(CellArray::new(vec![input, dense], 2, 1).unwrap()),
        )],
    )
    .expect("fixture object")
}

#[test]
fn malformed_host_layer_control_precedes_nested_learnable_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let weights = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .unwrap();
        let net = network(Value::GpuTensor(weights), Value::Num(0.0));
        provider.reset_telemetry();
        let error = futures::executor::block_on(admit_export_call(
            crate::builtins::common::test_support::builtin_arguments(vec![
                net,
                Value::String("unused.onnx".into()),
            ]),
        ))
        .unwrap_err();
        assert!(error.message.contains("OutputSize"));
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
    });
}

#[test]
fn resident_nonscalar_options_reject_before_any_export_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        for option in ["OpsetVersion", "BatchSize", "Verbose"] {
            let control = provider
                .upload(&HostTensorView {
                    data: &[1.0, 2.0],
                    shape: &[1, 2],
                })
                .unwrap();
            let weights = provider
                .upload(&HostTensorView {
                    data: &[1.0, 2.0],
                    shape: &[1, 2],
                })
                .unwrap();
            let net = network(Value::GpuTensor(weights.clone()), Value::Num(1.0));
            provider.reset_telemetry();
            let error = futures::executor::block_on(admit_export_call(
                crate::builtins::common::test_support::builtin_arguments(vec![
                    net,
                    Value::String("unused.onnx".into()),
                    Value::String(option.into()),
                    Value::GpuTensor(control.clone()),
                ]),
            ))
            .unwrap_err();
            assert!(
                error.message.contains("scalar storage"),
                "{option}: {error}"
            );
            assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
            for retained in [control, weights] {
                let actual =
                    crate::builtins::common::test_support::gather(Value::GpuTensor(retained))
                        .unwrap();
                assert_eq!(actual.materialize_f64(), vec![1.0, 2.0]);
            }
        }
    });
}

#[test]
fn resident_name_control_uses_text_admission_not_numeric_extension_policy() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let name = provider
            .upload(&HostTensorView {
                data: &[1.0],
                shape: &[1, 1],
            })
            .unwrap();
        let weights = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .unwrap();
        provider.reset_telemetry();
        let error = futures::executor::block_on(admit_export_call(
            crate::builtins::common::test_support::builtin_arguments(vec![
                network(Value::GpuTensor(weights.clone()), Value::Num(1.0)),
                Value::String("unused.onnx".into()),
                Value::String("InputNames".into()),
                Value::GpuTensor(name.clone()),
            ]),
        ))
        .unwrap_err();
        assert!(error.message.contains("InputNames"), "{error}");
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        name.allocation_lease().validate_live().unwrap();
        weights.allocation_lease().validate_live().unwrap();
    });
}

#[test]
fn unknown_and_known_invalid_options_precede_learnable_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let weights = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .unwrap();
        for (name, value) in [
            ("UnknownOption", Value::Num(1.0)),
            ("OpsetVersion", Value::Bool(true)),
            (
                "InputNames",
                Value::StringArray(
                    runmat_value::StringArray::new(vec!["a".into(), "b".into()], vec![1, 2])
                        .unwrap(),
                ),
            ),
        ] {
            provider.reset_telemetry();
            let error = futures::executor::block_on(admit_export_call(
                crate::builtins::common::test_support::builtin_arguments(vec![
                    network(Value::GpuTensor(weights.clone()), Value::Num(1.0)),
                    Value::String("unused.onnx".into()),
                    Value::String(name.into()),
                    value,
                ]),
            ))
            .unwrap_err();
            assert!(
                error.message.contains(name) || error.message.contains(&name.to_ascii_lowercase()),
                "{name}: {error}"
            );
            assert_eq!(provider.telemetry_snapshot().download_bytes, 0, "{name}");
        }
        weights.allocation_lease().validate_live().unwrap();
    });
}

#[test]
fn public_option_names_fold_case_and_duplicate_values_before_typed_admission() {
    let parsed = parse_option_inputs(crate::builtins::common::test_support::builtin_arguments(
        vec![
            Value::String("OpsetVersion".into()),
            Value::Num(13.0),
            Value::String("OPSETVERSION".into()),
            Value::Num(14.0),
            Value::String("InputNames".into()),
            Value::String("input".into()),
        ],
    ))
    .unwrap();
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].key, Some(ExportOnnxOptionKey::InputNames));
    assert_eq!(parsed[1].key, Some(ExportOnnxOptionKey::OpsetVersion));
    assert!(matches!(&parsed[1].value, Value::Num(number) if *number == 14.0));
}

#[test]
fn verbose_accepts_scalar_host_logical_storage() {
    let options = parse_export_options(std::collections::BTreeMap::from([(
        ExportOnnxOptionKey::Verbose,
        Value::LogicalArray(runmat_value::LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
    )]))
    .unwrap();
    assert_eq!(
        options.opset_version,
        ExportOptions::default().opset_version
    );
    let nonscalar =
        Value::LogicalArray(runmat_value::LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap());
    assert!(validate_option(ExportOnnxOptionKey::Verbose, &nonscalar).is_err());
}

#[test]
fn nested_learnable_is_downloaded_once_and_unrelated_metadata_is_not() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let weights = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .unwrap();
        let unrelated = provider
            .upload(&HostTensorView {
                data: &[7.0],
                shape: &[1, 1],
            })
            .unwrap();
        let mut net = network(Value::GpuTensor(weights), Value::Num(1.0));
        if let Value::Object(object) = &mut net {
            object
                .replace_dl_property("State", Value::GpuTensor(unrelated))
                .expect("fixture property");
        }
        provider.reset_telemetry();
        let admitted = futures::executor::block_on(admit_export_call(
            crate::builtins::common::test_support::builtin_arguments(vec![
                net,
                Value::String("unused.onnx".into()),
            ]),
        ))
        .unwrap();
        let graph =
            graph::build_export_graph(&admitted.network, &admitted.layers, &admitted.options)
                .unwrap();
        assert_eq!(graph.initializers.len(), 2);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 16);
    });
}

#[test]
fn typed_integer_control_obeys_runmat_extension_gate() {
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let weights = Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let opset =
        Value::Tensor(Tensor::new_integer(IntegerStorage::U16(vec![14]), vec![1, 1]).unwrap());
    let error = futures::executor::block_on(admit_export_call(
        crate::builtins::common::test_support::builtin_arguments(vec![
            network(weights, Value::Num(1.0)),
            Value::String("unused.onnx".into()),
            Value::String("OpsetVersion".into()),
            opset,
        ]),
    ))
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:ExportOnnxIntegerControlExtension")
    );
}
