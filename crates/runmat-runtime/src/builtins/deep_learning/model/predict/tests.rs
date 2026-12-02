use crate::builtins::deep_learning::arguments::DeepLearningObjectEdit as _;
use futures::executor::block_on;
use runmat_accelerate_api::{GpuHandleProvenance, HostTensorView};
use runmat_value::{CellArray, IntegerStorage, Tensor, Value};

use super::*;
use crate::builtins::deep_learning::layers::feature_input_layer_builtin;
use crate::builtins::deep_learning::layers::image_input_layer_builtin;
use crate::builtins::deep_learning::model::dlnetwork_builtin;
use crate::builtins::deep_learning::tests::fully_connected_layer_builtin;

#[path = "tests/complex.rs"]
mod complex;

fn network() -> crate::execution::RootedValue {
    let input = block_on(feature_input_layer_builtin(
        Value::Num(2.0),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap();
    let dense = block_on(fully_connected_layer_builtin(
        None,
        Value::Num(1.0),
        vec![
            Value::String("Weights".into()),
            Value::Tensor(Tensor::new(vec![2.0, -1.0], vec![1, 2]).unwrap()),
            Value::String("Bias".into()),
            Value::Tensor(Tensor::new(vec![0.5], vec![1, 1]).unwrap()),
        ],
    ))
    .unwrap();
    block_on(dlnetwork_builtin(vec![Value::Cell(
        CellArray::new(vec![input, dense], 2, 1).unwrap(),
    )]))
    .unwrap()
}

#[test]
fn image_input_prediction_preserves_single_images_and_sscb_batches() {
    use crate::builtins::common::test_support::builtin_arguments;
    for (size, shape, wrong_shape, diagnostic) in [
        (vec![2., 3.], vec![2, 3], vec![3, 2], "height and width"),
        (
            vec![2., 3., 2.],
            vec![2, 3, 2, 4],
            vec![2, 3, 4, 2],
            "channel extent",
        ),
    ] {
        let input_size = Value::Tensor(Tensor::new(size.clone(), vec![1, size.len()]).unwrap());
        let layer = block_on(image_input_layer_builtin(
            input_size.clone(),
            builtin_arguments(vec![Value::string("Normalization"), Value::string("none")]),
        ))
        .unwrap();
        let Value::Object(object) = &layer else {
            panic!("image input object")
        };
        assert_eq!(object.property("InputSize"), Some(&input_size));
        let layer_values = CellArray::new(vec![layer], 1, 1).unwrap();
        let network = block_on(dlnetwork_builtin(vec![Value::Cell(layer_values)])).unwrap();
        let Value::Object(network) = network.value() else {
            panic!("image input network")
        };
        let count = shape.iter().product::<usize>();
        let values = (0..count).map(|n| n as f32).collect::<Vec<_>>();
        let predict = |shape| {
            block_on(predict_deep_learning_object(
                network.clone(),
                Value::Tensor(Tensor::from_f32(values.clone(), shape).unwrap()),
                vec![],
            ))
        };
        let output = predict(shape.clone()).unwrap();
        let [Value::Tensor(output)] = output.as_slice() else {
            panic!("numeric image output")
        };
        assert_eq!(output.shape(), shape.as_slice());
        assert_eq!(output.as_f32_slice(), Some(values.as_slice()));
        assert!(predict(wrong_shape)
            .unwrap_err()
            .message()
            .contains(diagnostic));
    }
}

#[test]
fn image_convolution_prediction_uses_spatial_slots_and_cross_correlation() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::deep_learning::layer_object;
    use runmat_builtins::{DeepLearningLayerKind as K, DeepLearningLayerOption as O};
    use std::collections::BTreeMap;

    let row = |values: Vec<f64>| {
        let width = values.len();
        Value::Tensor(Tensor::new(values, vec![1, width]).unwrap())
    };
    let layer = block_on(image_input_layer_builtin(
        row(vec![3., 4.]),
        builtin_arguments(vec![Value::string("Normalization"), Value::string("none")]),
    ))
    .unwrap();
    let conv = layer_object(
        K::Convolution2D.class(),
        "Convolution",
        vec![
            ("FilterSize", row(vec![2., 2.])),
            ("NumFilters", Value::Num(2.)),
            ("PaddingMode", Value::string("manual")),
            ("PaddingSize", row(vec![1., 0., 0., 0.])),
        ],
        BTreeMap::from([
            (O::Name, Value::string("conv")),
            (O::NumChannels, Value::Num(1.)),
            (O::Stride, row(vec![1., 2.])),
            (O::DilationFactor, row(vec![2., 1.])),
            (O::PaddingValue, Value::Num(0.)),
            (
                O::Weights,
                Value::Tensor(
                    Tensor::from_f32(vec![1., 2., 3., 4., 1., 0., 0., 0.], vec![2, 2, 1, 2])
                        .unwrap(),
                ),
            ),
            (
                O::Bias,
                Value::Tensor(Tensor::from_f32(vec![0.5, -1.], vec![1, 1, 2]).unwrap()),
            ),
        ]),
        "predict",
    )
    .unwrap();
    let network = block_on(dlnetwork_builtin(vec![Value::Cell(
        CellArray::new(vec![layer, conv], 2, 1).unwrap(),
    )]))
    .unwrap();
    let Value::Object(network) = network.value() else {
        panic!("image convolution network")
    };
    let x = Tensor::from_f32((1..=12).map(|n| n as f32).collect(), vec![3, 4]).unwrap();
    let output = block_on(predict_deep_learning_object(
        network.clone(),
        Value::Tensor(x),
        vec![],
    ))
    .unwrap();
    let [Value::Tensor(output)] = output.as_slice() else {
        panic!("numeric convolution output")
    };
    assert_eq!(output.shape(), [2, 2, 2]);
    assert_eq!(
        output.as_f32_slice().unwrap(),
        [24.5, 43.5, 60.5, 103.5, -1., 0., -1., 6.]
    );
}

#[test]
fn grouped_image_convolution_has_distinct_compact_learnable_axes() {
    use crate::builtins::{
        common::test_support::builtin_arguments,
        deep_learning::{
            layers::spatial::convolution_2d,
            model::{
                execution::host::conv::spatial::{GroupSpec, InputChannelOrder, Spec},
                parameters::{view_layers, ParameterRole, ParameterShape},
            },
        },
    };
    use runmat_builtins::DeepLearningLayerKind as K;
    use std::num::NonZeroUsize;

    let image = |channels: f64| {
        block_on(image_input_layer_builtin(
            Value::Tensor(Tensor::new(vec![2., 3., channels], vec![1, 3]).unwrap()),
            builtin_arguments(vec![Value::string("Normalization"), Value::string("none")]),
        ))
        .unwrap()
    };
    let make_grouped = |groups: usize| {
        convolution_2d(
            Spec {
                kernel: [2, 1],
                stride: [1, 1],
                dilation: [1, 1],
                pad: [0; 4],
                same: false,
                filters: groups * 3,
                has_bias: true,
                groups: Some(GroupSpec {
                    count: NonZeroUsize::new(groups).unwrap(),
                    channels_per_group: NonZeroUsize::new(2).unwrap(),
                    input_order: InputChannelOrder::Natural,
                }),
            },
            2 * groups,
            "grouped",
            Value::Tensor(
                Tensor::from_f32(vec![1.; 12 * groups], vec![2, 1, 2, 3, groups]).unwrap(),
            ),
            Some(Value::Tensor(
                Tensor::from_f32(
                    (0..3 * groups).map(|bias| bias as f32).collect(),
                    vec![1, 1, 3, groups],
                )
                .unwrap(),
            )),
            "predict",
        )
        .unwrap()
    };
    for groups in [1, 2] {
        let grouped = make_grouped(groups);
        let Value::Object(layer) = &grouped else {
            panic!("typed grouped layer")
        };
        assert!(layer.class_name().is(K::GroupedConvolution2D.class()));
        assert_eq!(
            layer.property("NumGroups"),
            Some(&Value::Num(groups as f64))
        );
        assert_eq!(layer.property("NumFiltersPerGroup"), Some(&Value::Num(3.)));
        assert_eq!(layer.property("NumChannelsPerGroup"), Some(&Value::Num(2.)));
        assert!(layer.property("NumFilters").is_none());
        let valid = [image((2 * groups) as f64), grouped.clone()];
        let rows = view_layers(&valid, "predict").unwrap();
        assert_eq!(rows.len(), 2);
        for (row, role, dimensions) in [
            (&rows[0], ParameterRole::Weights, vec![2, 1, 2, 3, groups]),
            (&rows[1], ParameterRole::Bias, vec![1, 1, 3, groups]),
        ] {
            assert_eq!(row.key.role, role);
            assert_eq!(
                row.expected_shape,
                ParameterShape::Dimensions(dimensions.into_iter().map(Some).collect())
            );
        }
        let error = view_layers(
            &[image((2 * groups + 1) as f64), grouped.clone()],
            "predict",
        )
        .err()
        .expect("groups cannot be inferred from mismatched input channels");
        assert!(error.message().contains("must match its group geometry"));

        let network = block_on(dlnetwork_builtin(vec![Value::Cell(
            CellArray::new(vec![image((2 * groups) as f64), grouped], 2, 1).unwrap(),
        )]))
        .unwrap();
        let Value::Object(network) = network.value() else {
            panic!("typed grouped convolution network")
        };
        let mut data = Vec::new();
        let mut expected = Vec::new();
        for batch in [1., 0.5] {
            for channel in [1., 2., 4., 8.].into_iter().take(2 * groups) {
                data.extend([batch * channel; 6]);
            }
            for (group, sum) in [6., 24.].into_iter().take(groups).enumerate() {
                for local_filter in 0..3 {
                    expected.extend([batch * sum + (3 * group + local_filter) as f32; 3]);
                }
            }
        }
        let input = Tensor::from_f32(data, vec![2, 3, 2 * groups, 2]).unwrap();
        let result = block_on(predict_deep_learning_object(
            network.clone(),
            Value::Tensor(input),
            vec![],
        ))
        .unwrap();
        let [Value::Tensor(result)] = result.as_slice() else {
            panic!("numeric grouped convolution output")
        };
        assert_eq!(result.shape(), [1, 3, 3 * groups, 2]);
        assert_eq!(result.as_f32_slice().unwrap(), expected);
    }
}

fn split_image_layer(size: Vec<f64>) -> Value {
    let rank = size.len();
    block_on(image_input_layer_builtin(
        Value::Tensor(Tensor::new(size, vec![1, rank]).unwrap()),
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::string("Normalization"),
            Value::string("none"),
            Value::string("SplitComplexInputs"),
            Value::Bool(true),
        ]),
    ))
    .unwrap()
}

#[test]
fn image_input_split_feeds_real_layers_and_packs_complex_gradients() {
    use crate::builtins::deep_learning::{
        layers::relu_layer_builtin,
        model::{
            execution::host::network::HostValue,
            plan::host::{reverse, HostNetworkPlan},
        },
    };
    use runmat_value::{ComplexElement, ComplexTensor};
    let input_layer = split_image_layer(vec![2., 1., 2.]);
    let relu = block_on(relu_layer_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap();
    let network = block_on(dlnetwork_builtin(vec![Value::Cell(
        CellArray::new(vec![input_layer, relu], 2, 1).unwrap(),
    )]))
    .unwrap();
    let Value::Object(network) = network.value() else {
        panic!("split image network")
    };
    let expected_shape = vec![2, 1, 4, 2];
    let source_shape = vec![2, 1, 2, 2];
    let input = Value::ComplexTensor(
        ComplexTensor::from_f32(
            vec![
                (-1., 2.),
                (3., -4.),
                (-5., 6.),
                (7., -8.),
                (9., -10.),
                (-11., 12.),
                (13., -14.),
                (-15., 16.),
            ],
            source_shape.clone(),
        )
        .unwrap(),
    );
    let expected = [
        0., 3., 0., 7., 2., 0., 6., 0., 9., 0., 13., 0., 0., 12., 0., 16.,
    ];
    let prediction = block_on(predict_deep_learning_object(
        network.clone(),
        input.clone(),
        vec![],
    ))
    .unwrap();
    let [Value::Tensor(prediction)] = prediction.as_slice() else {
        panic!("real image result")
    };
    assert_eq!(prediction.shape(), expected_shape);
    assert_eq!(prediction.as_f32_slice().unwrap(), &expected);
    let plan = HostNetworkPlan::admit(network, &input, "forward").unwrap();
    let prepared = block_on(plan.prepare()).unwrap();
    let x = block_on(prepared.prepare_input(&input)).unwrap();
    let executed = block_on(prepared.execute(x, true, None)).unwrap();
    assert_eq!(executed.axes.layout().labels(), "SSCB");
    let seed = HostValue::Real(Tensor::from_f32(vec![1.; 16], expected_shape).unwrap());
    let gradient = reverse(executed.trace.as_ref().unwrap(), seed, &[]).unwrap();
    let HostValue::Complex(gradient) = gradient.input_gradient else {
        panic!("complex input adjoint")
    };
    assert_eq!(gradient.shape(), source_shape);
    assert_eq!(
        gradient.as_f32_slice().unwrap(),
        &[
            ComplexElement(0., 1.),
            ComplexElement(1., 0.),
            ComplexElement(0., 1.),
            ComplexElement(1., 0.),
            ComplexElement(1., 0.),
            ComplexElement(0., 1.),
            ComplexElement(1., 0.),
            ComplexElement(0., 1.),
        ]
    );
}

#[test]
fn image_input_split_adds_implicit_grayscale_channel_and_exact_zeroes() {
    use crate::builtins::deep_learning::model::{
        execution::host::network::HostValue,
        plan::host::{reverse, HostNetworkPlan},
    };
    let layer = split_image_layer(vec![1., 3.]);
    let network = block_on(dlnetwork_builtin(vec![Value::Cell(
        CellArray::new(vec![layer], 1, 1).unwrap(),
    )]))
    .unwrap();
    let Value::Object(network) = network.value() else {
        panic!("image network")
    };
    let nan = f64::from_bits(0x7ff8_0000_0000_0003);
    let input = Value::Tensor(Tensor::new(vec![-0.0, f64::INFINITY, nan], vec![1, 3]).unwrap());
    let plan = HostNetworkPlan::admit(network, &input, "forward").unwrap();
    let prepared = block_on(plan.prepare()).unwrap();
    let x = block_on(prepared.prepare_input(&input)).unwrap();
    let executed = block_on(prepared.execute(x, true, None)).unwrap();
    assert_eq!(executed.axes.layout().labels(), "SSC");
    let HostValue::Real(output) = executed.value else {
        panic!("real split result")
    };
    assert_eq!(output.shape(), &[1, 3, 2]);
    let got = output
        .as_f64_slice()
        .unwrap()
        .iter()
        .map(|x| x.to_bits())
        .collect::<Vec<_>>();
    assert_eq!(
        got,
        [-0.0, f64::INFINITY, nan, 0., 0., 0.].map(f64::to_bits)
    );
    let seed = HostValue::Real(Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![1, 3, 2]).unwrap());
    let gradient = reverse(executed.trace.as_ref().unwrap(), seed, &[]).unwrap();
    let HostValue::Real(gradient) = gradient.input_gradient else {
        panic!("real input adjoint")
    };
    assert_eq!(gradient.shape(), &[1, 3]);
    assert_eq!(gradient.as_f64_slice().unwrap(), &[1., 2., 3.]);

    crate::builtins::common::test_support::with_test_provider(|provider| {
        let handle = provider
            .upload(&HostTensorView {
                data: &[0.0, 1.0, 2.0],
                shape: &[1, 3],
            })
            .unwrap()
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap();
        provider.reset_telemetry();
        let error = block_on(predict_deep_learning_object(
            network.clone(),
            Value::GpuTensor(handle),
            vec![],
        ))
        .unwrap_err();
        assert!(error
            .message()
            .contains("SplitComplexInputs requires host predictors"));
        let telemetry = provider.telemetry_snapshot();
        assert_eq!(telemetry.download_bytes, 0);
        assert!(telemetry.kernel_launches.is_empty());
    });
}

#[test]
fn image_input_split_selects_complex_training_minibatches() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::deep_learning::{
        supervised::trainnet_builtin,
        training::{dlarray_builtin, training_options_builtin},
    };
    let layer = split_image_layer(vec![2., 1., 1.]);
    let input = Value::ComplexTensor(
        runmat_value::ComplexTensor::from_f32(
            vec![(1., 10.), (2., 20.), (3., 30.), (4., 40.)],
            vec![2, 1, 1, 2],
        )
        .unwrap(),
    );
    let target = block_on(dlarray_builtin(
        Value::Tensor(
            Tensor::from_f32(vec![1., 2., 10., 20., 3., 4., 30., 40.], vec![2, 1, 2, 2]).unwrap(),
        ),
        builtin_arguments(vec![Value::string("SSCB")]),
    ))
    .unwrap();
    let options = block_on(training_options_builtin(
        Value::string("sgdm"),
        builtin_arguments(vec![
            Value::string("MaxEpochs"),
            Value::Num(1.0),
            Value::string("MiniBatchSize"),
            Value::Num(1.0),
        ]),
    ))
    .unwrap();
    let trained = block_on(trainnet_builtin(vec![
        input,
        target,
        Value::Cell(CellArray::new(vec![layer], 1, 1).unwrap()),
        Value::string("mse"),
        options,
    ]))
    .unwrap();
    let Value::Object(trained) = trained.value() else {
        panic!("trained split network")
    };
    let Some(Value::Struct(info)) = trained.property("TrainingInfo") else {
        panic!("training info")
    };
    assert_eq!(info.fields.get("Iteration"), Some(&Value::Num(2.0)));
    let Some(Value::Tensor(loss)) = info.fields.get("TrainingLoss") else {
        panic!("loss history")
    };
    // One training loss per iteration.
    assert_eq!(loss.materialize_f64(), vec![0.0, 0.0]);
}

#[test]
fn image_input_default_mean_is_initialized_without_mutating_the_layer() {
    use crate::builtins::common::test_support::builtin_arguments;
    let layer = block_on(image_input_layer_builtin(
        Value::Tensor(Tensor::new(vec![2., 3.], vec![1, 2]).unwrap()),
        builtin_arguments(vec![]),
    ))
    .unwrap();
    let Value::Object(object) = &layer else {
        panic!("image input object")
    };
    assert_eq!(
        object.property("Normalization"),
        Some(&crate::builtins::deep_learning::layer_helpers::character_row("zerocenter"))
    );
    let Some(Value::Tensor(mean)) = object.property("Mean") else {
        panic!("empty mean")
    };
    assert_eq!(mean.shape(), &[0, 0]);
    let layers = Value::Cell(CellArray::new(vec![layer.clone()], 1, 1).unwrap());
    let deferred = block_on(dlnetwork_builtin(vec![
        layers.clone(),
        Value::string("Initialize"),
        Value::Bool(false),
    ]))
    .unwrap();
    let Value::Object(deferred) = deferred.value() else {
        panic!("deferred network")
    };
    let layers_of = |network: &ObjectInstance| {
        let [Value::Object(layer)] =
            super::super::layer_collection::stored_layers(network, "test").unwrap()
        else {
            panic!("single image input")
        };
        layer.property("Mean").cloned().unwrap()
    };
    assert_eq!(layers_of(deferred), Value::Tensor(mean.clone()));
    let network = block_on(dlnetwork_builtin(vec![layers])).unwrap();
    let Value::Object(network) = network.value() else {
        panic!("image input network")
    };
    let Value::Tensor(initialized_mean) = layers_of(network) else {
        panic!("initialized mean")
    };
    assert_eq!(initialized_mean.as_f32_slice(), Some([0.0].as_slice()));
    assert_eq!(object.property("Mean"), Some(&Value::Tensor(mean.clone())));
    let values = vec![-0.0, 2., 4., -5., 7., 3.];
    let output = block_on(predict_deep_learning_object(
        network.clone(),
        Value::Tensor(Tensor::new(values.clone(), vec![2, 3]).unwrap()),
        vec![],
    ))
    .unwrap();
    let [Value::Tensor(output)] = output.as_slice() else {
        panic!("centered images")
    };
    assert_eq!(output.shape(), &[2, 3]);
    assert_eq!(output.as_f64_slice(), Some(values.as_slice()));
    assert_eq!(
        output.as_f64_slice().unwrap()[0].to_bits(),
        (-0.0f64).to_bits()
    );
}

#[test]
fn image_input_uses_fixed_channel_and_full_image_means_per_batch() {
    use crate::builtins::common::test_support::builtin_arguments;
    let size = Value::Tensor(Tensor::new(vec![2., 1., 2.], vec![1, 3]).unwrap());
    for (mean, dimension, expected) in [
        (
            Value::Tensor(Tensor::new(vec![10., 20.], vec![1, 1, 2]).unwrap()),
            "channel",
            vec![1., 2., 3., 4., 5., 6., 7., 8.],
        ),
        (
            Value::Tensor(Tensor::new(vec![1., 2., 10., 20.], vec![2, 1, 2]).unwrap()),
            "element",
            vec![10., 10., 13., 4., 14., 14., 17., 8.],
        ),
    ] {
        let layer = block_on(image_input_layer_builtin(
            size.clone(),
            builtin_arguments(vec![
                Value::string("Mean"),
                mean.clone(),
                Value::string("NormalizationDimension"),
                Value::string(dimension),
            ]),
        ))
        .unwrap();
        let network = block_on(dlnetwork_builtin(vec![Value::Cell(
            CellArray::new(vec![layer], 1, 1).unwrap(),
        )]))
        .unwrap();
        let Value::Object(network) = network.value() else {
            panic!("image network")
        };
        let [Value::Object(layer)] =
            super::super::layer_collection::stored_layers(network, "test").unwrap()
        else {
            panic!("single image input")
        };
        let Some(Value::Tensor(stored_mean)) = layer.property("Mean") else {
            panic!("initialized mean")
        };
        let Value::Tensor(mean) = mean else {
            panic!("supplied mean")
        };
        assert_eq!(stored_mean.shape(), mean.shape());
        assert_eq!(
            stored_mean
                .as_f32_slice()
                .unwrap()
                .iter()
                .map(|&v| f64::from(v))
                .collect::<Vec<_>>(),
            mean.materialize_f64()
        );
        let shape = vec![2, 1, 2, 2];
        let input = Value::Tensor(
            Tensor::from_f32(vec![11., 12., 23., 24., 15., 16., 27., 28.], shape.clone()).unwrap(),
        );
        let output =
            block_on(predict_deep_learning_object(network.clone(), input, vec![])).unwrap();
        let [Value::Tensor(output)] = output.as_slice() else {
            panic!("centered images")
        };
        assert_eq!(output.shape(), shape.as_slice());
        assert_eq!(output.as_f32_slice(), Some(expected.as_slice()));
    }
}

#[test]
fn image_input_rounds_statistics_once_at_network_initialization() {
    use crate::builtins::common::test_support::builtin_arguments;
    let supplied = 1.0 + f64::from(f32::EPSILON) * 0.25;
    let layer = block_on(image_input_layer_builtin(
        Value::Tensor(Tensor::new(vec![1., 2.], vec![1, 2]).unwrap()),
        builtin_arguments(vec![Value::string("Mean"), Value::Num(supplied)]),
    ))
    .unwrap();
    let Value::Object(raw_layer) = &layer else {
        panic!("uninitialized image layer")
    };
    assert_eq!(raw_layer.property("Mean"), Some(&Value::Num(supplied)));
    let network = block_on(dlnetwork_builtin(vec![Value::Cell(
        CellArray::new(vec![layer.clone()], 1, 1).unwrap(),
    )]))
    .unwrap();
    let Value::Object(network) = network.value() else {
        panic!("image network")
    };
    let [Value::Object(layer)] =
        super::super::layer_collection::stored_layers(network, "test").unwrap()
    else {
        panic!("single image input")
    };
    let Some(Value::Tensor(mean)) = layer.property("Mean") else {
        panic!("initialized image Mean")
    };
    assert_eq!(mean.as_f32_slice(), Some([1.0].as_slice()));
    let output = block_on(predict_deep_learning_object(
        network.clone(),
        Value::Tensor(Tensor::new(vec![supplied, 2.0], vec![1, 2]).unwrap()),
        vec![],
    ))
    .unwrap();
    let [Value::Tensor(output)] = output.as_slice() else {
        panic!("double prediction")
    };
    assert_eq!(
        output.as_f64_slice(),
        Some([supplied - 1.0, 1.0].as_slice())
    );
    assert_eq!(raw_layer.property("Mean"), Some(&Value::Num(supplied)));
}

#[test]
fn image_input_zscore_uses_fixed_broadcast_statistics_and_saved_adjoint() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::deep_learning::model::{
        execution::host::network::HostValue,
        plan::host::{reverse, HostNetworkPlan},
    };
    let size = Value::Tensor(Tensor::new(vec![2., 1., 2.], vec![1, 3]).unwrap());
    let make = |mut options: Vec<Value>| {
        options.extend([Value::string("Normalization"), Value::string("zscore")]);
        let layer = block_on(image_input_layer_builtin(
            size.clone(),
            builtin_arguments(options),
        ))
        .unwrap();
        block_on(dlnetwork_builtin(vec![Value::Cell(
            CellArray::new(vec![layer], 1, 1).unwrap(),
        )]))
        .unwrap()
    };
    let default = make(vec![]);
    let Value::Object(default) = default.value() else {
        panic!("default network")
    };
    let [Value::Object(layer)] =
        super::super::layer_collection::stored_layers(default, "test").unwrap()
    else {
        panic!("single image layer")
    };
    for (property, expected) in [("Mean", 0.0), ("StandardDeviation", 1.0)] {
        let Some(Value::Tensor(value)) = layer.property(property) else {
            panic!("initialized {property}")
        };
        assert_eq!(value.as_f32_slice(), Some([expected].as_slice()));
    }
    let deviation = Value::Tensor(Tensor::new(vec![2., 4.], vec![1, 1, 2]).unwrap());
    let shape = vec![2, 1, 2, 2];
    let input = Value::Tensor(
        Tensor::from_f32(vec![3., 5., 5., 9., 7., 9., 13., 17.], shape.clone()).unwrap(),
    );
    let result = {
        let network = make(vec![
            Value::string("Mean"),
            Value::Num(1.0),
            Value::string("StandardDeviation"),
            deviation,
        ]);
        let Value::Object(network) = network.value() else {
            panic!("image network")
        };
        let plan = HostNetworkPlan::admit(network, &input, "forward").unwrap();
        let prepared = block_on(plan.prepare()).unwrap();
        let x = block_on(prepared.prepare_input(&input)).unwrap();
        block_on(prepared.execute(x, true, None)).unwrap()
    };
    let HostValue::Real(output) = result.value else {
        panic!("single prediction")
    };
    assert_eq!(
        output.as_f32_slice().unwrap(),
        &[1., 2., 1., 2., 3., 4., 3., 4.]
    );
    let seed = HostValue::Real(Tensor::from_f32(vec![8.; 8], shape.clone()).unwrap());
    let backward = reverse(result.trace.as_ref().unwrap(), seed, &[]).unwrap();
    let HostValue::Real(dx) = backward.input_gradient else {
        panic!("single gradient")
    };
    assert_eq!(dx.shape(), shape);
    assert_eq!(
        dx.as_f32_slice().unwrap(),
        &[4., 4., 2., 2., 4., 4., 2., 2.]
    );
    assert!(backward.parameter_gradients.is_empty());
    let invalid = make(vec![
        Value::string("Mean"),
        Value::Num(0.0),
        Value::string("StandardDeviation"),
        Value::Num(0.0),
    ]);
    let Value::Object(invalid) = invalid.value() else {
        panic!("invalid fixed configuration")
    };
    let error = HostNetworkPlan::admit(invalid, &input, "forward")
        .err()
        .expect("zero divisor is unsupported");
    assert!(error
        .message()
        .contains("finite positive StandardDeviation"));
}

#[test]
fn image_input_rescaling_uses_affine_ranges_and_their_saved_adjoint() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::deep_learning::model::{
        execution::host::network::HostValue,
        plan::host::{reverse, HostNetworkPlan},
    };
    let size = Value::Tensor(Tensor::new(vec![2., 1., 2.], vec![1, 3]).unwrap());
    let shape = vec![2, 1, 2, 2];
    let input = Value::Tensor(
        Tensor::from_f32(vec![0., 2., 2., 6., 4., 6., 10., 14.], shape.clone()).unwrap(),
    );
    for (mode, default_min, values, gradient) in [
        (
            "rescale-zero-one",
            0.,
            [-0.5, 0., 0., 0.5, 0.5, 1., 1., 1.5],
            [1., 1., 0.5, 0.5, 1., 1., 0.5, 0.5],
        ),
        (
            "rescale-symmetric",
            -1.,
            [-2., -1., -1., 0., 0., 1., 1., 2.],
            [2., 2., 1., 1., 2., 2., 1., 1.],
        ),
    ] {
        let make = |mut options: Vec<Value>| {
            options.extend([Value::string("Normalization"), Value::string(mode)]);
            let layer = block_on(image_input_layer_builtin(
                size.clone(),
                builtin_arguments(options),
            ))
            .unwrap();
            block_on(dlnetwork_builtin(vec![Value::Cell(
                CellArray::new(vec![layer], 1, 1).unwrap(),
            )]))
        };
        let default = make(vec![]).unwrap();
        let Value::Object(default) = default.value() else {
            panic!("default image network")
        };
        let [Value::Object(layer)] =
            super::super::layer_collection::stored_layers(default, "test").unwrap()
        else {
            panic!("single image input")
        };
        for (field, expected) in [("Min", default_min), ("Max", 1.0)] {
            let Some(Value::Tensor(statistic)) = layer.property(field) else {
                panic!("initialized {field}")
            };
            assert_eq!(statistic.as_f32_slice(), Some([expected].as_slice()));
        }
        assert!(make(vec![Value::string("Min"), Value::Num(0.0)])
            .expect_err("one missing statistic is not an initialized pair")
            .message()
            .contains("supply both Min and Max"));
        let result = {
            let network = make(vec![
                Value::string("Min"),
                Value::Num(2.0),
                Value::string("Max"),
                Value::Tensor(Tensor::new(vec![6., 10.], vec![1, 1, 2]).unwrap()),
            ])
            .unwrap();
            let Value::Object(network) = network.value() else {
                panic!("image network")
            };
            let plan = HostNetworkPlan::admit(network, &input, "forward").unwrap();
            let prepared = block_on(plan.prepare()).unwrap();
            let x = block_on(prepared.prepare_input(&input)).unwrap();
            block_on(prepared.execute(x, true, None)).unwrap()
        };
        let HostValue::Real(y) = result.value else {
            panic!("single image result")
        };
        assert_eq!(y.shape(), shape);
        assert_eq!(y.as_f32_slice().unwrap(), &values);
        let seed = HostValue::Real(Tensor::from_f32(vec![4.; 8], shape.clone()).unwrap());
        let dx = reverse(result.trace.as_ref().unwrap(), seed, &[]).unwrap();
        let HostValue::Real(dx) = dx.input_gradient else {
            panic!("single image gradient")
        };
        assert_eq!(dx.as_f32_slice().unwrap(), &gradient);
    }
}

#[test]
fn image_input_training_fits_on_all_observations_or_keeps_fixed_statistics() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::deep_learning::{
        supervised::trainnet_builtin,
        training::{dlarray_builtin, training_options_builtin},
    };
    let layer = block_on(image_input_layer_builtin(
        Value::Tensor(Tensor::new(vec![2., 1., 1.], vec![1, 3]).unwrap()),
        builtin_arguments(vec![Value::string("Mean"), Value::Num(2.0)]),
    ))
    .unwrap();
    let shape = vec![2, 1, 1, 2];
    let input = Value::Tensor(Tensor::from_f32(vec![2., 3., 4., 5.], shape.clone()).unwrap());
    let target = block_on(dlarray_builtin(
        Value::Tensor(Tensor::from_f32(vec![0., 1., 2., 3.], shape).unwrap()),
        builtin_arguments(vec![Value::string("SSCB")]),
    ))
    .unwrap();
    let layers = Value::Cell(CellArray::new(vec![layer], 1, 1).unwrap());
    let original = block_on(dlnetwork_builtin(vec![layers.clone()])).unwrap();
    let Value::Object(original_network) = original.value() else {
        panic!("initial image network")
    };
    let mean_of = |network: &ObjectInstance| {
        let [Value::Object(layer)] =
            super::super::layer_collection::stored_layers(network, "test").unwrap()
        else {
            panic!("image input layer")
        };
        layer.property("Mean").cloned().unwrap()
    };
    let initial_mean = mean_of(original_network);
    let Value::Tensor(original_mean) = &initial_mean else {
        panic!("initialized mean")
    };
    assert_eq!(original_mean.as_f32_slice(), Some([2.0].as_slice()));
    let train = |reset: Option<bool>, source| {
        let mut args = vec![
            Value::string("MaxEpochs"),
            Value::Num(1.0),
            Value::string("MiniBatchSize"),
            Value::Num(1.0),
        ];
        if let Some(reset) = reset {
            args.extend([Value::string("ResetInputNormalization"), Value::Bool(reset)]);
        }
        let options = block_on(training_options_builtin(
            Value::string("sgdm"),
            builtin_arguments(args),
        ))
        .unwrap();
        block_on(trainnet_builtin(vec![
            input.clone(),
            target.clone(),
            source,
            Value::string("mse"),
            options,
        ]))
    };
    for (reset, source, expected_loss) in [
        (None, original.value().clone(), 2.25),
        (Some(true), layers, 2.25),
        (Some(false), original.value().clone(), 0.0),
    ] {
        let trained = train(reset, source).unwrap();
        let Value::Object(trained) = trained.value() else {
            panic!("trained image network")
        };
        let Some(Value::Struct(info)) = trained.property("TrainingInfo") else {
            panic!("training info")
        };
        assert_eq!(info.fields.get("Iteration"), Some(&Value::Num(2.0)));
        let Some(Value::Tensor(loss)) = info.fields.get("TrainingLoss") else {
            panic!("loss history")
        };
        // One training loss per iteration; the two equal mini-batches
        // average to the epoch loss.
        let per_iteration = loss.materialize_f64();
        assert_eq!(per_iteration.len(), 2);
        assert!(((per_iteration[0] + per_iteration[1]) / 2.0 - expected_loss).abs() < 1e-12);
        if reset == Some(false) {
            assert_eq!(mean_of(trained), initial_mean);
        } else {
            let Value::Tensor(mean) = mean_of(trained) else {
                panic!("fitted image Mean")
            };
            assert_eq!(mean.shape(), &[1, 1, 1]);
            assert_eq!(mean.as_f32_slice(), Some([3.5].as_slice()));
        }
        assert_eq!(mean_of(original_network), initial_mean);
    }
    let zscore = block_on(image_input_layer_builtin(
        Value::Tensor(Tensor::new(vec![2., 1., 1.], vec![1, 3]).unwrap()),
        builtin_arguments(vec![
            Value::string("Normalization"),
            Value::string("zscore"),
            Value::string("Mean"),
            Value::Num(2.0),
            Value::string("StandardDeviation"),
            Value::Num(2.0),
        ]),
    ))
    .unwrap();
    let zscore = Value::Cell(CellArray::new(vec![zscore], 1, 1).unwrap());
    let error = train(None, zscore.clone()).expect_err("zscore fitting remains unsupported");
    assert!(error
        .message()
        .contains("fitting image zscore statistics is not supported"));
    let trained = train(Some(false), zscore).unwrap();
    let Value::Object(trained) = trained.value() else {
        panic!("trained zscore network")
    };
    let Some(Value::Struct(info)) = trained.property("TrainingInfo") else {
        panic!("training info")
    };
    let Some(Value::Tensor(loss)) = info.fields.get("TrainingLoss") else {
        panic!("loss history")
    };
    // One loss per iteration; the two mini-batches average to 0.875.
    assert_eq!(loss.materialize_f64(), vec![1.625, 0.125]);
    for mode in ["rescale-zero-one", "rescale-symmetric"] {
        let layer = block_on(image_input_layer_builtin(
            Value::Tensor(Tensor::new(vec![2., 1., 1.], vec![1, 3]).unwrap()),
            builtin_arguments(vec![
                Value::string("Normalization"),
                Value::string(mode),
                Value::string("Min"),
                Value::Num(-50.0),
                Value::string("Max"),
                Value::Num(50.0),
            ]),
        ))
        .unwrap();
        let trained = train(
            None,
            Value::Cell(CellArray::new(vec![layer], 1, 1).unwrap()),
        )
        .unwrap();
        let Value::Object(trained) = trained.value() else {
            panic!("trained rescaling network")
        };
        let [Value::Object(layer)] =
            super::super::layer_collection::stored_layers(trained, "test").unwrap()
        else {
            panic!("trained image input")
        };
        for (field, expected) in [("Min", 2.0), ("Max", 5.0)] {
            let Some(Value::Tensor(value)) = layer.property(field) else {
                panic!("fitted {field}")
            };
            assert_eq!(value.as_f32_slice(), Some([expected].as_slice()));
        }
    }
}

#[test]
fn invalid_observations_option_is_rejected_before_resident_access() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let network = network();
        let handle = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .unwrap()
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap();
        provider.reset_telemetry();
        let error = block_on(crate::builtins::stats::ml::linear_model::predict_builtin(
            network.value().clone(),
            Value::GpuTensor(handle),
            vec![
                Value::String("ObservationsIn".into()),
                Value::String("pages".into()),
            ],
        ))
        .unwrap_err();
        assert!(error.message().contains("unsupported ObservationsIn"));
        let telemetry = provider.telemetry_snapshot();
        assert_eq!(telemetry.upload_bytes, 0);
        assert_eq!(telemetry.download_bytes, 0);
    });
}

#[test]
fn excess_predict_outputs_fail_before_resident_access() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let network = network();
        let handle = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .unwrap()
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap();
        provider.reset_telemetry();
        let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
        let error = block_on(crate::builtins::stats::ml::linear_model::predict_builtin(
            network.value().clone(),
            Value::GpuTensor(handle),
            vec![],
        ))
        .unwrap_err();
        assert!(error.message().contains("too many output arguments"));
        let telemetry = provider.telemetry_snapshot();
        assert_eq!(telemetry.upload_bytes, 0);
        assert_eq!(telemetry.download_bytes, 0);
    });
}

#[test]
fn direct_network_predict_rejects_excess_outputs_before_provider_access() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let network_owner = network();
        let Value::Object(network) = network_owner.value() else {
            panic!("network object expected")
        };
        let handle = provider
            .upload(&HostTensorView {
                data: &[1.0, 2.0],
                shape: &[1, 2],
            })
            .unwrap()
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap();
        provider.reset_telemetry();
        let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
        let error = block_on(predict_deep_learning_object(
            network.clone(),
            Value::GpuTensor(handle),
            vec![],
        ))
        .unwrap_err();
        assert!(error.message().contains("too many output arguments"));
        let telemetry = provider.telemetry_snapshot();
        assert_eq!(telemetry.upload_bytes, 0);
        assert_eq!(telemetry.download_bytes, 0);
    });
}

#[test]
fn two_output_network_predict_returns_state() {
    let network = network();
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let value = block_on(crate::builtins::stats::ml::linear_model::predict_builtin(
        network.value().clone(),
        Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()),
        vec![],
    ))
    .unwrap();
    let Value::OutputList(outputs) = value else {
        panic!("prediction and State outputs expected")
    };
    assert_eq!(outputs.len(), 2);
    assert!(matches!(&outputs[0], Value::Tensor(_)));
    assert!(
        matches!(&outputs[1], Value::Object(object) if crate::builtins::table::is_tabular_object(object))
    );
}

#[test]
fn explicit_resident_prediction_keeps_rows_and_never_downloads() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let network = network();
        let source = [1.0, 3.0, 5.0, 2.0, 4.0, 6.0];
        let handle = provider
            .upload(&HostTensorView {
                data: &source,
                shape: &[3, 2],
            })
            .unwrap()
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap();
        provider.reset_telemetry();
        let output = block_on(crate::builtins::stats::ml::linear_model::predict_builtin(
            network.value().clone(),
            Value::GpuTensor(handle),
            vec![],
        ))
        .unwrap();
        let Value::GpuTensor(output) = output else {
            panic!("resident score tensor expected")
        };
        assert_eq!(output.shape(), &[3, 1]);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        let gathered =
            crate::builtins::common::test_support::gather(Value::GpuTensor(output)).unwrap();
        assert_eq!(gathered.materialize_f64(), vec![0.5, 2.5, 4.5]);
    });
}

#[test]
fn explicit_column_observations_return_batch_major_scores_without_download() {
    crate::builtins::common::test_support::with_test_provider(|provider| {
        let network = network();
        let source = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let handle = provider
            .upload(&HostTensorView {
                data: &source,
                shape: &[2, 3],
            })
            .unwrap()
            .with_provenance(GpuHandleProvenance::Explicit)
            .unwrap();
        provider.reset_telemetry();
        let output = block_on(crate::builtins::stats::ml::linear_model::predict_builtin(
            network.value().clone(),
            Value::GpuTensor(handle),
            vec![
                Value::String("ObservationsIn".into()),
                Value::String("columns".into()),
            ],
        ))
        .unwrap();
        let Value::GpuTensor(output) = output else {
            panic!("resident score tensor expected")
        };
        assert_eq!(output.shape(), &[3, 1]);
        assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
        let gathered =
            crate::builtins::common::test_support::gather(Value::GpuTensor(output)).unwrap();
        assert_eq!(gathered.materialize_f64(), vec![0.5, 2.5, 4.5]);
    });
}

#[test]
fn documented_integer_predictors_do_not_inherit_forward_extension_gate() {
    let network = network();
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let input = Value::Tensor(
        Tensor::new_integer(IntegerStorage::I32(vec![1, 3, 2, 4]), vec![2, 2]).unwrap(),
    );
    let output = block_on(crate::builtins::stats::ml::linear_model::predict_builtin(
        network.value().clone(),
        input,
        vec![],
    ))
    .unwrap();
    let Value::Tensor(output) = output else {
        panic!("host score tensor expected")
    };
    assert_eq!(output.shape(), &[2, 1]);
    assert_eq!(output.materialize_f64(), vec![0.5, 2.5]);
}

#[test]
fn formatted_predictor_keeps_its_typed_axis_order() {
    let network = network();
    let input = object(
        "dlarray",
        vec![
            (
                "Data",
                Value::Tensor(Tensor::new(vec![1., 2., 3., 4., 5., 6.], vec![2, 3]).unwrap()),
            ),
            ("Format", Value::String("CB".into())),
            ("Labels", Value::String("CB".into())),
        ],
    )
    .expect("fixture object");
    let output = block_on(crate::builtins::stats::ml::linear_model::predict_builtin(
        network.value().clone(),
        input,
        vec![],
    ))
    .unwrap();
    let Value::Object(output) = output else {
        panic!("formatted dlarray score expected")
    };
    assert!(output.class_name().is(DLARRAY_CLASS));
    assert_eq!(
        output.properties().get("Format"),
        Some(&Value::String("CB".into()))
    );
    assert_eq!(
        output.properties().get("Labels"),
        Some(&Value::String("CB".into()))
    );
    let Some(Value::Tensor(data)) = output.properties().get("Data") else {
        panic!("host score data expected")
    };
    assert_eq!(data.shape(), &[1, 3]);
    assert_eq!(data.materialize_f64(), vec![0.5, 2.5, 4.5]);
}

#[test]
fn unformatted_dlarray_keeps_wrapper_and_same_rank_input_order() {
    let network = network();
    let input = object(
        "dlarray",
        vec![
            (
                "Data",
                Value::Tensor(Tensor::new(vec![1., 3., 5., 2., 4., 6.], vec![3, 2]).unwrap()),
            ),
            ("Format", Value::String(String::new().into())),
            ("Labels", Value::String(String::new().into())),
        ],
    )
    .expect("fixture object");
    let output = block_on(crate::builtins::stats::ml::linear_model::predict_builtin(
        network.value().clone(),
        input,
        vec![],
    ))
    .unwrap();
    let Value::Object(output) = output else {
        panic!("unformatted dlarray score expected")
    };
    assert!(output.class_name().is(DLARRAY_CLASS));
    assert_eq!(
        output.properties().get("Format"),
        Some(&Value::String(String::new().into()))
    );
    let Some(Value::Tensor(data)) = output.properties().get("Data") else {
        panic!("unformatted host score expected")
    };
    assert_eq!(data.shape(), &[3, 1]);
    assert_eq!(data.materialize_f64(), vec![0.5, 2.5, 4.5]);
}

#[test]
fn source_dlarray_metadata_is_preserved_and_disagreement_is_rejected() {
    let input = object(
        "dlarray",
        vec![
            (
                "Data",
                Value::Tensor(Tensor::new(vec![1., 2.], vec![2, 1]).unwrap()),
            ),
            ("Format", Value::String("CB".into())),
            ("Labels", Value::String("CB".into())),
            ("TraceMarker", Value::String("retained".into())),
        ],
    )
    .expect("fixture object");
    let (prepared, single) = prepare_input(input.clone(), ObservationsIn::Rows, false).unwrap();
    assert_eq!(prepared, input);
    assert!(!single);
    let (prepared, _) = prepare_input(input, ObservationsIn::Columns, false).unwrap();
    let Value::Object(prepared) = prepared else {
        panic!("dlarray expected")
    };
    assert_eq!(
        prepared.properties().get("TraceMarker"),
        Some(&Value::String("retained".into()))
    );

    let mut disagreement = prepared.clone();
    disagreement
        .replace_dl_property("Labels", Value::String("BC".into()))
        .expect("fixture property");
    let error =
        prepare_input(Value::Object(disagreement), ObservationsIn::Rows, false).unwrap_err();
    assert!(error.message().contains("Format and Labels disagree"));

    let mut conflicting = prepared;
    conflicting
        .replace_dl_property("Format", Value::String("BC".into()))
        .expect("fixture property");
    conflicting
        .replace_dl_property("Labels", Value::String("BC".into()))
        .expect("fixture property");
    let error =
        prepare_input(Value::Object(conflicting), ObservationsIn::Columns, false).unwrap_err();
    assert!(error.message().contains("conflicts"));
}

#[test]
fn single_sequence_runs_as_a_cbt_batch_of_one() {
    let sequence =
        Value::Tensor(Tensor::new((0..21).map(f64::from).collect(), vec![3, 7]).unwrap());
    let (prepared, single) = prepare_input(sequence, ObservationsIn::Rows, true).unwrap();
    assert!(single);
    let Value::Object(prepared) = prepared else {
        panic!("dlarray expected")
    };
    assert_eq!(
        prepared.properties().get("Format"),
        Some(&Value::string("CBT"))
    );
    let Some(Value::Tensor(data)) = prepared.properties().get("Data") else {
        panic!("tensor data expected")
    };
    assert_eq!(data.shape(), &[3, 1, 7]);
}
