use super::*;
use runmat_builtins::{BILSTM_LAYER_CLASS, CONVOLUTION_1D_LAYER_CLASS, LSTM_LAYER_CLASS};

fn convolution(padding: Option<Value>) -> ObjectInstance {
    let mut layer = ObjectInstance::new(CONVOLUTION_1D_LAYER_CLASS.owned());
    if let Some(padding) = padding {
        layer
            .replace_dl_property("Padding", padding)
            .expect("fixture property");
    }
    layer
}

fn admitted_padding(layer: &ObjectInstance) -> conv::Padding {
    let Controls::Convolution(options) = decode(layer, K::Convolution1D, "forward").unwrap() else {
        panic!("convolution controls expected")
    };
    options.padding
}

#[test]
fn absent_and_explicit_zero_padding_use_valid_geometry() {
    assert_eq!(admitted_padding(&convolution(None)), conv::Padding::Valid);
    assert_eq!(
        admitted_padding(&convolution(Some(Value::Num(0.0)))),
        conv::Padding::Valid
    );
    assert_eq!(
        admitted_padding(&convolution(Some(Value::String("same".into())))),
        conv::Padding::Same
    );
}

#[test]
fn convolution_text_modes_lower_without_changing_numeric_padding() {
    for mode in DeepLearningConvolutionPaddingMode::ALL {
        assert_eq!(
            admitted_padding(&convolution(Some(Value::String(
                mode.canonical_name().to_ascii_uppercase().into()
            )))),
            conv::Padding::from(mode)
        );
    }
    assert_eq!(
        admitted_padding(&convolution(Some(Value::Num(2.0)))),
        conv::Padding::Explicit { left: 2, right: 2 }
    );
    for mode in DeepLearningConvolutionPaddingValueMode::ALL {
        let mut layer = convolution(None);
        layer
            .replace_dl_property(
                O::PaddingValue.canonical_name(),
                Value::String(mode.canonical_name().to_ascii_uppercase().into()),
            )
            .expect("fixture property");
        let Controls::Convolution(options) =
            decode(&layer, K::Convolution1D, "forward").expect("padding-value mode must lower")
        else {
            panic!("convolution controls expected")
        };
        assert_eq!(options.padding_value, conv::PaddingValue::from(mode));
    }
    let mut layer = convolution(None);
    layer
        .replace_dl_property(O::PaddingValue.canonical_name(), Value::Num(3.5))
        .expect("fixture property");
    let Controls::Convolution(options) =
        decode(&layer, K::Convolution1D, "forward").expect("numeric padding value must lower")
    else {
        panic!("convolution controls expected")
    };
    assert_eq!(options.padding_value, conv::PaddingValue::Constant(3.5));
    for option in [O::Padding, O::PaddingValue] {
        let mut layer = convolution(None);
        layer
            .replace_dl_property(option.canonical_name(), Value::String("invented".into()))
            .expect("fixture property");
        assert!(decode(&layer, K::Convolution1D, "forward").is_err());
    }
}

#[test]
fn recurrent_modes_lower_for_both_layer_kinds() {
    for (kind, class) in [(K::Lstm, LSTM_LAYER_CLASS), (K::Bilstm, BILSTM_LAYER_CLASS)] {
        for mode in DeepLearningRecurrentOutputMode::ALL {
            let mut layer = ObjectInstance::new(class.owned());
            layer
                .replace_dl_property("NumHiddenUnits", Value::Num(2.0))
                .expect("fixture property");
            layer
                .replace_dl_property(
                    O::OutputMode.canonical_name(),
                    Value::String(mode.canonical_name().to_ascii_uppercase().into()),
                )
                .expect("fixture property");
            let Controls::Recurrent(options) =
                decode(&layer, kind, "forward").expect("output mode must lower")
            else {
                panic!("recurrent controls expected")
            };
            assert_eq!(options.output_mode, mode);
            for activation in DeepLearningRecurrentStateActivation::ALL {
                layer
                    .replace_dl_property(
                        O::StateActivationFunction.canonical_name(),
                        Value::String(activation.canonical_name().to_ascii_uppercase().into()),
                    )
                    .expect("fixture property");
                let Controls::Recurrent(options) =
                    decode(&layer, kind, "forward").expect("state activation must lower")
                else {
                    panic!("recurrent controls expected")
                };
                assert_eq!(options.state_activation, activation);
            }
            layer
                .remove_dl_property(O::StateActivationFunction.canonical_name())
                .expect("fixture property removal");
            for activation in DeepLearningRecurrentGateActivation::ALL {
                layer
                    .replace_dl_property(
                        O::GateActivationFunction.canonical_name(),
                        Value::String(activation.canonical_name().to_ascii_uppercase().into()),
                    )
                    .expect("fixture property");
                let Controls::Recurrent(options) =
                    decode(&layer, kind, "forward").expect("gate activation must lower")
                else {
                    panic!("recurrent controls expected")
                };
                assert_eq!(options.gate_activation, activation);
            }
            layer
                .remove_dl_property(O::GateActivationFunction.canonical_name())
                .expect("fixture property removal");
            for option in [
                O::OutputMode,
                O::StateActivationFunction,
                O::GateActivationFunction,
            ] {
                layer
                    .replace_dl_property(option.canonical_name(), Value::String("invented".into()))
                    .expect("fixture property");
                assert!(decode(&layer, kind, "forward").is_err());
                layer
                    .remove_dl_property(option.canonical_name())
                    .expect("fixture property removal");
            }
        }
    }
}
