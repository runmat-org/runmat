use super::*;
use crate::dispatcher::call_builtin_async;
use futures::executor::block_on;

fn call(name: &str, args: &[Value]) -> Value {
    block_on(call_builtin_async(name, args))
        .unwrap()
        .value()
        .clone()
}

fn row(values: &[f64]) -> Value {
    Value::Tensor(runmat_value::Tensor::new(values.to_vec(), vec![1, values.len()]).unwrap())
}

// https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.inputlayer.html
#[test]
fn input_layer_displays_documented_properties() {
    let layer = call(
        "inputLayer",
        &[row(&[64., 3., f64::NAN]), Value::string("SCB")],
    );
    assert_eq!(
        display_lines(&layer).unwrap(),
        [
            "  InputLayer with properties:",
            "",
            "           Name: ''",
            "      InputSize: [64 3 NaN]",
            "    InputFormat: 'SCB'",
        ]
    );
}

// https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.dropoutlayer.html
#[test]
fn dropout_layer_displays_hyperparameters() {
    let layer = call(
        "dropoutLayer",
        &[Value::string("Name"), Value::string("drop1")],
    );
    assert_eq!(
        display_lines(&layer).unwrap(),
        [
            "  DropoutLayer with properties:",
            "",
            "           Name: 'drop1'",
            "",
            "   Hyperparameters",
            "    Probability: 0.5000",
        ]
    );
}

// https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.grulayer.html
#[test]
fn gru_layer_displays_documented_groups_and_array_rows() {
    let layer = call(
        "gruLayer",
        &[
            Value::Num(100.),
            Value::string("Name"),
            Value::string("gru1"),
        ],
    );
    let lines = display_lines(&layer).unwrap();
    assert_eq!(lines[0], "  GRULayer with properties:");
    assert_eq!(lines[2], "                       Name: 'gru1'");
    assert_eq!(lines[3], "                 InputNames: {'in'}");
    assert!(lines.contains(&"   Hyperparameters".to_owned()));
    assert!(lines.contains(&"             NumHiddenUnits: 100".to_owned()));
    assert!(lines.contains(&"              ResetGateMode: 'after-multiplication'".to_owned()));
    assert!(lines.contains(&"   Learnable Parameters".to_owned()));
    assert!(lines.contains(&"   State Parameters".to_owned()));
    assert_eq!(lines.last().unwrap(), SHOW_ALL);

    let layers = [
        call("sequenceInputLayer", &[Value::Num(12.)]),
        call("gruLayer", &[Value::Num(100.)]),
        call("fullyConnectedLayer", &[Value::Num(9.)]),
        call("softmaxLayer", &[]),
    ];
    assert_eq!(
        layer_array_lines(&[4, 1], &layers).unwrap(),
        [
            "  4×1 Layer array with layers:",
            "",
            "     1   ''   Sequence Input    Sequence input with 12 channels",
            "     2   ''   GRU               GRU with 100 hidden units",
            "     3   ''   Fully Connected   Fully connected layer with output size 9",
            "     4   ''   Softmax           Softmax",
        ]
    );
}
