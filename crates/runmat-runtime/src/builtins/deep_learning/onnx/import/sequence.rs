//! ONNX sequence models: LSTM to `lstmLayer`, the fused Flatten→Softmax
//! custom layer, and placeholder output layers (R2026a importONNXLayers
//! "Import ONNX Model as Layer Graph with Placeholder Layers").

use runmat_value::{NumericStorage, Tensor};

use super::{charge, fail, initializer, integer, no_attributes, read, unsupported, Tensors};
use crate::builtins::deep_learning::BuiltinResult;

/// ONNX LSTM gate blocks are ordered input, output, forget, cell; lstmLayer
/// stores input, forget, cell candidate, output. Block `b` of the lstmLayer
/// parameters is ONNX block `GATE_SOURCE[b]`.
const GATE_SOURCE: [usize; 4] = [0, 2, 3, 1];

/// The learnables of an imported forward LSTM whose last hidden state
/// (`Y_h`) is the only output read.
pub(super) struct Lstm {
    pub hidden: usize,
    pub input_weights: Tensor,
    pub recurrent_weights: Tensor,
    pub bias: Tensor,
}

/// Admits an ONNX LSTM node and returns it with the name of its `Y_h`
/// output, which becomes the lstmLayer's output (OutputMode "last").
pub(super) fn lstm<'a>(
    node: &read::Node<'a>,
    tensors: &Tensors<'_, '_>,
    channels: usize,
    dtype: u64,
    remaining_bytes: &mut usize,
    function: &'static str,
) -> BuiltinResult<(Lstm, &'a str)> {
    let mut attrs = node.attributes.clone();
    let hidden = integer(&mut attrs, "hidden_size", 0, function)?;
    let hidden = usize::try_from(hidden)
        .ok()
        .filter(|hidden| (1..=100_000).contains(hidden))
        .ok_or_else(|| fail(function, "LSTM requires a positive hidden_size attribute"))?;
    match attrs.remove("direction") {
        None | Some(read::Attribute::String("forward")) => {}
        Some(read::Attribute::String(direction)) => {
            return Err(unsupported(
                function,
                format!("LSTM direction '{direction}' is not supported; only forward LSTM imports"),
            ))
        }
        Some(_) => return Err(fail(function, "LSTM direction must be a string attribute")),
    }
    if integer(&mut attrs, "layout", 0, function)? != 0
        || integer(&mut attrs, "input_forget", 0, function)? != 0
    {
        return Err(unsupported(
            function,
            "LSTM requires layout=0 and input_forget=0",
        ));
    }
    no_attributes(attrs, node, function)?;
    let optional_empty = |index: usize| node.inputs.get(index).is_none_or(|name| name.is_empty());
    if node.inputs.len() < 3 || (4..8).any(|index| !optional_empty(index)) || node.inputs.len() > 8
    {
        return Err(unsupported(
            function,
            "LSTM supports X, W, R and B inputs; sequence lengths, initial states and peepholes are not supported",
        ));
    }
    let y_h = match node.outputs.as_slice() {
        [y, y_h] | [y, y_h, ""] if y.is_empty() && !y_h.is_empty() => *y_h,
        _ => {
            return Err(unsupported(
                function,
                "LSTM import supports a network that reads only the last hidden state (Y_h)",
            ))
        }
    };
    let gates = 4 * hidden;
    let weights = initializer(tensors, node.op, node.inputs[1], dtype, function)?;
    if weights.dims != [1, gates, channels] {
        return Err(fail(
            function,
            "LSTM W must have size [1 4*hidden_size input_size]",
        ));
    }
    let recurrent = initializer(tensors, node.op, node.inputs[2], dtype, function)?;
    if recurrent.dims != [1, gates, hidden] {
        return Err(fail(
            function,
            "LSTM R must have size [1 4*hidden_size hidden_size]",
        ));
    }
    charge(
        remaining_bytes,
        gates.checked_mul(channels + hidden + 1),
        dtype,
        function,
    )?;
    let source_row = |row: usize| GATE_SOURCE[row / hidden] * hidden + row % hidden;
    // Row-major [4H K] ONNX matrix to a column-major 4H-by-K tensor.
    let matrix = |values: &NumericStorage, columns: usize| {
        let indices = (0..columns)
            .flat_map(|column| (0..gates).map(move |row| source_row(row) * columns + column))
            .collect::<Vec<_>>();
        Tensor::from_numeric_storage(gather(values, &indices), vec![gates, columns])
            .map_err(|error| fail(function, error))
    };
    let input_weights = matrix(&weights.data, channels)?;
    let recurrent_weights = matrix(&recurrent.data, hidden)?;
    let bias = match node.inputs.get(3).filter(|name| !name.is_empty()) {
        Some(name) => {
            let bias = initializer(tensors, node.op, name, dtype, function)?;
            if bias.dims != [1, 2 * gates] {
                return Err(fail(function, "LSTM B must have size [1 8*hidden_size]"));
            }
            // B holds the input bias Wb then the recurrent bias Rb; lstmLayer
            // has one Bias, their sum.
            let storage = match &bias.data {
                NumericStorage::F32(values) => NumericStorage::F32(
                    (0..gates)
                        .map(|row| values[source_row(row)] + values[gates + source_row(row)])
                        .collect(),
                ),
                NumericStorage::F64(values) => NumericStorage::F64(
                    (0..gates)
                        .map(|row| values[source_row(row)] + values[gates + source_row(row)])
                        .collect(),
                ),
                _ => unreachable!("admitted dtype"),
            };
            Tensor::from_numeric_storage(storage, vec![gates, 1])
                .map_err(|error| fail(function, error))?
        }
        None => crate::builtins::common::tensor::zeros_with_dtype(
            &[gates, 1],
            input_weights.numeric_dtype(),
        )
        .map_err(|error| fail(function, error))?,
    };
    Ok((
        Lstm {
            hidden,
            input_weights,
            recurrent_weights,
            bias,
        },
        y_h,
    ))
}

fn gather(values: &NumericStorage, indices: &[usize]) -> NumericStorage {
    match values {
        NumericStorage::F32(values) => {
            NumericStorage::F32(indices.iter().map(|&index| values[index]).collect())
        }
        NumericStorage::F64(values) => {
            NumericStorage::F64(indices.iter().map(|&index| values[index]).collect())
        }
        _ => unreachable!("admitted dtype"),
    }
}

/// The class name of the custom layer generated for an ONNX Flatten that
/// feeds a Softmax: `Flatten_To_SoftmaxLayer<1000 + node count>`.
pub(super) fn flatten_to_softmax_class(node_count: usize) -> String {
    format!("Flatten_To_SoftmaxLayer{}", 1000 + node_count)
}

/// The class file of the generated Flatten→Softmax layer: it flattens every
/// non-batch dimension of its input into channels and applies softmax over
/// the channels of each observation.
pub(super) fn flatten_to_softmax_source(class: &str, namespace: &str, model: &str) -> String {
    format!(
        "classdef {class} < nnet.layer.Layer & nnet.layer.Formattable\n\
         \x20   % {class} imports the ONNX operators Flatten and Softmax of\n\
         \x20   % '{model}'. It flattens the input of each observation into\n\
         \x20   % channels and applies softmax over the channels.\n\
         \x20   %\n\
         \x20   % importONNXLayers generated this file. Edit predict to change\n\
         \x20   % what the layer computes.\n\n\
         \x20   methods\n\
         \x20       function obj = {class}(name)\n\
         \x20           obj.Name = name;\n\
         \x20           obj.Type = '{namespace}.{class}';\n\
         \x20           obj.Description = '{namespace}.{class}';\n\
         \x20       end\n\n\
         \x20       function Z = predict(obj, X)\n\
         \x20           fmt = dims(X);\n\
         \x20           x = extractdata(X);\n\
         \x20           batch = find(fmt == 'B');\n\
         \x20           observations = 1;\n\
         \x20           if ~isempty(batch)\n\
         \x20               order = [setdiff(1:max(ndims(x), numel(fmt)), batch), batch];\n\
         \x20               x = permute(x, order);\n\
         \x20               observations = size(x, numel(order));\n\
         \x20           end\n\
         \x20           x = reshape(x, [], observations);\n\
         \x20           x = exp(x - max(x, [], 1));\n\
         \x20           Z = dlarray(x ./ sum(x, 1), 'CB');\n\
         \x20       end\n\
         \x20   end\n\
         end\n"
    )
}

/// The first line of the import warning for placeholder layers (R2026a).
pub(super) const PLACEHOLDER_WARNING: &str = "Unable to import some ONNX operators, because they are not supported. They have been replaced by placeholder layers. To find these layers, call the function findPlaceholderLayers on the returned object.";

/// The full warning for an output whose data format is unknown.
pub(super) fn unknown_output_warning(output: &str) -> String {
    format!(
        "{PLACEHOLDER_WARNING}\n1 operators(s)\t:\tUnable to create an output layer for the ONNX network output '{output}' because its data format is unknown or unsupported by the output layers.\n                        If you know its format, pass it using the 'OutputDataFormats' argument."
    )
}
