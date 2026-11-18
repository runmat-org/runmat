use super::*;

layer_documentation!(
    FULLY_CONNECTED,
    "fullyConnectedLayer",
    "Create a fully connected layer object.",
    "`fullyConnectedLayer(outputSize, Name, Value, ...)` requires a positive integer output size and stores common name-value properties.",
    &["fullyConnectedLayer", "deep learning", "layer", "neural network"],
    "layer = fullyConnectedLayer(10, 'Name', 'fc1'); fprintf('%g\\n', layer.OutputSize);",
    "10",
    "assert(layer.OutputSize == 10); assert(strcmp(layer.Name, 'fc1'));",
    "The result has class `nnet.cnn.layer.FullyConnectedLayer`; `OutputSize` is stored as a scalar. On the host, the default `spatial-channel` operation flattens a 2-D image input in height, width, channel order and outputs an `OutputSize`-by-batch array. For example, the weight matrix for a 2-by-3 grayscale image has six input columns. The R2026a positional `dim` form stores `OperationDimension`; numeric dimensions still require a compatible execution route. Supply `Weights` and `Bias` to use existing parameters."
);
