use super::*;

layer_documentation!(
    INPUT,
    "inputLayer",
    "Specify the size and optional dimension labels of a network input.",
    "Start a network with `inputLayer(inputSize, inputFormat)` to identify spatial, channel, batch, time, and unspecified dimensions. Use `NaN` for a variable batch or time extent. Omit the format for unformatted data and use subsequent layers that accept unformatted input.",
    &["input layer", "dimension labels", "neural network"],
    "in = inputLayer([4 NaN], 'CB', 'Name', 'features');\nin.NumInputs",
    "0",
    "assert(in.NumInputs == 0);",
    "The layer has no incoming ports and one output. It checks input dimensions without normalizing data. Its declared axes are available to the downstream RunMat layers that support those axes."
);
