use super::*;

layer_documentation!(
    SOFTMAX,
    "softmaxLayer",
    "Create a layer that normalizes probabilities across channels.",
    "`softmaxLayer()` creates a channel-wise softmax layer. Set `Name` to identify the layer within a network.",
    &["softmaxLayer", "deep learning", "softmax", "layer"],
    "layer = softmaxLayer('Name', 'prob'); fprintf('%s\\n', layer.Name);",
    "prob",
    "assert(strcmp(layer.Name, 'prob')); assert(strcmp(layer.InputNames{1}, 'in')); assert(strcmp(layer.OutputNames{1}, 'out'));",
    "The layer declares one input named `in` and one output named `out`. In a network it computes softmax along the C dimension and preserves other axes. Use `softmax` to apply the same operation directly to a dlarray."
);
