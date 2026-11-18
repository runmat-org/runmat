use super::*;

layer_documentation!(
    DROPOUT,
    "dropoutLayer",
    "Randomly zero and rescale elements during neural network training.",
    "Add `dropoutLayer` between other network layers. The default probability is 0.5. `forward` and `trainnet` sample independently for each element and scale retained elements by `1/(1-p)`. `predict` passes the values through without changing the random stream.",
    &["dropout", "regularization", "neural network"],
    "drop = dropoutLayer(0.25, 'Name', 'drop');\ndrop.Probability",
    "0.25",
    "assert(drop.Probability == 0.25);",
    "The layer has one input and one output, preserves tensor shape and precision, and adds no learnable parameters or network state. Host `forward` supports real and complex values. Nonzero training dropout on explicit gpuArray data is not supported."
);
