use super::*;

layer_documentation!(
    IMAGE_INPUT,
    "imageInputLayer",
    "Specify the height, width, and channels of images entering a network.",
    "`imageInputLayer([height width channels], Name=Value)` creates an ImageInputLayer. For grayscale, use `[height width]` or `[height width 1]`.",
    &["imageInputLayer", "image", "deep learning", "input layer", "SSCB"],
    "layer = imageInputLayer([28 30], 'Normalization', 'none'); fprintf('%d %d\n', layer.InputSize);",
    "28 30",
    "assert(isequal(layer.InputSize, [28 30])); assert(layer.NumInputs == 0); assert(layer.NumOutputs == 1);",
    "The input layer checks height, width, and channel counts. Unformatted batches use height-by-width-by-channels-by-batch (SSCB) order; a single image may omit trailing singleton dimensions. The default `Normalization='zerocenter'` subtracts a scalar, per-channel, or full-image `Mean` on the host. `dlnetwork` initializes an empty mean to zero and stores the initialized mean as single precision, as in R2026a. By default, `trainnet` fits the mean from the admitted real image predictors before the first minibatch: `auto` and `channel` fit one mean per channel, `element` fits one per image location and channel, and `all` fits a scalar. Set `ResetInputNormalization=false` to keep a fixed mean, or use `Normalization='none'` for unchanged input. GPU centering, real-to-complex promotion, other normalization modes, and splitting complex inputs are not supported."
);
