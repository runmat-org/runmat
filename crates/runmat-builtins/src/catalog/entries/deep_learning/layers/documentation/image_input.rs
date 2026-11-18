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
    "The input layer checks height, width, and channel counts. Unformatted batches use height-by-width-by-channels-by-batch (SSCB) order; a single image may omit trailing singleton dimensions. On the host, `zerocenter` subtracts the scalar, per-channel, or full-image `Mean`, and `zscore` also divides by a finite positive `StandardDeviation`. `dlnetwork` fills empty statistics with zero mean and unit standard deviation and stores them as single precision, as in R2026a. For `zerocenter`, `trainnet` fits means from admitted real predictors before the first minibatch: `auto` and `channel` fit per channel, `element` fits per image location and channel, and `all` fits a scalar. Set `ResetInputNormalization=false` for fixed statistics in training, or use `Normalization='none'` for unchanged input. Z-score fitting, GPU normalization, real-to-complex promotion, complex deviations, rescaling, custom functions, and complex splitting are not supported."
);
