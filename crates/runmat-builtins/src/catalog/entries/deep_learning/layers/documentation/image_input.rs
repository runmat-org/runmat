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
    "The input layer checks height, width, and channel counts. Unformatted batches use \
     height-by-width-by-channels-by-batch (SSCB) order. On the host, `zerocenter` subtracts \
     `Mean`, and `zscore` also divides by a finite positive `StandardDeviation`. \
     `rescale-zero-one` and `rescale-symmetric` map finite, nondegenerate ranges into \
     [0,1] and [-1,1], respectively; values outside the fitted range extrapolate. \
     `dlnetwork` initializes an empty set of required statistics and stores them as single precision. \
     For `zerocenter` and the rescaling modes, `trainnet` fits statistics from real predictors \
     before the first minibatch: `auto` and `channel` fit per channel, `element` fits per image \
     location and channel, and `all` fits scalars. Set `ResetInputNormalization=false` for fixed \
     statistics. With `Normalization='none'` and `SplitComplexInputs=true`, the host layer outputs \
     real channels followed by imaginary channels, using zeros for the imaginary channels of real \
     input. Z-score fitting, constant or nonfinite ranges, GPU normalization or splitting, complex \
     deviations, real-to-complex promotion, custom functions, and combining splitting with \
     normalization are not supported."
);
