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
    "For prediction, specify `Normalization='none'`. The input layer checks height, width, and channel counts. Unformatted batches use height-by-width-by-channels-by-batch (SSCB) order; a single image may omit trailing singleton dimensions. Construction records the R2026a defaults `Normalization='zerocenter'`, `NormalizationDimension='auto'`, and `SplitComplexInputs=false`. Computing or applying normalization statistics, custom normalization functions, and splitting complex inputs are not supported in this execution path."
);
