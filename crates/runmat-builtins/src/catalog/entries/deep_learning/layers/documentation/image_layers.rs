//! R2026a references: https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/nnet.cnn.layer.convolution2dlayer.html,
//! .../nnet.cnn.layer.maxpooling2dlayer.html, .../nnet.cnn.layer.batchnormalizationlayer.html,
//! .../nnet.cnn.layer.flattenlayer.html, .../nnet.cnn.layer.additionlayer.html.

use super::*;

layer_documentation!(
    CONVOLUTION_2D,
    "convolution2dLayer",
    "Create a 2-D convolution layer object.",
    "`convolution2dLayer(filterSize, numFilters, Name, Value, ...)` creates a 2-D convolution layer. `filterSize` is a positive integer or a row `[h w]`; `numFilters` is a positive integer.",
    &["convolution2dLayer", "deep learning", "convolution", "image", "layer"],
    "layer = convolution2dLayer(5, 20, 'Name', 'conv1');\ndisp(layer.FilterSize); disp(layer.Description)",
    "     5     5\n20 5×5 convolutions with stride [1  1] and padding [0  0  0  0]",
    "assert(isequal(layer.FilterSize, [5 5]) && layer.NumFilters == 20); assert(isequal(layer.Stride, [1 1]) && isequal(layer.PaddingSize, [0 0 0 0])); assert(strcmp(layer.PaddingMode, 'manual') && strcmp(layer.NumChannels, 'auto')); s = convolution2dLayer([3 4], 8, 'Padding', 'same', 'Stride', 2); assert(strcmp(s.PaddingMode, 'same') && isequal(s.Stride, [2 2]));",
    "`Stride` and `DilationFactor` default to `[1 1]`; a scalar sets both dimensions. `Padding` is `'same'`, a nonnegative integer, `[a b]` (top/bottom `a`, left/right `b`) or `[t b l r]`; the layer stores `PaddingMode` and `PaddingSize`. `NumChannels` defaults to `'auto'`, `Weights` and `Bias` to `[]`, `WeightsInitializer` to `'glorot'`, `BiasInitializer` to `'zeros'`. Imported 2-D convolutions with weights execute in host networks; initializing the weights of a constructed layer inside `dlnetwork` is not yet supported."
);

layer_documentation!(
    MAX_POOLING_2D,
    "maxPooling2dLayer",
    "Create a 2-D max pooling layer object.",
    "`maxPooling2dLayer(poolSize, Name, Value, ...)` creates a 2-D max pooling layer. `poolSize` is a positive integer or a row `[h w]`.",
    &["maxPooling2dLayer", "deep learning", "pooling", "image", "layer"],
    "layer = maxPooling2dLayer(2, 'Stride', 2);\ndisp(layer.Description)",
    "2×2 max pooling with stride [2  2] and padding [0  0  0  0]",
    "assert(isequal(layer.PoolSize, [2 2]) && isequal(layer.Stride, [2 2])); assert(strcmp(layer.PaddingMode, 'manual') && ~layer.HasUnpoolingOutputs);",
    "`Stride` defaults to `[1 1]`. `Padding` takes the same forms as in `convolution2dLayer`. Host networks execute 2-D max pooling."
);

layer_documentation!(
    BATCH_NORMALIZATION,
    "batchNormalizationLayer",
    "Create a batch normalization layer object.",
    "`batchNormalizationLayer(Name, Value, ...)` creates a batch normalization layer, which normalizes each channel over the observations of a mini-batch and then scales and shifts the result.",
    &["batchNormalizationLayer", "deep learning", "normalization", "layer"],
    "layer = batchNormalizationLayer('Name', 'BN1');\nfprintf('%g %g %g\\n', layer.MeanDecay, layer.VarianceDecay, layer.Epsilon);",
    "0.1 0.1 1e-05",
    "assert(strcmp(layer.Name, 'BN1') && strcmp(layer.NumChannels, 'auto')); assert(isempty(layer.TrainedMean) && isempty(layer.TrainedVariance) && isempty(layer.Scale) && isempty(layer.Offset)); assert(strcmp(layer.Description, 'Batch normalization'));",
    "`MeanDecay` and `VarianceDecay` default to 0.1 and must be in (0, 1]. `Epsilon` defaults to `1e-5` and must be at least `1e-5`. `TrainedMean`, `TrainedVariance`, `Scale` and `Offset` default to `[]`; `ScaleInitializer` is `'ones'` and `OffsetInitializer` `'zeros'`. Networks that contain a batch normalization layer cannot yet run `predict`, `forward` or training: the network planner reports an unsupported-layer error."
);

layer_documentation!(
    FLATTEN,
    "flattenLayer",
    "Create a flatten layer object.",
    "`flattenLayer(Name, Value)` creates a layer that collapses the spatial and channel dimensions of each observation into the channel dimension.",
    &["flattenLayer", "deep learning", "flatten", "layer"],
    "layer = flattenLayer('Name', 'flat');\ndisp(layer.Description)",
    "Flatten",
    "assert(strcmp(layer.Name, 'flat') && strcmp(layer.Type, 'Flatten'));",
    "In host networks the layer flattens `SSC`/`SSCB` image data to `CB` in column-major order (height fastest, then width, then channel). Sequence data with a time dimension is not yet flattened by the host planner."
);

layer_documentation!(
    ADDITION,
    "additionLayer",
    "Create an addition layer object.",
    "`additionLayer(numInputs, Name, Value)` creates a layer that adds `numInputs` inputs element-wise. The inputs are named `in1`, `in2`, ... .",
    &["additionLayer", "deep learning", "addition", "layer"],
    "layer = additionLayer(2, 'Name', 'add_1');\ndisp(layer.Description)",
    "Element-wise addition of 2 inputs",
    "assert(layer.NumInputs == 2 && isequal(layer.InputNames, {'in1', 'in2'}));",
    "`numInputs` is an integer of at least 2. Host DAG networks execute addition layers."
);
