# Legacy Keras import

`importKerasLayers` reads legacy TensorFlow-Keras architecture JSON and returns a typed Layer row for `Sequential` or a LayerGraph for `Model`. The reader admits nonempty files up to 2 MiB through the shared captured filesystem provider. Bare filenames search the current folder and MATLAB path. Duplicate JSON members, undeclared versions, modern archive envelopes, and custom layer code fail before RunMat publishes a model.

This slice admits TensorFlow backend tags 2.2, 2.3, and 2.4.0. A model needs one feature or channels-last image input and one result. Supported layers:

| Keras layer | RunMat layer | Notes |
|---|---|---|
| Dense | fullyConnectedLayer | feature input |
| Conv2D | convolution2dLayer | channels_last, `valid` or `same` padding (TensorFlow split: the extra row or column goes after), strides or dilation, optional bias |
| MaxPooling2D, AveragePooling2D | maxPooling2dLayer, averagePooling2dLayer | `pool_size`, `strides` (default `pool_size`), `valid` or `same`; average pooling excludes padding |
| BatchNormalization | batchNormalizationLayer | channel axis; `center`/`scale` off give Offset 0 / Scale 1; MeanDecay = 1 - momentum |
| Flatten | Keras Flatten (C-style order) | channels_last image input |
| Add | additionLayer | identical input geometries |
| Concatenate | depthConcatenationLayer | channel (last) axis, two or more inputs |
| Activation, ReLU, ELU, Softmax | reluLayer, eluLayer, softmaxLayer | linear aliases its producer |
| Dropout | dropoutLayer | linear graphs only |

An inline activation becomes its own layer named `<layer>_<activation>`, for example `dense_1_softmax`. An appended output layer is named after the terminal Keras layer: `ClassificationLayer_<name>` or `RegressionLayer_<name>`. Each functional layer must have one call, one tensor output, and no call keywords. The importer retains source names; an implicit input takes the first layer's `_input` suffix.

Use `ImageInputSize` to fill unknown image dimensions. OutputLayerType can append a classification or regression output to a feature output. With the default `ImportWeights=false`, Dense and Conv2D start with empty Weights and Bias and batch normalization with empty statistics. The ordinary `dlnetwork` initializer fills them using admitted zero, one, or Glorot-uniform settings. The predictor uses RunMat's native precision policy; the imported Keras dtype tag does not define a mixed-precision policy. Custom initializers, sparsity, ragged values, fixed batch, source constraints and regularizers, pixel outputs, and managed host budgets are outside this slice.

## Separate pretrained weights

`importKerasNetwork(modelfile,'WeightFile',weights,'OutputLayerType',type)` binds trained Dense weights on native hosts. Use `importKerasLayers(modelfile,'ImportWeights',true,'WeightFile',weights)` for the same JSON architecture and checkpoint while retaining the Layer or LayerGraph result. The legacy archive uses a `layer_names` manifest and each layer's `weight_names`. A manifest may instead use consecutive numbered fixed-width parts starting with zero, as written by the legacy Keras writer for long name lists. Dense uses `kernel:0` and `bias:0` directly in its group or through a same-named child. Link and dataset order does not select ownership. An unweighted layer can be absent or carry an empty names attribute. The reader rejects extra layers or weights.

The archive reader reads the file once through the captured filesystem provider (at most 64 MiB) and parses that snapshot with RunMat's bounded HDF5 reader (`io/hdf5/bounded`), on native hosts and in the browser. It admits hard links with one owner each, and local unfiltered contiguous or compact little-endian IEEE single or double data, and rejects overlapping parameter storage. Keras stores kernels in row-major order: Dense's [inputs,outputs] words are already the column-major [outputs,inputs] tensor, and Conv2D's [height,width,channels,filters] kernel is reordered into the column-major tensor of the same extents. Biases and batch-normalization vectors become 1×1×C tensors for images. The importer publishes an initialized SeriesNetwork for Sequential or DAGNetwork for Model. Use the classification or regression output option; classification binds explicit Classes or the documented numbered classes.

Dense defaults to a kernel and a bias. With `use_bias=false`, the host layer has only a kernel slot. Its public Bias is empty, and initialization and host adjoints leave it empty. An inline or separate checkpoint for that layer must omit `bias:0` from both its name list and data group. Bias-free Dense has no resident GPU path.

## HDF5 models

The reader admits a legacy HDF5 model whose root stores `model_config`, `keras_version`, `backend`, and optional `training_config` as scalar text attributes: variable-length (as h5py writes Python strings) or fixed-width, ASCII or UTF-8. Each config attribute is limited to 64 KiB and each version or backend tag to 32 bytes. A variable-length value's declared length is checked against that limit and against its global heap object before any bytes are copied. Name lists (`layer_names`, `weight_names`) may be fixed-width or variable-length. It binds inline weights from `/model_weights`. Use `WeightFile` only when that group is absent. The Layers call reads just the architecture and output metadata unless `ImportWeights=true`.

Saved string loss names for categorical cross-entropy and sparse categorical cross-entropy select classification. Saved mean squared error selects regression. When the file has no loss, use `OutputLayerType`; the network call requires it in that case. The reader does not restore optimizer state, instantiate serialized loss objects, or translate weighted or multiple losses.

The reader supports the HDF5 structures that legacy Keras writers produce: superblock versions 0 to 3, object header versions 1 and 2 with continuation chunks, symbol-table and compact link-message groups, and compact attribute storage. Dense link or attribute storage (fractal heaps), chunked or filtered datasets, external data and committed datatypes are rejected.

RunMat also excludes scoped parameter names outside the admitted layout, unsupported layers and graphs, Keras 3 `.keras` ZIP archives and TensorFlow SavedModel. The legacy APIs do not insert placeholder layers or publish disconnected results.

References: [MathWorks layer import](https://www.mathworks.com/help/deeplearning/ref/importkeraslayers.html), [MathWorks network import](https://www.mathworks.com/help/deeplearning/ref/importkerasnetwork.html), [Deep Learning Toolbox Reference](https://www.mathworks.com/help/pdf_doc/deeplearning/nnet_ref.pdf), [Keras 2.2.4 Dense](https://raw.githubusercontent.com/keras-team/keras/2.2.4/keras/layers/core.py), [Keras 2.2.4 HDF5 writer](https://raw.githubusercontent.com/keras-team/keras/2.2.4/keras/engine/saving.py), [h5py 2.10 type inference](https://raw.githubusercontent.com/h5py/h5py/2.10.0/h5py/_hl/base.py), [h5py 3.14 string storage](https://docs.h5py.org/en/3.14.0/strings.html), [HDF5 attribute transfer](https://raw.githubusercontent.com/HDFGroup/hdf5/hdf5_1.14.6/src/H5A.c), and [HDF5 VLEN conversion](https://raw.githubusercontent.com/HDFGroup/hdf5/hdf5_1.14.6/src/H5Tconv_vlen.c).
