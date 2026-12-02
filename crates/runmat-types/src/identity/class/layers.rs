//! Canonical identities for the public deep-learning layer objects.

use super::{ClassIdentity, StaticClassIdentity};

pub const FULLY_CONNECTED_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.FullyConnectedLayer");
pub const FEATURE_INPUT_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.FeatureInputLayer");
pub const SEQUENCE_INPUT_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.SequenceInputLayer");
pub const IMAGE_INPUT_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.ImageInputLayer");
pub const INPUT_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.InputLayer");
pub const DROPOUT_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.DropoutLayer");
pub const RELU_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.ReLULayer");
pub const ELU_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.ELULayer");
pub const GELU_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.GELULayer");
pub const WORD_EMBEDDING_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.WordEmbeddingLayer");
pub const POSITION_EMBEDDING_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.PositionEmbeddingLayer");
pub const SELF_ATTENTION_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.SelfAttentionLayer");
pub const INDEXING_1D_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.Indexing1DLayer");
pub const SOFTMAX_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.SoftmaxLayer");
pub const CLASSIFICATION_OUTPUT_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.ClassificationOutputLayer");
pub const REGRESSION_OUTPUT_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.RegressionOutputLayer");
pub const LAYER_NORMALIZATION_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.LayerNormalizationLayer");
pub const GLOBAL_AVERAGE_POOLING_1D_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.GlobalAveragePooling1DLayer");
pub const LSTM_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.LSTMLayer");
pub const GRU_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.GRULayer");
pub const BILSTM_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.BiLSTMLayer");
pub const CONVOLUTION_1D_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.Convolution1DLayer");
pub const CONVOLUTION_2D_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.Convolution2DLayer");
pub const GROUPED_CONVOLUTION_2D_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.GroupedConvolution2DLayer");
pub const ONNX_FLATTEN_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.onnx.layer.FlattenLayer");
pub const KERAS_FLATTEN_C_STYLE_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.keras.layer.FlattenCStyleLayer");
/// The elementwise scale-and-offset layer that importONNXLayers creates for
/// an ONNX Add after a recurrent MatMul.
pub const ONNX_ELEMENTWISE_AFFINE_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.onnx.layer.ElementwiseAffineLayer");
/// The layer that stands in for an ONNX operator or output that the
/// importer cannot convert (findPlaceholderLayers lists them).
pub const ONNX_PLACEHOLDER_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.onnx.layer.PlaceholderLayer");
/// The PReLU layer that importKerasLayers/importKerasNetwork create.
pub const KERAS_PRELU_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.keras.layer.PreluLayer");
pub const MAX_POOLING_2D_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.MaxPooling2DLayer");
pub const AVERAGE_POOLING_2D_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.AveragePooling2DLayer");
pub const ADDITION_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.AdditionLayer");
pub const DEPTH_CONCATENATION_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.DepthConcatenationLayer");
pub const BATCH_NORMALIZATION_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.BatchNormalizationLayer");
pub const FLATTEN_LAYER_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("nnet.cnn.layer.FlattenLayer");

pub const LAYER_CLASS: StaticClassIdentity = StaticClassIdentity::new("nnet.cnn.layer.Layer");

pub fn is_layer_array_class(identity: &ClassIdentity) -> bool {
    identity.is(LAYER_CLASS) || layer_array_leaf(identity).is_some()
}

/// The standard value-layer leaves directly admitted by the Layer array family.
pub fn layer_array_leaf(identity: &ClassIdentity) -> Option<StaticClassIdentity> {
    [
        FULLY_CONNECTED_LAYER_CLASS,
        FEATURE_INPUT_LAYER_CLASS,
        SEQUENCE_INPUT_LAYER_CLASS,
        IMAGE_INPUT_LAYER_CLASS,
        INPUT_LAYER_CLASS,
        DROPOUT_LAYER_CLASS,
        RELU_LAYER_CLASS,
        ELU_LAYER_CLASS,
        GELU_LAYER_CLASS,
        WORD_EMBEDDING_LAYER_CLASS,
        POSITION_EMBEDDING_LAYER_CLASS,
        SELF_ATTENTION_LAYER_CLASS,
        INDEXING_1D_LAYER_CLASS,
        SOFTMAX_LAYER_CLASS,
        CLASSIFICATION_OUTPUT_LAYER_CLASS,
        REGRESSION_OUTPUT_LAYER_CLASS,
        LAYER_NORMALIZATION_LAYER_CLASS,
        GLOBAL_AVERAGE_POOLING_1D_LAYER_CLASS,
        LSTM_LAYER_CLASS,
        GRU_LAYER_CLASS,
        BILSTM_LAYER_CLASS,
        CONVOLUTION_1D_LAYER_CLASS,
        CONVOLUTION_2D_LAYER_CLASS,
        GROUPED_CONVOLUTION_2D_LAYER_CLASS,
        ONNX_FLATTEN_LAYER_CLASS,
        KERAS_FLATTEN_C_STYLE_LAYER_CLASS,
        ONNX_ELEMENTWISE_AFFINE_LAYER_CLASS,
        ONNX_PLACEHOLDER_LAYER_CLASS,
        KERAS_PRELU_LAYER_CLASS,
        MAX_POOLING_2D_LAYER_CLASS,
        AVERAGE_POOLING_2D_LAYER_CLASS,
        ADDITION_LAYER_CLASS,
        DEPTH_CONCATENATION_LAYER_CLASS,
        BATCH_NORMALIZATION_LAYER_CLASS,
        FLATTEN_LAYER_CLASS,
    ]
    .into_iter()
    .find(|leaf| identity.is(*leaf))
}
