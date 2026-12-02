use crate::{
    BILSTM_LAYER_CLASS, CLASSIFICATION_OUTPUT_LAYER_CLASS, CONVOLUTION_1D_LAYER_CLASS,
    DROPOUT_LAYER_CLASS, ELU_LAYER_CLASS, FEATURE_INPUT_LAYER_CLASS, FULLY_CONNECTED_LAYER_CLASS,
    GLOBAL_AVERAGE_POOLING_1D_LAYER_CLASS, GRU_LAYER_CLASS, IMAGE_INPUT_LAYER_CLASS,
    INPUT_LAYER_CLASS, LAYER_NORMALIZATION_LAYER_CLASS, LSTM_LAYER_CLASS,
    REGRESSION_OUTPUT_LAYER_CLASS, RELU_LAYER_CLASS, SEQUENCE_INPUT_LAYER_CLASS,
    SOFTMAX_LAYER_CLASS,
};
use runmat_types::{ClassIdentity, StaticClassIdentity};

/// The finite set of canonical layer classes admitted by RunMat.
/// This does not assert that every configured form is executable yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeepLearningLayerKind {
    Input,
    FeatureInput,
    SequenceInput,
    ImageInput,
    FullyConnected,
    Convolution1D,
    Convolution2D,
    GroupedConvolution2D,
    OnnxFlatten,
    /// nnet.onnx.layer.ElementwiseAffineLayer (importONNXLayers).
    OnnxElementwiseAffine,
    /// nnet.onnx.layer.PlaceholderLayer (importONNXLayers).
    OnnxPlaceholder,
    KerasFlattenCStyle,
    MaxPooling2D,
    AveragePooling2D,
    Addition,
    DepthConcatenation,
    Lstm,
    Bilstm,
    Gru,
    LayerNormalization,
    GlobalAveragePooling1D,
    Relu,
    Elu,
    Dropout,
    Softmax,
    ClassificationOutput,
    RegressionOutput,
    Gelu,
    BatchNormalization,
    Flatten,
    /// Imported Keras PReLU (learnable Alpha, retained RawAlpha).
    Prelu,
    WordEmbedding,
    PositionEmbedding,
    SelfAttention,
    /// Selects the first or last time step (the BERT classifier head's
    /// [CLS] selection).
    Indexing1D,
}

impl DeepLearningLayerKind {
    pub const fn is_input(self) -> bool {
        matches!(
            self,
            Self::Input | Self::FeatureInput | Self::SequenceInput | Self::ImageInput
        )
    }

    pub const fn is_output(self) -> bool {
        matches!(self, Self::ClassificationOutput | Self::RegressionOutput)
    }

    pub const fn is_spatial_pool(self) -> bool {
        matches!(self, Self::MaxPooling2D | Self::AveragePooling2D)
    }

    pub const fn is_spatial_convolution(self) -> bool {
        matches!(self, Self::Convolution2D | Self::GroupedConvolution2D)
    }

    pub const fn is_image_flatten(self) -> bool {
        matches!(
            self,
            Self::OnnxFlatten | Self::KerasFlattenCStyle | Self::Flatten
        )
    }

    /// Layers that only importers create (MATLAB exposes no constructor).
    pub const fn is_import_only(self) -> bool {
        matches!(
            self,
            Self::OnnxFlatten
                | Self::OnnxElementwiseAffine
                | Self::OnnxPlaceholder
                | Self::KerasFlattenCStyle
        )
    }

    /// Single-output layers that name their incoming data slots in1, in2, …
    pub const fn has_numbered_data_inputs(self) -> bool {
        matches!(self, Self::Addition | Self::DepthConcatenation)
    }

    pub const fn recurrent_gate_count(self) -> Option<usize> {
        match self {
            Self::Lstm => Some(4),
            Self::Bilstm => Some(8),
            Self::Gru => Some(3),
            _ => None,
        }
    }

    pub const ALL: [Self; 35] = [
        Self::Input,
        Self::FeatureInput,
        Self::SequenceInput,
        Self::ImageInput,
        Self::FullyConnected,
        Self::Convolution1D,
        Self::Convolution2D,
        Self::GroupedConvolution2D,
        Self::OnnxFlatten,
        Self::OnnxElementwiseAffine,
        Self::OnnxPlaceholder,
        Self::KerasFlattenCStyle,
        Self::MaxPooling2D,
        Self::AveragePooling2D,
        Self::Addition,
        Self::DepthConcatenation,
        Self::Lstm,
        Self::Bilstm,
        Self::Gru,
        Self::LayerNormalization,
        Self::GlobalAveragePooling1D,
        Self::Relu,
        Self::Elu,
        Self::Dropout,
        Self::Softmax,
        Self::ClassificationOutput,
        Self::RegressionOutput,
        Self::Gelu,
        Self::BatchNormalization,
        Self::Flatten,
        Self::Prelu,
        Self::WordEmbedding,
        Self::PositionEmbedding,
        Self::SelfAttention,
        Self::Indexing1D,
    ];

    pub const fn class(self) -> StaticClassIdentity {
        match self {
            Self::Input => INPUT_LAYER_CLASS,
            Self::FeatureInput => FEATURE_INPUT_LAYER_CLASS,
            Self::SequenceInput => SEQUENCE_INPUT_LAYER_CLASS,
            Self::ImageInput => IMAGE_INPUT_LAYER_CLASS,
            Self::FullyConnected => FULLY_CONNECTED_LAYER_CLASS,
            Self::Convolution1D => CONVOLUTION_1D_LAYER_CLASS,
            Self::Convolution2D => runmat_types::standard::CONVOLUTION_2D_LAYER_CLASS,
            Self::GroupedConvolution2D => {
                runmat_types::standard::GROUPED_CONVOLUTION_2D_LAYER_CLASS
            }
            Self::OnnxFlatten => runmat_types::standard::ONNX_FLATTEN_LAYER_CLASS,
            Self::OnnxElementwiseAffine => {
                runmat_types::standard::ONNX_ELEMENTWISE_AFFINE_LAYER_CLASS
            }
            Self::OnnxPlaceholder => runmat_types::standard::ONNX_PLACEHOLDER_LAYER_CLASS,
            Self::KerasFlattenCStyle => runmat_types::standard::KERAS_FLATTEN_C_STYLE_LAYER_CLASS,
            Self::MaxPooling2D => runmat_types::standard::MAX_POOLING_2D_LAYER_CLASS,
            Self::AveragePooling2D => runmat_types::standard::AVERAGE_POOLING_2D_LAYER_CLASS,
            Self::Addition => runmat_types::standard::ADDITION_LAYER_CLASS,
            Self::DepthConcatenation => runmat_types::standard::DEPTH_CONCATENATION_LAYER_CLASS,
            Self::Lstm => LSTM_LAYER_CLASS,
            Self::Bilstm => BILSTM_LAYER_CLASS,
            Self::Gru => GRU_LAYER_CLASS,
            Self::LayerNormalization => LAYER_NORMALIZATION_LAYER_CLASS,
            Self::GlobalAveragePooling1D => GLOBAL_AVERAGE_POOLING_1D_LAYER_CLASS,
            Self::Relu => RELU_LAYER_CLASS,
            Self::Elu => ELU_LAYER_CLASS,
            Self::Dropout => DROPOUT_LAYER_CLASS,
            Self::Softmax => SOFTMAX_LAYER_CLASS,
            Self::ClassificationOutput => CLASSIFICATION_OUTPUT_LAYER_CLASS,
            Self::RegressionOutput => REGRESSION_OUTPUT_LAYER_CLASS,
            Self::Gelu => runmat_types::standard::GELU_LAYER_CLASS,
            Self::BatchNormalization => runmat_types::standard::BATCH_NORMALIZATION_LAYER_CLASS,
            Self::Flatten => runmat_types::standard::FLATTEN_LAYER_CLASS,
            Self::Prelu => runmat_types::standard::KERAS_PRELU_LAYER_CLASS,
            Self::WordEmbedding => runmat_types::standard::WORD_EMBEDDING_LAYER_CLASS,
            Self::PositionEmbedding => runmat_types::standard::POSITION_EMBEDDING_LAYER_CLASS,
            Self::SelfAttention => runmat_types::standard::SELF_ATTENTION_LAYER_CLASS,
            Self::Indexing1D => runmat_types::standard::INDEXING_1D_LAYER_CLASS,
        }
    }

    pub fn from_identity(identity: &ClassIdentity) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| identity.is(kind.class()))
    }

    pub fn from_constructor(name: &str) -> Option<Self> {
        match name {
            "inputLayer" => Some(Self::Input),
            "featureInputLayer" => Some(Self::FeatureInput),
            "sequenceInputLayer" => Some(Self::SequenceInput),
            "imageInputLayer" => Some(Self::ImageInput),
            "fullyConnectedLayer" => Some(Self::FullyConnected),
            "convolution1dLayer" => Some(Self::Convolution1D),
            "convolution2dLayer" => Some(Self::Convolution2D),
            "maxPooling2dLayer" => Some(Self::MaxPooling2D),
            "additionLayer" => Some(Self::Addition),
            "batchNormalizationLayer" => Some(Self::BatchNormalization),
            "flattenLayer" => Some(Self::Flatten),
            "lstmLayer" => Some(Self::Lstm),
            "bilstmLayer" => Some(Self::Bilstm),
            "gruLayer" => Some(Self::Gru),
            "layerNormalizationLayer" => Some(Self::LayerNormalization),
            "globalAveragePooling1dLayer" => Some(Self::GlobalAveragePooling1D),
            "reluLayer" => Some(Self::Relu),
            "eluLayer" => Some(Self::Elu),
            "dropoutLayer" => Some(Self::Dropout),
            "softmaxLayer" => Some(Self::Softmax),
            "classificationLayer" => Some(Self::ClassificationOutput),
            "regressionLayer" => Some(Self::RegressionOutput),
            _ => None,
        }
    }

    pub const fn required_sizes(self) -> usize {
        match self {
            Self::Input
            | Self::FeatureInput
            | Self::SequenceInput
            | Self::ImageInput
            | Self::FullyConnected
            | Self::Lstm
            | Self::Bilstm
            | Self::Gru => 1,
            Self::Convolution1D | Self::Convolution2D => 2,
            Self::MaxPooling2D | Self::Addition => 1,
            _ => 0,
        }
    }
}
