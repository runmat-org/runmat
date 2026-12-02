use super::DeepLearningLayerKind;

/// Constructor-defined structural properties, distinct from operational
/// name-value controls. Imported/restored objects use the same identity test.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeepLearningLayerStructuralProperty {
    Type,
    InputSize,
    InputFormat,
    OutputSize,
    FilterSize,
    NumFilters,
    NumGroups,
    NumChannelsPerGroup,
    NumFiltersPerGroup,
    HasBias,
    DenseBiasAfterDot,
    GroupedConvolutionInputOrder,
    PaddingSize,
    PaddingMode,
    PoolSize,
    HasUnpoolingOutputs,
    WindowPolicy,
    AdditionAccumulator,
    NumHiddenUnits,
    Alpha,
    /// The imported Keras PReLU parameter before averaging.
    RawAlpha,
    Approximation,
    Dimension,
    NumWords,
    OovMode,
    MaxPosition,
    PositionDimension,
    PositionOffset,
    HasPaddingMaskInput,
    /// `Indexing1DLayer.Index`: "first" or "last".
    Index,
    HasScoresOutput,
    AttentionMask,
    AttentionDropoutProbability,
    NumHeads,
    NumQueryGroups,
    NumQueryChannels,
    NumKeyChannels,
    NumValueChannels,
    KeyState,
    ValueState,
    Probability,
    NumInputs,
    InputNames,
    NumOutputs,
    OutputNames,
}

impl DeepLearningLayerStructuralProperty {
    pub const ALL: &'static [Self] = &[
        Self::Type,
        Self::InputSize,
        Self::InputFormat,
        Self::OutputSize,
        Self::FilterSize,
        Self::NumFilters,
        Self::NumGroups,
        Self::NumChannelsPerGroup,
        Self::NumFiltersPerGroup,
        Self::HasBias,
        Self::DenseBiasAfterDot,
        Self::GroupedConvolutionInputOrder,
        Self::PaddingSize,
        Self::PaddingMode,
        Self::PoolSize,
        Self::HasUnpoolingOutputs,
        Self::WindowPolicy,
        Self::AdditionAccumulator,
        Self::NumHiddenUnits,
        Self::Alpha,
        Self::RawAlpha,
        Self::Approximation,
        Self::Dimension,
        Self::NumWords,
        Self::OovMode,
        Self::MaxPosition,
        Self::PositionDimension,
        Self::PositionOffset,
        Self::HasPaddingMaskInput,
        Self::Index,
        Self::HasScoresOutput,
        Self::AttentionMask,
        Self::AttentionDropoutProbability,
        Self::NumHeads,
        Self::NumQueryGroups,
        Self::NumQueryChannels,
        Self::NumKeyChannels,
        Self::NumValueChannels,
        Self::KeyState,
        Self::ValueState,
        Self::Probability,
        Self::NumInputs,
        Self::InputNames,
        Self::NumOutputs,
        Self::OutputNames,
    ];

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Type => "Type",
            Self::InputSize => "InputSize",
            Self::InputFormat => "InputFormat",
            Self::OutputSize => "OutputSize",
            Self::FilterSize => "FilterSize",
            Self::NumFilters => "NumFilters",
            Self::NumGroups => "NumGroups",
            Self::NumChannelsPerGroup => "NumChannelsPerGroup",
            Self::NumFiltersPerGroup => "NumFiltersPerGroup",
            Self::HasBias => "_HasBias",
            Self::DenseBiasAfterDot => "_BiasAfterDot",
            Self::GroupedConvolutionInputOrder => "_InputChannelOrder",
            Self::PaddingSize => "PaddingSize",
            Self::PaddingMode => "PaddingMode",
            Self::PoolSize => "PoolSize",
            Self::HasUnpoolingOutputs => "HasUnpoolingOutputs",
            Self::WindowPolicy => "_WindowPolicy",
            Self::AdditionAccumulator => "_AccumulatorPolicy",
            Self::NumHiddenUnits => "NumHiddenUnits",
            Self::Alpha => "Alpha",
            Self::RawAlpha => "RawAlpha",
            Self::Approximation => "Approximation",
            Self::Dimension => "Dimension",
            Self::NumWords => "NumWords",
            Self::OovMode => "OOVMode",
            Self::MaxPosition => "MaxPosition",
            Self::PositionDimension => "PositionDimension",
            Self::PositionOffset => "PositionOffset",
            Self::HasPaddingMaskInput => "HasPaddingMaskInput",
            Self::Index => "Index",
            Self::HasScoresOutput => "HasScoresOutput",
            Self::AttentionMask => "AttentionMask",
            Self::AttentionDropoutProbability => "DropoutProbability",
            Self::NumHeads => "NumHeads",
            Self::NumQueryGroups => "NumQueryGroups",
            Self::NumQueryChannels => "NumQueryChannels",
            Self::NumKeyChannels => "NumKeyChannels",
            Self::NumValueChannels => "NumValueChannels",
            Self::KeyState => "KeyState",
            Self::ValueState => "ValueState",
            Self::Probability => "Probability",
            Self::NumInputs => "NumInputs",
            Self::InputNames => "InputNames",
            Self::NumOutputs => "NumOutputs",
            Self::OutputNames => "OutputNames",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|property| property.canonical_name() == name)
    }

    pub const fn belongs_to(self, kind: DeepLearningLayerKind) -> bool {
        use DeepLearningLayerKind as K;
        match self {
            Self::Type => true,
            Self::InputSize => kind.is_input() || matches!(kind, K::SelfAttention),
            Self::InputFormat => matches!(kind, K::Input),
            Self::OutputSize => matches!(
                kind,
                K::FullyConnected | K::PositionEmbedding | K::SelfAttention
            ),
            Self::FilterSize => matches!(kind, K::Convolution1D) || kind.is_spatial_convolution(),
            Self::NumFilters => {
                matches!(kind, K::Convolution1D | K::Convolution2D)
            }
            Self::NumGroups
            | Self::NumChannelsPerGroup
            | Self::NumFiltersPerGroup
            | Self::GroupedConvolutionInputOrder => matches!(kind, K::GroupedConvolution2D),
            Self::HasBias => matches!(kind, K::FullyConnected) || kind.is_spatial_convolution(),
            Self::DenseBiasAfterDot => matches!(kind, K::FullyConnected),
            Self::PaddingSize | Self::PaddingMode => {
                kind.is_spatial_convolution() || kind.is_spatial_pool()
            }
            Self::PoolSize | Self::WindowPolicy => kind.is_spatial_pool(),
            Self::AdditionAccumulator => matches!(kind, K::Addition),
            Self::HasUnpoolingOutputs => matches!(kind, K::MaxPooling2D),
            Self::NumHiddenUnits => matches!(kind, K::Lstm | K::Bilstm | K::Gru),
            Self::Alpha => matches!(kind, K::Elu | K::Prelu),
            Self::RawAlpha => matches!(kind, K::Prelu),
            Self::Approximation => matches!(kind, K::Gelu),
            Self::Dimension | Self::NumWords | Self::OovMode => matches!(kind, K::WordEmbedding),
            Self::MaxPosition | Self::PositionDimension | Self::PositionOffset => {
                matches!(kind, K::PositionEmbedding)
            }
            Self::HasPaddingMaskInput => matches!(kind, K::SelfAttention | K::Indexing1D),
            Self::Index => matches!(kind, K::Indexing1D),
            Self::HasScoresOutput
            | Self::AttentionMask
            | Self::AttentionDropoutProbability
            | Self::NumHeads
            | Self::NumQueryGroups
            | Self::NumQueryChannels
            | Self::NumKeyChannels
            | Self::NumValueChannels
            | Self::KeyState
            | Self::ValueState => matches!(kind, K::SelfAttention),
            Self::Probability => matches!(kind, K::Dropout),
            Self::NumInputs | Self::InputNames | Self::NumOutputs | Self::OutputNames => {
                matches!(
                    kind,
                    K::Input
                        | K::ImageInput
                        | K::Dropout
                        | K::Gru
                        | K::Gelu
                        | K::Softmax
                        | K::BatchNormalization
                        | K::WordEmbedding
                        | K::PositionEmbedding
                        | K::SelfAttention
                        | K::Indexing1D
                ) || kind.is_spatial_convolution()
                    || kind.is_spatial_pool()
                    || kind.is_image_flatten()
                    || kind.has_numbered_data_inputs()
            }
        }
    }
}
