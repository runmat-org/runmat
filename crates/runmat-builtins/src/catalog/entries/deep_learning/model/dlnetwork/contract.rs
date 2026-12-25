use crate::*;

const LAYERS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "layers",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "A Layer vector, supported scalar layer, cell vector, or layer-graph/network object.",
}];
const INITIALIZED_INPUTS: [BuiltinParamDescriptor; 3] = [
    BuiltinParamDescriptor {
        name: "layers",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description:
            "A Layer vector, supported scalar layer, cell vector, or layer-graph/network object.",
    },
    BuiltinParamDescriptor {
        name: super::DeepLearningNetworkOption::Initialize.name(),
        ty: BuiltinParamType::PropertyName,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "The Initialize name-value key.",
    },
    BuiltinParamDescriptor {
        name: "tf",
        ty: BuiltinParamType::PropertyValue,
        arity: BuiltinParamArity::Optional,
        default: Some("true"),
        description: "Whether to fill missing supported fully connected weights and bias.",
    },
];
const OUTPUT_NAME_INPUTS: [BuiltinParamDescriptor; 3] = [
    BuiltinParamDescriptor {
        name: "layers",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "A supported sequential layer collection.",
    },
    BuiltinParamDescriptor {
        name: super::DeepLearningNetworkOption::OutputNames.name(),
        ty: BuiltinParamType::PropertyName,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "The OutputNames name-value key.",
    },
    BuiltinParamDescriptor {
        name: "names",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description:
            "One or more supported output names, in the order that forward and predict return them.",
    },
];
const OUTPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "net",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Value-backed dlnetwork with a column Layer array and a derived Learnables table.",
}];
const EXAMPLE_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "layers",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "An admitted layer collection or graph beginning with an input layer.",
    },
    BuiltinParamDescriptor {
        name: "examples",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description:
            "One example dlarray per unconnected network input, followed by optional OutputNames.",
    },
];
pub(super) const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Initialize and OutputNames name-value pairs.",
};
const SIGNATURES: [BuiltinSignatureDescriptor; 7] = [
    BuiltinSignatureDescriptor {
        label: "net = dlnetwork()",
        inputs: &[],
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "net = dlnetwork(layers, Name=Value)",
        inputs: &[LAYERS[0], OPTIONS],
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "net = dlnetwork(layers)",
        inputs: &LAYERS,
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "net = dlnetwork(graph)",
        inputs: &LAYERS,
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "net = dlnetwork(layers, 'Initialize', tf)",
        inputs: &INITIALIZED_INPUTS,
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "net = dlnetwork(layers, 'OutputNames', names)",
        inputs: &OUTPUT_NAME_INPUTS,
        outputs: &OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "net = dlnetwork(layers, X1, ..., XN, OutputNames=names)",
        inputs: &EXAMPLE_INPUTS,
        outputs: &OUTPUTS,
    },
];

pub const DLNETWORK_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.INVALID_INPUT",
    identifier: Some("RunMat:deepLearning:InvalidInput"),
    when: "The layer collection, supported sequential topology, name-value options, initialization dimensions, or requested output count is invalid.",
    message: "dlnetwork received invalid layer or initialization metadata",
};
const ERRORS: [BuiltinErrorDescriptor; 1] = [DLNETWORK_INVALID_INPUT];
pub const DLNETWORK_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &ERRORS,
};
