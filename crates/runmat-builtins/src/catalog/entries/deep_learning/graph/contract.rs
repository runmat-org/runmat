use crate::*;

const LAYERS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "layers",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A Layer vector or a network or graph to extract.",
}];
const NETWORK: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "networkOrLayers",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A layer graph, network, or Layer vector.",
}];
const GRAPH: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "graph",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Host layer-graph metadata object.",
}];
const ANALYSIS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "analysis",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Host network-analysis metadata object; no analyzer UI is opened.",
}];
const LAYER_GRAPH_SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "graph = layerGraph()",
        inputs: &[],
        outputs: &GRAPH,
    },
    BuiltinSignatureDescriptor {
        label: "graph = layerGraph(layers)",
        inputs: &LAYERS,
        outputs: &GRAPH,
    },
];
const ANALYZE_NETWORK_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "analysis = analyzeNetwork(networkOrLayers)",
    inputs: &NETWORK,
    outputs: &ANALYSIS,
}];

const REPLACE_INPUTS: [BuiltinParamDescriptor; 3] = [
    BuiltinParamDescriptor {
        name: "lgraph",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Layer graph that holds the layer to replace.",
    },
    BuiltinParamDescriptor {
        name: "layerName",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Name of the layer to replace, as a character vector or string scalar.",
    },
    BuiltinParamDescriptor {
        name: "larray",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Replacement layer or Layer array, connected in order.",
    },
];
const ASSEMBLE_INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "layers",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Layer array (connected in order) or LayerGraph whose learnable parameters are set.",
}];
const ASSEMBLED: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "assembledNet",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "SeriesNetwork for a Layer array, DAGNetwork for a LayerGraph.",
}];
const FIND_PLACEHOLDER_INPUTS: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "importedLayers",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Layer array, LayerGraph or dlnetwork returned by an importer.",
}];
const FIND_PLACEHOLDER_OUTPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "placeholderLayers",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "The placeholder layers; a 0-by-1 Layer array when there are none.",
    },
    BuiltinParamDescriptor {
        name: "indices",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Column vector of the placeholder layers' indices in the Layers property.",
    },
];
const FIND_PLACEHOLDER_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "[placeholderLayers,indices] = findPlaceholderLayers(importedLayers)",
    inputs: &FIND_PLACEHOLDER_INPUTS,
    outputs: &FIND_PLACEHOLDER_OUTPUTS,
}];
const ASSEMBLE_NETWORK_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "assembledNet = assembleNetwork(layers)",
    inputs: &ASSEMBLE_INPUTS,
    outputs: &ASSEMBLED,
}];
const REPLACE_LAYER_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "newgraph = replaceLayer(lgraph,layerName,larray)",
    inputs: &REPLACE_INPUTS,
    outputs: &GRAPH,
}];

const ADD_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "lgraph",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Layer graph or dlnetwork to add the layers to.",
    },
    BuiltinParamDescriptor {
        name: "larray",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Layer or Layer array, connected to each other in order.",
    },
];
const ADD_LAYERS_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "newgraph = addLayers(lgraph,larray)",
    inputs: &ADD_INPUTS,
    outputs: &GRAPH,
}];
const CONNECT_INPUTS: [BuiltinParamDescriptor; 3] = [
    BuiltinParamDescriptor {
        name: "lgraph",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Layer graph or dlnetwork to connect.",
    },
    BuiltinParamDescriptor {
        name: "s",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Source layer name, or layerName/outputName.",
    },
    BuiltinParamDescriptor {
        name: "d",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Destination layer name, or layerName/inputName.",
    },
];
const CONNECT_LAYERS_SIGNATURES: [BuiltinSignatureDescriptor; 1] = [BuiltinSignatureDescriptor {
    label: "newgraph = connectLayers(lgraph,s,d)",
    inputs: &CONNECT_INPUTS,
    outputs: &GRAPH,
}];
const INITIALIZE_INPUTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "net",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "dlnetwork to initialize.",
    },
    BuiltinParamDescriptor {
        name: "X1,...,XN",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Example dlarray inputs, one per network input.",
    },
];
const INITIALIZE_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "netUpdated",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Initialized dlnetwork.",
}];
const INITIALIZE_SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "netUpdated = initialize(net)",
        inputs: &INITIALIZE_INPUTS_NET,
        outputs: &INITIALIZE_OUTPUT,
    },
    BuiltinSignatureDescriptor {
        label: "netUpdated = initialize(net,X1,...,XN)",
        inputs: &INITIALIZE_INPUTS,
        outputs: &INITIALIZE_OUTPUT,
    },
];
const INITIALIZE_INPUTS_NET: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "net",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "dlnetwork to initialize.",
}];
pub const INITIALIZE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &INITIALIZE_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GRAPH_ERRORS,
};
pub const ADD_LAYERS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &ADD_LAYERS_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GRAPH_ERRORS,
};
pub const CONNECT_LAYERS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &CONNECT_LAYERS_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GRAPH_ERRORS,
};

pub const GRAPH_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.DEEP_LEARNING.INVALID_INPUT",
    identifier: Some("RunMat:deepLearning:InvalidInput"),
    when: "The input count, layer collection, graph metadata, or a contained layer is invalid, or more than one output is requested.",
    message: "deep learning builtin received invalid input",
};
const GRAPH_ERRORS: [BuiltinErrorDescriptor; 1] = [GRAPH_INVALID_INPUT];

pub const LAYER_GRAPH_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &LAYER_GRAPH_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GRAPH_ERRORS,
};
pub const REPLACE_LAYER_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &REPLACE_LAYER_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GRAPH_ERRORS,
};
pub const ASSEMBLE_NETWORK_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &ASSEMBLE_NETWORK_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GRAPH_ERRORS,
};
pub const FIND_PLACEHOLDER_LAYERS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &FIND_PLACEHOLDER_SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GRAPH_ERRORS,
};
pub const ANALYZE_NETWORK_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &ANALYZE_NETWORK_SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &GRAPH_ERRORS,
};
