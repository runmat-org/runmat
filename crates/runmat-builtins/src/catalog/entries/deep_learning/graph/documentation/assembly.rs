//! Network assembly from a layer graph: assembleNetwork,
//! findPlaceholderLayers and initialize.

use super::SOURCE;
use crate::*;

pub(in crate::catalog::entries::deep_learning::graph) const ASSEMBLE_NETWORK: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("assembleNetwork"),
    slug: Some("assembleNetwork"),
    summary: "Assemble a prediction-ready network from layers whose learnable parameters are set.",
    description: "`assembledNet = assembleNetwork(layers)` returns a network ready for prediction without training. A Layer array, connected in order, gives a SeriesNetwork; a LayerGraph gives a DAGNetwork. Every learnable parameter (for example `Weights`, `Bias`, `InputWeights`, `RecurrentWeights`) must already be set, and a classification output layer must have its `Classes` set.",
    keywords: &["assembleNetwork", "deep learning", "SeriesNetwork", "DAGNetwork", "pretrained layers"],
    related: &["layerGraph", "replaceLayer", "importONNXLayers", "importKerasLayers", "classify", "predict"],
    sections: &[
        BuiltinDocumentationSection { heading: "Requirements", paragraphs: &[
            "assembleNetwork does not initialize or train parameters. It fails and names the layer and property when a learnable parameter is empty, and when a classification output layer still has `Classes` set to `\"auto\"`.",
            "A network can have at most one sequence input layer. Pass a LayerGraph, not a network object; use `layerGraph(net)` to edit an existing network first.",
            "Layers without a name are named `layer_1`, `layer_2`, and so on. MATLAB names them by layer type (for example `sequenceinput` and `classoutput`); name layers explicitly when the network's InputNames and OutputNames matter.",
        ] },
    ],
    examples: &[
        BuiltinExample { id: "assemble-lstm", title: "Assemble network from layers", program: "numChannels = 3;\nnumHiddenUnits = 100;\nnumClasses = 10;\nlayers = [\n    sequenceInputLayer(numChannels)\n    lstmLayer(numHiddenUnits,OutputMode=\"last\")\n    fullyConnectedLayer(numClasses)\n    softmaxLayer\n    classificationLayer];\nlayers(2).InputWeights = rand(4*numHiddenUnits,numChannels);\nlayers(2).RecurrentWeights = rand(4*numHiddenUnits,numHiddenUnits);\nlayers(2).Bias = rand(4*numHiddenUnits,1);\nlayers(3).Weights = rand(numClasses,numHiddenUnits);\nlayers(3).Bias = rand(numClasses,1);\nclassNames = string(1:10);\nlayers(5).Classes = classNames;\nnet = \
            assembleNetwork(layers);\ndisp(class(net))", display_output: Some("SeriesNetwork"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isa(net, 'SeriesNetwork')); assert(numel(net.Layers) == 5);" } },
    ],
    example_exemption: None,
    faqs: &[
        BuiltinDocumentationFaq { question: "What happens if a weight is missing?", answer: "assembleNetwork fails with the layer name and the empty property, for example `layer 'fc' has an empty Weights property`." },
    ],
    links: &[SOURCE, BuiltinDocumentationLink { label: "layerGraph", target: BuiltinDocumentationLinkTarget::Builtin("layerGraph") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "assembleNetwork doc example", location: "crates/runmat-vm/tests/support/deep_learning_doc_examples.rs" }],
        notes: &["R2026a assembleNetwork: Layer array to SeriesNetwork, LayerGraph to DAGNetwork (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/assemblenetwork.html)."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(in crate::catalog::entries::deep_learning::graph) const FIND_PLACEHOLDER_LAYERS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("findPlaceholderLayers"),
    slug: Some("findPlaceholderLayers"),
    summary: "Find the placeholder layers of an imported network.",
    description: "`placeholderLayers = findPlaceholderLayers(importedLayers)` returns the placeholder layers in a Layer array, LayerGraph or dlnetwork that an importer returned. `[placeholderLayers,indices] = findPlaceholderLayers(importedLayers)` also returns their indices in the Layers property. importONNXLayers creates a placeholder layer for an output whose data format it cannot determine, and warns when it does.",
    keywords: &["findPlaceholderLayers", "deep learning", "ONNX", "placeholder layer", "import"],
    related: &["importONNXLayers", "replaceLayer", "assembleNetwork"],
    sections: &[
        BuiltinDocumentationSection { heading: "Replacing placeholder layers", paragraphs: &[
            "A placeholder layer (class `nnet.onnx.layer.PlaceholderLayer`, Type `PLACEHOLDER LAYER`) keeps the layer name and the ONNX node it stands for in `ONNXNode`. Replace it with `replaceLayer` before you assemble or train the network; `assembleNetwork` refuses a network that still contains one.",
            "With no placeholder layers, the result is a 0-by-1 Layer array and the indices are a 0-by-1 vector.",
        ] },
    ],
    examples: &[
        BuiltinExample { id: "find-placeholders-lstm", title: "Find and replace a placeholder output layer", program: "lgraph = importONNXLayers(\"lstmNet.onnx\");\n[placeholderLayers, indices] = findPlaceholderLayers(lgraph);\noutputLayer = classificationLayer('Name','OutputLayer_softmax1001');\nlgraph = replaceLayer(lgraph,'OutputLayer_softmax1001',outputLayer);\ndisp(indices)", display_output: Some("     6"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(indices == 6); assert(isempty(findPlaceholderLayers(lgraph)));" } },
    ],
    example_exemption: None,
    faqs: &[
        BuiltinDocumentationFaq { question: "Why does importONNXLayers create a placeholder output layer?", answer: "The output format of a sequence model is unknown unless you pass `OutputDataFormats` (for example `\"BC\"`) or `OutputLayerType` (for example `\"classification\"`). With either option the importer creates the output layer and no placeholder." },
    ],
    links: &[SOURCE, BuiltinDocumentationLink { label: "importONNXLayers", target: BuiltinDocumentationLinkTarget::Builtin("importONNXLayers") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "importONNXLayers placeholder doc example", location: "crates/runmat-vm/tests/support/deep_learning_doc_examples.rs" }],
        notes: &["R2026a findPlaceholderLayers and importONNXLayers \"Import ONNX Model as Layer Graph with Placeholder Layers\" (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/importonnxlayers.html)."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(in crate::catalog::entries::deep_learning::graph) const INITIALIZE: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("initialize"),
    slug: Some("initialize"),
    summary: "Initialize the learnable parameters and state of a dlnetwork.",
    description: "`netUpdated = initialize(net)` sets every unset learnable parameter and state value of an uninitialized dlnetwork, using the sizes of its input layers and each layer's initializers. `initialize(net,X1,...,XN)` takes the sizes from example dlarray inputs, one per network input. Set values are kept. An initialized network is returned unchanged.",
    keywords: &["initialize", "deep learning", "dlnetwork", "learnables", "custom training loop"],
    related: &["dlnetwork", "addLayers", "connectLayers"],
    sections: &[BuiltinDocumentationSection { heading: "Connected networks", paragraphs: &[
        "`addLayers` and `connectLayers` return an uninitialized dlnetwork, which can be disconnected while you edit it. `initialize` requires every layer input to be connected and fails with the unconnected port otherwise.",
    ]}],
    examples: &[
        BuiltinExample { id: "initialize-edited-network", title: "Initialize an edited network", program: "net = dlnetwork([featureInputLayer(3,Name=\"in\"); fullyConnectedLayer(4,Name=\"fc\")]);\nnet = addLayers(net,reluLayer(Name=\"act\"));\nnet = connectLayers(net,\"fc\",\"act\");\nfprintf('%d\\n', net.Initialized);\nnet = initialize(net);\nfprintf('%d\\n', net.Initialized);", display_output: Some("0\n1"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(net.Initialized && isequal(size(net.Layers(2).Weights), [4 3]));" } },
    ],
    example_exemption: None,
    faqs: &[],
    links: &[SOURCE, BuiltinDocumentationLink { label: "dlnetwork", target: BuiltinDocumentationLinkTarget::Builtin("dlnetwork") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "dlnetwork edits and initialize", location: "crates/runmat-vm/tests/deep_learning_builtins.rs" }],
        notes: &["R2026a initialize (https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlnetwork.initialize.html)."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
