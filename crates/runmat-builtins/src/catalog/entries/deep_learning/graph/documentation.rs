use crate::*;

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Runtime graph implementation",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/graph.rs",
    ),
};

pub(super) const LAYER_GRAPH: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("layerGraph"),
    slug: Some("layerGraph"),
    summary: "Create or extract a graph of deep-learning layers.",
    description: "`layerGraph()` creates an empty graph. `layerGraph(layers)` connects the supplied layer vector in order. `layerGraph(net)` extracts the layers and connections from a supported SeriesNetwork, DAGNetwork, or dlnetwork.",
    keywords: &["layerGraph", "deep learning", "network graph", "layers"],
    related: &["analyzeNetwork", "dlnetwork", "featureInputLayer", "fullyConnectedLayer"],
    sections: &[
        BuiltinDocumentationSection { heading: "Stored graph", paragraphs: &[
            "Read the typed layer column in `Layers` and the `Source` and `Destination` columns in `Connections`. Extracting or copying a supported graph preserves its named connections, including branches and numbered merge inputs. The graph validates named ports and rejects duplicate destinations and cycles. Save and load the graph with MAT files to retain the typed column and connection rows.",
            "RunMat accepts a cell collection of supported layer objects and exposes their names in `LayerNames`. Use `dlnetwork(graph)` to initialize and predict with a supported single-input, single-result host branch graph. Managed host budgets are not supported for numbered graph inputs. Graph editing helpers, `assembleNetwork`, and the graph's `InputNames` and `OutputNames` properties remain unsupported.",
        ] },
        BuiltinDocumentationSection { heading: "Placement", paragraphs: &[
            "Graph construction is host metadata work. Direct resident numeric input is not a layer collection and rejects without provider access. Nested resident values in valid layer objects remain owned by those objects and are not downloaded. There is no graph GPU kernel or fusion route. The graph is a new value-backed object; construction can report invalid input but does not suspend.",
        ] },
    ],
    examples: &[
        BuiltinExample { id: "empty", title: "Create an empty graph", program: "g = layerGraph(); fprintf('%d\\n', numel(g.Layers));", display_output: Some("0"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(numel(g.Layers) == 0);" } },
        BuiltinExample { id: "layers", title: "Connect named layers", program: "layers = [featureInputLayer(4, 'Name', 'in'); fullyConnectedLayer(2, 'Name', 'fc')]; g = layerGraph(layers); fprintf('%d\\n', numel(g.Layers));", display_output: Some("2"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(numel(g.Layers) == 2); assert(height(g.Connections) == 1);" } },
    ],
    example_exemption: None,
    faqs: &[
        BuiltinDocumentationFaq { question: "Which input does the sequence connect on an Addition layer?", answer: "The incoming edge connects to `in1`. Other inputs remain unconnected." },
        BuiltinDocumentationFaq { question: "Does layerGraph execute on a GPU?", answer: "No. It constructs host metadata and does not submit a provider kernel." },
    ],
    links: &[SOURCE,
        BuiltinDocumentationLink { label: "analyzeNetwork", target: BuiltinDocumentationLinkTarget::Builtin("analyzeNetwork") },
        BuiltinDocumentationLink { label: "dlnetwork", target: BuiltinDocumentationLinkTarget::Builtin("dlnetwork") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Layer collection and graph construction", location: "crates/runmat-runtime/src/builtins/deep_learning/tests.rs" }],
        notes: &["The graph is a bounded metadata object, not a complete connection-editing or UI graph implementation. Native, browser, and provider behavior require integrated qualification."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const ASSEMBLE_NETWORK: BuiltinDocumentation = BuiltinDocumentation {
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
        BuiltinExample { id: "assemble-lstm", title: "Assemble network from layers", program: "numChannels = 3;\nnumHiddenUnits = 100;\nnumClasses = 10;\nlayers = [\n    sequenceInputLayer(numChannels)\n    lstmLayer(numHiddenUnits,OutputMode=\"last\")\n    fullyConnectedLayer(numClasses)\n    softmaxLayer\n    classificationLayer];\nlayers(2).InputWeights = rand(4*numHiddenUnits,numChannels);\nlayers(2).RecurrentWeights = rand(4*numHiddenUnits,numHiddenUnits);\nlayers(2).Bias = rand(4*numHiddenUnits,1);\nlayers(3).Weights = rand(numClasses,numHiddenUnits);\nlayers(3).Bias = rand(numClasses,1);\nclassNames = string(1:10);\nlayers(5).Classes = classNames;\nnet = assembleNetwork(layers);\ndisp(class(net))", display_output: Some("SeriesNetwork"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isa(net, 'SeriesNetwork')); assert(numel(net.Layers) == 5);" } },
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

pub(super) const FIND_PLACEHOLDER_LAYERS: BuiltinDocumentation = BuiltinDocumentation {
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

pub(super) const REPLACE_LAYER: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("replaceLayer"),
    slug: Some("replaceLayer"),
    summary: "Replace a layer of a layer graph and keep its connections.",
    description: "`newgraph = replaceLayer(lgraph,layerName,larray)` replaces the layer named `layerName` with the layers in `larray`. The first replacement layer receives the replaced layer's inputs, the layers in `larray` are connected in order, and the last one drives the replaced layer's outputs.",
    keywords: &["replaceLayer", "deep learning", "layer graph", "replace layer"],
    related: &["layerGraph", "importKerasLayers", "importONNXLayers"],
    sections: &[
        BuiltinDocumentationSection { heading: "Connections", paragraphs: &[
            "Connections into the replaced layer, including named input ports such as `concat/in2`, go to the same port of the first replacement layer. Connections out of it start from the last replacement layer. The replacement names must not repeat a name that remains in the graph.",
            "`ReconnectBy` is not supported yet; the replacement keeps the port names of the connections it inherits.",
        ] },
    ],
    examples: &[
        BuiltinExample { id: "replace-activation", title: "Replace an activation layer", program: "lgraph = layerGraph([featureInputLayer(3,Name=\"in\"); reluLayer(Name=\"act\"); fullyConnectedLayer(2,Name=\"fc\")]);\nlgraph = replaceLayer(lgraph,'act',eluLayer(Name=\"elu\"));\ndisp(lgraph.Layers(2).Name)", display_output: Some("elu"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isa(lgraph.Layers(2), 'nnet.cnn.layer.ELULayer')); assert(isequal(lgraph.Connections.Destination, [\"elu\"; \"fc\"]));" } },
    ],
    example_exemption: None,
    faqs: &[
        BuiltinDocumentationFaq { question: "Can the replacement have a different name?", answer: "Yes. Connections that named the replaced layer are rewritten to the replacement's name." },
    ],
    links: &[SOURCE, BuiltinDocumentationLink { label: "layerGraph", target: BuiltinDocumentationLinkTarget::Builtin("layerGraph") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "importKerasLayers PReLU doc example", location: "crates/runmat-vm/tests/support/deep_learning_doc_examples.rs" }],
        notes: &["R2026a replaceLayer for LayerGraph input. dlnetwork input and ReconnectBy are not supported yet."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const ADD_LAYERS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("addLayers"),
    slug: Some("addLayers"),
    summary: "Add layers to a layer graph or dlnetwork.",
    description: "`newgraph = addLayers(lgraph,larray)` adds the layers in `larray` to a LayerGraph or dlnetwork and connects them to each other in order. The added layers are not connected to the existing layers; use `connectLayers` to join them. A dlnetwork result is uninitialized.",
    keywords: &["addLayers", "deep learning", "layer graph", "dlnetwork", "branch"],
    related: &["connectLayers", "layerGraph", "replaceLayer", "dlnetwork"],
    sections: &[
        BuiltinDocumentationSection { heading: "Names", paragraphs: &[
            "Every added layer needs a name that differs from the other added layers and from the layers already in the graph.",
        ] },
    ],
    examples: &[
        BuiltinExample { id: "add-skip-branch", title: "Add a skip branch", program: "lgraph = layerGraph([imageInputLayer([4 4 1],Normalization=\"none\",Name=\"in\"); convolution2dLayer(3,2,Padding=\"same\",Name=\"conv\"); additionLayer(2,Name=\"add\")]);\nlgraph = addLayers(lgraph,convolution2dLayer(1,2,Name=\"skip\"));\nlgraph = connectLayers(lgraph,\"in\",\"skip\");\nlgraph = connectLayers(lgraph,\"skip\",\"add/in2\");\ndisp(height(lgraph.Connections))", display_output: Some("4"), compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(lgraph.Connections.Destination(end), \"add/in2\"));" } },
    ],
    example_exemption: None,
    faqs: &[],
    links: &[SOURCE, BuiltinDocumentationLink { label: "connectLayers", target: BuiltinDocumentationLinkTarget::Builtin("connectLayers") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "trainNetwork DAG with validation", location: "crates/runmat-vm/tests/deep_learning_builtins.rs" }],
        notes: &["R2026a addLayers for LayerGraph and dlnetwork input."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const CONNECT_LAYERS: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("connectLayers"),
    slug: Some("connectLayers"),
    summary: "Connect two layers of a layer graph or dlnetwork.",
    description: "`newgraph = connectLayers(lgraph,s,d)` connects the source `s` to the destination `d`. `s` is a layer name or `layerName/outputName`; `d` is a layer name or `layerName/inputName`, such as `add/in2` for the second input of an addition layer. A destination takes one connection. A dlnetwork result is uninitialized.",
    keywords: &["connectLayers", "deep learning", "layer graph", "dlnetwork", "connection"],
    related: &["addLayers", "layerGraph", "replaceLayer"],
    sections: &[],
    examples: &[],
    example_exemption: Some("The addLayers example connects a skip branch."),
    faqs: &[],
    links: &[SOURCE, BuiltinDocumentationLink { label: "addLayers", target: BuiltinDocumentationLinkTarget::Builtin("addLayers") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "trainNetwork DAG with validation", location: "crates/runmat-vm/tests/deep_learning_builtins.rs" }],
        notes: &["R2026a connectLayers for LayerGraph and dlnetwork input."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};

pub(super) const INITIALIZE: BuiltinDocumentation = BuiltinDocumentation {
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

pub(super) const ANALYZE_NETWORK: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("analyzeNetwork"),
    slug: Some("analyzeNetwork"),
    summary: "Report layer count and names without opening the network analyzer UI.",
    description: "`analyzeNetwork(networkOrLayers)` accepts a layer graph, network, or Layer vector. It returns a host `nnet.cnn.NetworkAnalysis` metadata object with `NumLayers`, `LayerNames`, and `Diagnostics`. It does not open a UI.",
    keywords: &["analyzeNetwork", "deep learning", "network analysis", "layer names"],
    related: &["layerGraph", "dlnetwork"],
    sections: &[
        BuiltinDocumentationSection { heading: "Analysis result", paragraphs: &[
            "The analysis object reports the number and names of the supplied layers. It checks stored graph connections without running tensor shape propagation or training. Missing layer names receive deterministic `layer_1`, `layer_2`, and subsequent names in the report.",
            "An internal output list of layer objects is also accepted as a layer collection. Numeric arrays are not layer collections.",
        ] },
        BuiltinDocumentationSection { heading: "Placement and current limits", paragraphs: &[
            "The operation reads host layer metadata and returns a new host object. Direct resident numeric input is invalid and rejects without provider access; nested resident properties not used by the analysis remain with their owning objects. There is no GPU analysis kernel, UI effect, or fusion route; the call can throw but does not suspend.",
        ] },
    ],
    examples: &[
        BuiltinExample { id: "one-layer", title: "Inspect one layer", program: "a = analyzeNetwork({reluLayer()}); fprintf('%d\\n', a.NumLayers);", display_output: Some("1"), compatibility: BuiltinExampleCompatibility::RunMat, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(a.NumLayers == 1); assert(numel(a.LayerNames) == 1);" } },
        BuiltinExample { id: "layer-collection", title: "Inspect a feature input and activation", program: "analysis = analyzeNetwork({featureInputLayer(4), reluLayer()}); disp(analysis.NumLayers);", display_output: Some("2"), compatibility: BuiltinExampleCompatibility::RunMat, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(analysis.NumLayers == 2); assert(numel(analysis.LayerNames) == 2);" } },
    ],
    example_exemption: None,
    faqs: &[
        BuiltinDocumentationFaq { question: "Does analyzeNetwork open an interactive analyzer?", answer: "No. This RunMat implementation returns a metadata object and does not open a UI." },
        BuiltinDocumentationFaq { question: "Does it validate tensor shapes through the network?", answer: "No. It reports layer count and names only." },
    ],
    links: &[SOURCE, BuiltinDocumentationLink { label: "layerGraph", target: BuiltinDocumentationLinkTarget::Builtin("layerGraph") }],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[SOURCE],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Network analysis metadata", location: "crates/runmat-runtime/src/builtins/deep_learning/tests.rs" }],
        notes: &["The returned metadata object intentionally differs from MATLAB's interactive analyzer. Native and browser execution still need integrated qualification."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
