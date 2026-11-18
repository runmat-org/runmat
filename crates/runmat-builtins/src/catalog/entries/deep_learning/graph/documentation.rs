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
