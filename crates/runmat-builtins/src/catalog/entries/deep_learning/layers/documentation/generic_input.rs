use super::*;

const GEOMETRY: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Configured input size and format validation",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/input_spec.rs"),
};

pub(in crate::catalog::entries::deep_learning::layers) const INPUT: BuiltinDocumentation =
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("inputLayer"),
        slug: Some("inputLayer"),
        summary: "Specify the size and optional dimension labels of a network input.",
        description: "Use `inputLayer(inputSize, inputFormat)` to identify the input dimensions. Use `inputLayer(inputSize)` or pass empty text for unformatted data. Supply `Name=name` or `'Name', name` after either form to name the layer.",
        keywords: &["input layer", "dimension labels", "neural network"],
        related: &["dlnetwork", "dlarray", "forward", "predict", "trainnet"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Input size and format",
                paragraphs: &[
                    "`InputSize` is a read-only double row vector. Each extent is a positive integer or `NaN`. In a formatted input, use `NaN` for a variable batch or time extent.",
                    "You can supply single, double, or integer sizes. An integer extent must fit the host dimension range and be exactly representable in the stored double property.",
                    "`InputFormat` is a read-only character vector. Each dimension uses one label: spatial (`S`), channel (`C`), batch (`B`), time (`T`), or unspecified (`U`). Use each of `C`, `B`, and `T` at most once. With more than two dimensions, the rightmost `U` extent must exceed 1.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Layer names and ports",
                paragraphs: &[
                    "`Name` defaults to empty. The constructor and subsequent assignments store a character vector. When `dlnetwork` or `trainnet` builds a network from an unnamed input layer, it assigns a unique name to the network's copy. The original layer keeps its name.",
                    "`NumInputs` is 0 and `InputNames` is an empty cell array. `NumOutputs` is 1 and `OutputNames` is `{'out'}`. All four port properties are read-only.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Network execution",
                paragraphs: &[
                    "The layer validates the shape against the declared axes and passes the input through without normalizing it. Use a formatted `dlarray` to describe a different axis order. Subsequent layers must support the resulting format and data type, including unformatted or complex data.",
                    "Build a Layer vector with brackets and pass it to `dlnetwork`. A cell vector of supported layer objects also works as input. The network's `Layers` property is a column vector of layer objects. Saving a standalone heterogeneous Layer vector to MAT is not supported.",
                ],
            },
        ],
        examples: &[BuiltinExample {
            id: "configured-input",
            title: "Declare a variable batch size",
            program: "in = inputLayer([4 NaN], 'CB', Name=\"features\");\nin.InputFormat",
            display_output: Some("'CB'"),
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(strcmp(in.Name, 'features') && strcmp(in.InputFormat, 'CB')); assert(in.InputSize(1) == 4 && isnan(in.InputSize(2)) && in.NumInputs == 0);",
            },
        }],
        example_exemption: None,
        faqs: &[],
        links: &[SOURCE, GEOMETRY],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE, GEOMETRY],
            verification: &[
                BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Constructor, stored properties, network naming, and fresh-session MAT", location: "crates/runmat-vm/tests/deep_learning_builtins.rs" },
                BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Formatted and unformatted network execution", location: "crates/runmat-vm/tests/deep_learning_execution.rs" },
            ],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial),
    };
