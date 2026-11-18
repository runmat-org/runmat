use super::*;

const MASK: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Host dropout mask and adjoint",
    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/execution/host/dropout.rs"),
};

pub(in crate::catalog::entries::deep_learning::layers) const DROPOUT: BuiltinDocumentation =
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("dropoutLayer"),
        slug: Some("dropoutLayer"),
        summary: "Randomly zero and rescale elements during neural network training.",
        description: "Add `dropoutLayer` between other network layers. Use the default probability of 0.5 or pass a probability in [0, 1). Add `'Name', name` to either constructor form to identify the layer.",
        keywords: &["dropout", "regularization", "neural network"],
        related: &["dlnetwork", "forward", "predict", "trainnet", "dlgradient"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Properties",
                paragraphs: &[
                    "`Probability` is a finite real scalar. `Name` is stored as a character vector and defaults to empty; network construction assigns a name to an unnamed layer. `NumInputs` and `NumOutputs` are both 1. `InputNames` is {'in'} and `OutputNames` is {'out'}. The four port properties are read-only.",
                    "Dropout preserves the input's shape, dimension labels, and floating precision. It adds no learnable parameters or network state.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Building a layer vector",
                paragraphs: &[
                    "Use brackets to combine supported layer objects, for example `[inputLayer([2 NaN], 'CB'); dropoutLayer; softmaxLayer]`. Pass the resulting Layer vector to `dlnetwork`. Index a single element to recover its concrete layer and properties.",
                    "RunMat still exposes a cell vector in the network's Layers property. Standalone heterogeneous Layer vectors cannot yet be saved to MAT.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Training and prediction",
                paragraphs: &[
                    "Host `forward` and supported `trainnet` workflows draw a random decision for each element and scale retained elements by `1/(1-p)`. On the host, `forward` uses the same decision for both components of a complex element. Reverse mode reuses the recorded forward mask.",
                    "In RunMat, zero-probability dropout passes values through without advancing the random stream. An admitted empty input also consumes no random draws.",
                    "`predict` leaves the values unchanged and does not draw random numbers. For a resident complex input, a dropout-only prediction with unchanged output layout keeps the original provider allocation.",
                    "With explicit gpuArray data, `forward` can execute a dropout-only route with unchanged layout, on a provider with native mask kernels and GPU random generation. Use `gpurng` to control the GPU draws. Reverse mode reuses the resident mask for real data. Complex resident reverse, networks that combine nonzero GPU dropout with other numerical layers, and managed finite allocation routes are not yet supported.",
                ],
            },
        ],
        examples: &[BuiltinExample {
            id: "metadata",
            title: "Create and inspect a dropout layer",
            program: "drop = dropoutLayer(0.25, 'Name', 'drop');\ndrop.Probability",
            display_output: Some("0.25"),
            compatibility: BuiltinExampleCompatibility::RunMat,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(drop.Probability == 0.25 && strcmp(drop.Name, 'drop')); assert(strcmp(drop.InputNames{1}, 'in') && strcmp(drop.OutputNames{1}, 'out'));",
            },
        }],
        example_exemption: None,
        faqs: &[],
        links: &[SOURCE, MASK],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[SOURCE, MASK],
            verification: &[
                BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Constructor properties and fresh-session layer MAT round trip", location: "crates/runmat-vm/tests/deep_learning_builtins.rs" },
                BuiltinEvidenceReference { kind: BuiltinEvidenceKind::IntegrationTest, label: "Seeded forward, differentiation, and supervised training", location: "crates/runmat-vm/tests/deep_learning_execution.rs" },
                BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Exact resident complex prediction", location: "crates/runmat-runtime/src/builtins/deep_learning/model/predict/tests/complex.rs" },
                BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Resident dropout stream and reused masks", location: "crates/runmat-runtime/src/builtins/deep_learning/autodiff/gradient/resident/tests.rs" },
            ],
            notes: &["Fresh-session MAT coverage includes standalone dropout and supported input/dropout/dense networks. Device training through trainnet and backend and standalone example qualification are separate gates."],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial),
    };
