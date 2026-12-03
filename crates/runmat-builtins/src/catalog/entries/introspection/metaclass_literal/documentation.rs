use crate::*;
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("metaclass_literal"),
    slug: Some("metaclass_literal"),
    summary: "Evaluate a `?ClassName` meta.class literal.",
    description: "Returns the meta.class value of the named class, as `?ClassName` does in MATLAB. A class that is registered, built in, or defined by a classdef file or @-folder on the path answers its meta.class value; any other name answers an empty 0x0 meta.class array. This helper is emitted for `?ClassName` by class lowering.",
    keywords: &[
        "classdef",
        "internal"
    ],
    sections: &[
        BuiltinDocumentationSection {
            heading: "Execution and resource boundary",
            paragraphs: &[
                "The canonical contextual binding retains its original BuiltinArguments for the complete call and scopes the selected RuntimeContext around the existing semantic helper. It accepts 1 inputs and at most one output. Text inputs preserve existing scalar string/one-row character conversion, including legacy scalar integer decimal, double and logical formatting. Integer arrays and provider values are not gathered.",
                "Construction and registry backing do not yet have an exact finite-resource certificate. Cancellation and revoked allocation authority are checked before text projection or registry/GC effects; managed finite-resource invocations are refused with RunMat:Placement:InsufficientResourceEvidence. There is no accelerator provider, implicit gather, distributed fallback, or fusion region."
            ]
        }
    ],
    example_exemption: Some("Hidden internal executable helper; `?ClassName` lowering and its runtime tests exercise this identity rather than presenting it as a public API."),
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink {
                label: "Runtime helper",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/introspection/metaclass_literal.rs")
            }
        ],
        verification: &[],
        notes: &[
            "First canonical documentation; no legacy reference JSON existed. Source-level contracts are not a compiled or finite-resource qualification receipt."
        ]
    },
    status: Some(BuiltinDocumentationStatus::Partial),
    ..BuiltinDocumentation::EMPTY
};
