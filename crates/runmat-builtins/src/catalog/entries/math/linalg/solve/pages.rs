use crate::*;
const A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "Array of coefficient matrices.",
    ..super::INV_INPUTS[0]
};
const B: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "B",
    description: "Array of right hand sides.",
    ..A
};
const OP: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "transpA",
    description: "Use none, transpose or ctranspose.",
    ..A
};
const RESULTS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        description: "Pagewise result.",
        ..super::INV_OUTPUT[0]
    },
    BuiltinParamDescriptor {
        name: "RC",
        description: "Reciprocal condition estimates.",
        arity: BuiltinParamArity::Optional,
        ..super::INV_OUTPUT[0]
    },
];
pub(super) const PAGEINV: BuiltinCatalogEntry = super::entry::solve_entry(super::entry::SolveEntrySpec {
    name: "pageinv",
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),

    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("pageinv"),
        slug: Some("pageinv"),
        summary: "Invert each matrix page.",
        description: "Use pageinv(A) for square pages. The second output gives the reciprocal condition estimate for each page.",

        keywords: &["pageinv", "matrix"],
        related: &["pagemtimes", "rcond"],
        sections: &[BuiltinDocumentationSection {
            heading: "Input",
            paragraphs: &["The first two dimensions specify the rows and columns of a matrix. Later dimensions select pages."],
        }],

        examples: &[BuiltinExample {
            id: "pages",
            title: "Invert each matrix page.",
            program: "A = cat(3,eye(2),2*eye(2)); Y = pageinv(A)",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(norm(Y(:,:,2)-0.5*eye(2))<1e-12);",
            },
        }],

        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Page division",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/ops/pagemtimes/division.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Broadcasting and condition estimates",
                location: "crates/runmat-runtime/src/builtins/math/linalg/ops/pagemtimes.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "[X,RC] = pageinv(A)",
            inputs: &[A],
            outputs: &RESULTS,
        }],
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.PAGEINV.INVALID_INPUT",
            identifier: Some("RunMat:pageinv:InvalidInput"),
            when: "Unsupported data or dimensions.",
            message: "pageinv: invalid input",
        }],
    },
    inference: IdentityInferenceRule::new(super::inference::infer_pages),
    extensions: &[],
    integer_capabilities: &[],
    residency: BuiltinResidencyPolicy::GatherToHost,
    maturity: BuiltinContractMaturity::Incomplete,
});
pub(super) const PAGEMLDIVIDE: BuiltinCatalogEntry = super::entry::solve_entry(super::entry::SolveEntrySpec {
    name: "pagemldivide",
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),

    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("pagemldivide"),
        slug: Some("pagemldivide"),
        summary: "Solve linear systems page by page.",
        description: "Use pagemldivide(A,B) to solve A*X=B on each page. Singleton page dimensions expand to match.",

        keywords: &["pagemldivide", "matrix"],
        related: &["pagemtimes", "rcond"],
        sections: &[BuiltinDocumentationSection {
            heading: "Input",
            paragraphs: &["The first two dimensions specify the rows and columns of a matrix. Later dimensions select pages."],
        }],

        examples: &[BuiltinExample {
            id: "pages",
            title: "Solve linear systems page by page.",
            program: "A = cat(3,eye(2),2*eye(2)); Y = pagemldivide(A,[4;8])",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(norm(Y(:,:,2)-[2;4])<1e-12);",
            },
        }],

        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Page division",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/ops/pagemtimes/division.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Broadcasting and condition estimates",
                location: "crates/runmat-runtime/src/builtins/math/linalg/ops/pagemtimes.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[
            BuiltinSignatureDescriptor {
                label: "[X,RC] = pagemldivide(A,B)",
                inputs: &[A, B],
                outputs: &RESULTS,
            },
            BuiltinSignatureDescriptor {
                label: "[X,RC] = pagemldivide(A,transpA,B)",
                inputs: &[A, OP, B],
                outputs: &RESULTS,
            },
        ],
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.PAGEMLDIVIDE.INVALID_INPUT",
            identifier: Some("RunMat:pagemldivide:InvalidInput"),
            when: "Unsupported data or dimensions.",
            message: "pagemldivide: invalid input",
        }],
    },
    inference: IdentityInferenceRule::new(super::inference::infer_pages),
    extensions: &[],
    integer_capabilities: &[],
    residency: BuiltinResidencyPolicy::GatherToHost,
    maturity: BuiltinContractMaturity::Incomplete,
});
