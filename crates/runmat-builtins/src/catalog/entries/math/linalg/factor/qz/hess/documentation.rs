use crate::*;

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Reduce one matrix", paragraphs: &[
        "Use `H = hess(A)` to reduce a square matrix to upper Hessenberg form. Elements below the first subdiagonal are zero. For symmetric or Hermitian input, `H` is tridiagonal.",
        "Use `[P,H] = hess(A)` when you also need the unitary transform. It satisfies `A = P*H*P'` and `P'*P = eye(size(A))`.",
    ] },
    BuiltinDocumentationSection { heading: "Reduce a matrix pair", paragraphs: &[
        "Use `[AA,BB,Q,Z] = hess(A,B)` for square matrices of the same size. `AA` is upper Hessenberg and `BB` is upper triangular. The unitary transforms satisfy `Q*A*Z = AA` and `Q*B*Z = BB`, including when `B` is singular.",
        "RunMat also accepts requests for the first one, two, or three factors of the pair, in the same order.",
    ] },
    BuiltinDocumentationSection { heading: "Supported inputs", paragraphs: &[
        "RunMat accepts dense, finite single- and double-precision matrices, either real or complex. All-single inputs produce single-precision results. If either matrix is double, the results are double.",
        "The reduction runs on the CPU. Convert sparse inputs to full storage or gather GPU inputs before calling `hess`.",
        "The call fails if a requested factor cannot be returned as finite values in the result precision. No prefix of the result is published when a requested factor fails.",
    ] },
];

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("hess"), slug: Some("hess"),
    summary: "Reduce a matrix or matrix pair to Hessenberg form.",
    description: "Ordinary similarity and generalized two-sided Hessenberg reductions with retained unitary transforms.",
    keywords: &["hess", "Hessenberg", "matrix pencil"], related: &["qz", "schur", "eig"],
    sections: SECTIONS,
    examples: &[BuiltinExample {
        id: "hessenberg-similarity", title: "Retain the similarity transform",
        program: "A=[1 2 3;4 5 6;7 8 10]; [P,H]=hess(A);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(norm(P*H*P'-A)<1e-8); assert(norm(P'*P-eye(3))<1e-8); assert(H(3,1)==0);" },
    }],
    example_exemption: None, faqs: &[], links: &[
        BuiltinDocumentationLink { label: "MathWorks R2026a hess reference", target: BuiltinDocumentationLinkTarget::External("https://jp.mathworks.com/help/matlab/ref/hess.html") },
    ], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Hessenberg implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/factor/qz/hess.rs") }],
        verification: &[
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Ordinary and pencil reconstruction fixtures", location: "builtins::math::linalg::factor::qz::tests" },
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Managed pencil quote and retained output retirement", location: "crates/runmat-runtime/src/builtins/math/linalg/factor/qz/tests.rs::hess_finite_admission_denies_before_backend_materialization" },
        ],
        notes: &["R2026a CPU sparse storage, mixed-class inputs, nonfinite coefficients and partial pencil output counts still need executable reference evidence."],
    }, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};
