use crate::*;

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Reduce one matrix", paragraphs: &[
        "Use `H = hess(A)` to reduce a square matrix to upper Hessenberg form. Elements below the first subdiagonal are zero. For symmetric or Hermitian input, `H` is tridiagonal.",
        "Use `[P,H] = hess(A)` when you also need the unitary transform. It satisfies `A = P*H*P'` and `P'*P = eye(size(A))`.",
    ] },
    BuiltinDocumentationSection { heading: "Reduce a matrix pair", paragraphs: &[
        "Use `[AA,BB,Q,Z] = hess(A,B)` for square matrices of the same size. `AA` is upper Hessenberg and `BB` is upper triangular. The unitary transforms satisfy `Q*A*Z = AA` and `Q*B*Z = BB`, including when `B` is singular.",
        "Requesting fewer outputs returns the leading factors in the same order: `AA = hess(A,B)`, `[AA,BB] = hess(A,B)` and `[AA,BB,Q] = hess(A,B)`.",
    ] },
    BuiltinDocumentationSection { heading: "Supported inputs", paragraphs: &[
        "`A` and `B` are square `single` or `double` matrices, real or complex, full or sparse. The results are `single` if either input is `single`, and `double` otherwise. Integer, logical and character inputs are rejected with `RunMat:hess:InvalidInput`.",
        "Sparse inputs are reduced through their dense values, and every factor is a full matrix: Hessenberg factors and unitary transforms are dense in general.",
        "An empty 0-by-0 input returns empty factors of the same class.",
        "The reduction runs on the CPU. `hess` does not accept `gpuArray` inputs; gather them first.",
        "Coefficients must be finite. NaN or Inf in `A` or `B` raises `RunMat:hess:Numerical`, as does a requested factor that cannot be represented as finite values in the result class. No prefix of the outputs is published when the call fails.",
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
        BuiltinDocumentationLink { label: "MathWorks R2026a hess reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/hess.html") },
    ], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Hessenberg implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/factor/qz/hess.rs") }],
        verification: &[
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Ordinary and pencil reconstruction fixtures", location: "builtins::math::linalg::factor::qz::tests" },
            BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Managed pencil quote and retained output retirement", location: "crates/runmat-runtime/src/builtins/math/linalg/factor/qz/tests.rs::hess_finite_admission_denies_before_backend_materialization" },
        ],
        notes: &["Reviewed against the MathWorks hess reference (www.mathworks.com/help/matlab/ref/hess.html): the three call forms and their identities. The page states no rule for sparse, mixed-class or nonfinite inputs; RunMat accepts sparse (the page's code-generation note excludes only sparse code generation), applies the single-precision rule for mixed classes, and rejects nonfinite coefficients."],
    }, introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};
