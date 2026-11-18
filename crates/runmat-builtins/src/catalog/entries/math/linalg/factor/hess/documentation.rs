use crate::*;

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection { heading: "Ordinary and generalized reductions", paragraphs: &[
        "H=hess(A) returns an upper Hessenberg form. [P,H]=hess(A) also returns the unitary similarity transform, with A=P*H*P' and P'*P=eye(size(A)). Real inputs retain real storage; complex inputs retain complex storage.",
        "[AA,BB,Q,Z]=hess(A,B) reduces a same-order pair without inverting B. AA is upper Hessenberg and BB is upper triangular, with Q*A*Z=AA and Q*B*Z=BB. Singular B is admitted. Q is the adjoint of the backend's accumulated left unitary; P in the ordinary form is not adjointed.",
    ] },
    BuiltinDocumentationSection { heading: "Current support and verification boundary", paragraphs: &[
        "This implementation accepts finite dense square single and double matrices, including real or complex scalars and empty matrices. Single storage is preserved when every coefficient is single; mixed input precision uses double. Internal reduction uses double precision. Integer, logical, sparse, nonfinite and resident provider inputs report errors; no implicit gather occurs.",
        "The ordinary path uses the backend's Householder Hessenberg reduction. The pair path shares QZ's QR(B) and generalized Hessenberg stages and stops before Schur iteration. It currently retains QZ's four matrix buffers, eigenvalue-column storage and GEVD scratch even when fewer factors are requested.",
        "Both paths reserve host scratch and retained output capacity before numerical materialization. The existing owned CPU-work service retains scratch until the synchronous backend returns, including cancellation. Hosts without authority for synchronous work reject it through that service; this checkpoint adds no separate worker or provider path.",
        "The official current reference establishes the calling forms and transform identities. Retrieval of the R2026a reference failed. Exact R2026a sparse, nonfinite, mixed-precision, output-prefix and numeric-class behavior still requires a pinned oracle. These implementation restrictions are not claims about MATLAB's restrictions. Native/WASM builds, numerical execution and finite-resource qualification remain pending.",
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
        BuiltinDocumentationLink { label: "MathWorks hess reference (current)", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/hess.html") },
        BuiltinDocumentationLink { label: "R2026a reference (retrieval pending)", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/hess.html") },
    ], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Hessenberg implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/factor/qz/hess.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Ordinary and pencil reconstruction fixtures", location: "builtins::math::linalg::factor::qz::tests" }],
        notes: &["R2026a pin unavailable; source-only checkpoint with explicit remaining compatibility and qualification work."],
    }, introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};
