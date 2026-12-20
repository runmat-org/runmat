use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("symamd"), slug: Some("symamd"),
    summary: "Order a square matrix to reduce fill during sparse factorization.",
    description: "Use p = symamd(A) to reorder both axes as A(p,p). Only the pattern below the diagonal affects the result.",
    keywords: &["symamd","sparse","permutation","Cholesky"], related: &["symrcm","chol"],
    sections: &[BuiltinDocumentationSection { heading: "Ordering controls", paragraphs: &[
        "For an n-by-n matrix, symamd(A,k) places vertices with more than k*n neighbors last. The default k is 0.5.",
        "The second output is a row of 20 statistics. The first two entries count excluded rows and columns. The third counts workspace compactions. Entries 4 through 7 report input ordering errors. RunMat validates sparse indices when it constructs the matrix.",
        "Ordering runs on the host and requires an unbounded workspace. Different orderings can produce the same fill."
    ]}],
    examples: &[BuiltinExample { id: "example-1", title: "Reorder a symmetric matrix", program: "A = sparse([4 1 1; 1 3 0; 1 0 2]);\n[p, stats] = symamd(A);\nB = A(p,p);", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(sort(p),1:3)); assert(isequal(size(B),[3 3])); assert(stats(4)==0);" } }],
    example_exemption: None, faqs: &[], links: &[], media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink { label: "Runtime implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/structure/symamd.rs") }],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Sparse ordering checks", location: "builtins::math::linalg::structure::symamd::tests" }],
        notes: &[],
    },
    introduced: None, status: Some(BuiltinDocumentationStatus::Partial),
};
