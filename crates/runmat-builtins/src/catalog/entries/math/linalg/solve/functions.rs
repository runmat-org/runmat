use crate::*;
pub(super) const EXPM: BuiltinCatalogEntry = super::entry::solve_entry(super::entry::SolveEntrySpec {
    name: "expm",
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),

    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("expm"),
        slug: Some("expm"),
        summary: "Compute the matrix exponential.",
        description: "For a square matrix A, expm(A) evaluates the matrix exponential using scaling and squaring.",

        keywords: &["expm", "matrix"],
        related: &["svd", "schur"],
        sections: &[BuiltinDocumentationSection {
            heading: "Input",
            paragraphs: &["Use a finite dense single or double matrix. RunMat gathers resident inputs before computing the result."],
        }],

        examples: &[BuiltinExample {
            id: "matrix",
            title: "Compute the matrix exponential.",
            program: "X = expm([0 2;0 0])",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(norm(X-[1 2;0 1])<1e-12);",
            },
        }],

        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Matrix functions",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/factor/schur/functions.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Matrix identities",
                location: "crates/runmat-runtime/src/builtins/math/linalg/factor/schur/tests.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "X = expm(A)",
            inputs: &super::INV_INPUTS,
            outputs: &[BuiltinParamDescriptor {
                description: "Compute the matrix exponential.",
                ..super::INV_OUTPUT[0]
            }],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.EXPM.INVALID_INPUT",
            identifier: Some("RunMat:expm:InvalidInput"),
            when: "Unsupported data or dimensions.",
            message: "expm: invalid input",
        }],
    },
    inference: IdentityInferenceRule::new(super::inference::infer_matrix_function),
    extensions: &[],
    integer_capabilities: &[],
    residency: BuiltinResidencyPolicy::GatherToHost,
    maturity: BuiltinContractMaturity::Incomplete,
});
pub(super) const SQRTM: BuiltinCatalogEntry = super::entry::solve_entry(super::entry::SolveEntrySpec {
    name: "sqrtm",
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),

    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("sqrtm"),
        slug: Some("sqrtm"),
        summary: "Compute a matrix square root.",
        description: "Use sqrtm(A) for a square matrix. Negative eigenvalues can give a complex result.",

        keywords: &["sqrtm", "matrix"],
        related: &["svd", "schur"],
        sections: &[BuiltinDocumentationSection {
            heading: "Input",
            paragraphs: &["Use a finite dense single or double matrix. RunMat gathers resident inputs before computing the result."],
        }],

        examples: &[BuiltinExample {
            id: "matrix",
            title: "Compute a matrix square root.",
            program: "A = diag([-4 9]); X = sqrtm(A)",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(norm(X*X-A)<1e-12);" },
        }],

        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Matrix functions",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/factor/schur/functions.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Matrix identities",
                location: "crates/runmat-runtime/src/builtins/math/linalg/factor/schur/tests.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "X = sqrtm(A)",
            inputs: &super::INV_INPUTS,
            outputs: &[BuiltinParamDescriptor {
                description: "Compute a matrix square root.",
                ..super::INV_OUTPUT[0]
            }],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.SQRTM.INVALID_INPUT",
            identifier: Some("RunMat:sqrtm:InvalidInput"),
            when: "Unsupported data or dimensions.",
            message: "sqrtm: invalid input",
        }],
    },
    inference: IdentityInferenceRule::new(super::inference::infer_matrix_function),
    extensions: &[],
    integer_capabilities: &[],
    residency: BuiltinResidencyPolicy::GatherToHost,
    maturity: BuiltinContractMaturity::Incomplete,
});
pub(super) const LOGM: BuiltinCatalogEntry = super::entry::solve_entry(super::entry::SolveEntrySpec {
    name: "logm",
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),

    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("logm"),
        slug: Some("logm"),
        summary: "Compute a matrix logarithm.",
        description: "Use logm(A) for a nonsingular square matrix. Negative eigenvalues can give a complex result.",

        keywords: &["logm", "matrix"],
        related: &["svd", "schur"],
        sections: &[BuiltinDocumentationSection {
            heading: "Input",
            paragraphs: &["Use a finite dense single or double matrix. RunMat gathers resident inputs before computing the result."],
        }],

        examples: &[BuiltinExample {
            id: "matrix",
            title: "Compute a matrix logarithm.",
            program: "A = diag([-4 9]); X = logm(A)",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(norm(expm(X)-A)<1e-12);" },
        }],

        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Matrix functions",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/factor/schur/functions.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Matrix identities",
                location: "crates/runmat-runtime/src/builtins/math/linalg/factor/schur/tests.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "X = logm(A)",
            inputs: &super::INV_INPUTS,
            outputs: &[BuiltinParamDescriptor {
                description: "Compute a matrix logarithm.",
                ..super::INV_OUTPUT[0]
            }],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.LOGM.INVALID_INPUT",
            identifier: Some("RunMat:logm:InvalidInput"),
            when: "Unsupported data or dimensions.",
            message: "logm: invalid input",
        }],
    },
    inference: IdentityInferenceRule::new(super::inference::infer_matrix_function),
    extensions: &[],
    integer_capabilities: &[],
    residency: BuiltinResidencyPolicy::GatherToHost,
    maturity: BuiltinContractMaturity::Incomplete,
});
pub(super) const ORTH: BuiltinCatalogEntry = super::entry::solve_entry(super::entry::SolveEntrySpec {
    name: "orth",
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),

    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("orth"),
        slug: Some("orth"),
        summary: "Find an orthonormal basis for the column space.",
        description: "Use orth(A,tol) to keep left singular vectors for singular values greater than tol.",

        keywords: &["orth", "matrix"],
        related: &["svd", "schur"],
        sections: &[BuiltinDocumentationSection {
            heading: "Input",
            paragraphs: &["Use a finite dense single or double matrix. RunMat gathers resident inputs before computing the result."],
        }],

        examples: &[BuiltinExample {
            id: "matrix",
            title: "Find an orthonormal basis for the column space.",
            program: "A = [1 2;2 4]; X = orth(A)",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(size(X,2)==1 && norm(X*X'*A-A)<1e-12);",
            },
        }],

        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Matrix functions",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/factor/schur/functions.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Matrix identities",
                location: "crates/runmat-runtime/src/builtins/math/linalg/factor/schur/tests.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "X = orth(A,tol)",
            inputs: &[
                BuiltinParamDescriptor {
                    description: "Input matrix.",
                    ..super::INV_INPUTS[0]
                },
                BuiltinParamDescriptor {
                    name: "tol",
                    ty: BuiltinParamType::Any,
                    arity: BuiltinParamArity::Optional,
                    default: None,
                    description: "Nonnegative singular value threshold.",
                },
            ],
            outputs: &[BuiltinParamDescriptor {
                description: "Find an orthonormal basis for the column space.",
                ..super::INV_OUTPUT[0]
            }],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.ORTH.INVALID_INPUT",
            identifier: Some("RunMat:orth:InvalidInput"),
            when: "Unsupported data or dimensions.",
            message: "orth: invalid input",
        }],
    },
    inference: IdentityInferenceRule::new(super::inference::infer_matrix_function),
    extensions: &[],
    integer_capabilities: &[],
    residency: BuiltinResidencyPolicy::GatherToHost,
    maturity: BuiltinContractMaturity::Incomplete,
});

pub(super) const NORMEST: BuiltinCatalogEntry = super::entry::solve_entry(super::entry::SolveEntrySpec {
    name: "normest",
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),

    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("normest"),
        slug: Some("normest"),
        summary: "Estimate the largest singular value by power iteration.",
        description: "Use normest(A,tol) to set a relative tolerance. The default is 1e-6. A second output gives the iteration count.",

        keywords: &["normest", "matrix"],
        related: &["svd", "schur"],
        sections: &[BuiltinDocumentationSection {
            heading: "Input",
            paragraphs: &["Use a finite dense or sparse single or double matrix. RunMat gathers resident inputs before computing the result."],
        }],

        examples: &[BuiltinExample {
            id: "matrix",
            title: "Estimate the largest singular value by power iteration.",
            program: "A = sparse(diag([3 4])); X = normest(A,1e-9)",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(abs(X-4)<1e-7);" },
        }],

        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Matrix functions",
                target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/linalg/solve/norm/estimate.rs"),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Matrix norm estimates",
                location: "crates/runmat-runtime/src/builtins/math/linalg/solve/norm.rs",
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "[X,iter] = normest(A,tol)",
            inputs: &[BuiltinParamDescriptor{description:"Dense or sparse matrix.",..super::INV_INPUTS[0]},BuiltinParamDescriptor{name:"tol",arity:BuiltinParamArity::Optional,description:"Positive relative tolerance.",..super::INV_INPUTS[0]}],
            outputs: &[BuiltinParamDescriptor {
                description: "Estimate the largest singular value by power iteration.",
                ..super::INV_OUTPUT[0]
            },BuiltinParamDescriptor{name:"iter",arity:BuiltinParamArity::Optional,description:"Power iterations performed.",..super::INV_OUTPUT[0]}],
        }],
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.NORMEST.INVALID_INPUT",
            identifier: Some("RunMat:normest:InvalidInput"),
            when: "Unsupported data or dimensions.",
            message: "normest: invalid input",
        }],
    },
    inference: IdentityInferenceRule::new(super::inference::infer_normest),
    extensions: &[],
    integer_capabilities: &[],
    residency: BuiltinResidencyPolicy::GatherToHost,
    maturity: BuiltinContractMaturity::Incomplete,
});
