use super::policy::DistributionKind;
use crate::*;
use runmat_types::*;
const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        arity: BuiltinParamArity::Required,
        ty: BuiltinParamType::NumericArray,
        default: None,
    }
}
const fn entry(
    name: &'static str,
    summary: &'static str,
    description: &'static str,
    descriptor: &'static BuiltinDescriptor,
    rule: IdentityInferenceRule,
    examples: &'static [BuiltinExample],
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        descriptor,
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: Some(&BuiltinIntegerAuditDescriptor {
            kind: BuiltinIntegerAuditKind::NotApplicable,
            canonical_builtin: None,
            notes: "Only real single and double inputs are supported.",
        }),
        contract: BuiltinContractDeclaration {
            inference_rule: BuiltinInferenceRule::Identity(rule),
            ..super::CHI2CDF_CATALOG_ENTRY.contract
        },
        documentation: BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some(name),
            slug: Some(name),
            summary,
            description,
            keywords: &["probability", "distribution"],
            related: &["chi2cdf", "icdf"],
            examples,
            evidence: BuiltinDocumentationEvidence {
                implementation: &[BuiltinDocumentationLink {
                    label: "Probability functions",
                    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/stats/summary/distributions/probabilities.rs"),
                }],
                verification: &[BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Probabilities and quantiles",
                    location: "builtins::stats::summary::distributions::tests::probability_boundaries_and_shapes",
                }],
                notes: &[],
            },
            status: Some(BuiltinDocumentationStatus::Partial),
            ..BuiltinDocumentation::EMPTY
        },
        ..super::CHI2CDF_CATALOG_ENTRY
    }
}
fn betainc(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    super::inference::infer(request, entry, DistributionKind::BetaIntegral)
}
const BETAINC: BuiltinCatalogEntry = entry(
    "betainc",
    "Evaluate the regularized incomplete beta function.",
    "Use x in [0,1] and nonnegative shape parameters. Choose lower or upper for the integration tail. Nonscalar inputs must have the same size.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "p = betainc(x,a,b,tail)",
            inputs: &[
                param("x", "Input in [0,1]."),
                param("a", "First shape parameter."),
                param("b", "Second shape parameter."),
                BuiltinParamDescriptor {
                    name: "tail",
                    description: "Tail selector.",
                    arity: BuiltinParamArity::Optional,
                    ty: BuiltinParamType::Any,
                    default: None,
                },
            ],
            outputs: &[param("p", "Evaluate the regularized incomplete beta function.")],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.BETAINC.INVALID_INPUT",
            identifier: Some("RunMat:betainc:InvalidArgument"),
            when: "Input type, size or argument count is invalid.",
            message: "Invalid betainc arguments.",
        }],
    },
    IdentityInferenceRule::new(betainc),
    &[BuiltinExample {
        id: "probability",
        title: "Check a known probability",
        program: "p = betainc(0.5,2,2);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(abs(p-0.5)<1e-12);" },
    }],
);
const BETAINCINV: BuiltinCatalogEntry = entry(
    "betaincinv",
    "Invert the regularized incomplete beta function.",
    "Supply probabilities in [0,1] and nonnegative shape parameters. The default lower tail returns x such that betainc(x,a,b) equals p. Use upper to invert a small upper-tail probability directly. Nonscalar inputs must have the same size.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "x = betaincinv(p,a,b,tail)",
            inputs: &[
                param("p", "Probability in [0,1]."),
                param("a", "First shape parameter."),
                param("b", "Second shape parameter."),
                BuiltinParamDescriptor {
                    name: "tail",
                    description: "Tail selector.",
                    arity: BuiltinParamArity::Optional,
                    ty: BuiltinParamType::StringScalar,
                    default: Some("lower"),
                },
            ],
            outputs: &[param("x", "Quantile in [0,1].")],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.BETAINCINV.INVALID_INPUT",
            identifier: Some("RunMat:betaincinv:InvalidArgument"),
            when: "Input type, size or argument count is invalid.",
            message: "Invalid betaincinv arguments.",
        }],
    },
    IdentityInferenceRule::new(betainc),
    &[BuiltinExample {
        id: "probability",
        title: "Invert a probability",
        program: "x = betaincinv(0.25,2,1);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(abs(x-0.5)<1e-12);" },
    }],
);
fn fcdf(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    super::inference::infer(request, entry, DistributionKind::FCdf)
}
const FCDF: BuiltinCatalogEntry = entry(
    "fcdf",
    "Evaluate the cumulative probability of the F distribution.",
    "Specify positive numerator and denominator degrees of freedom. Use upper for the survival probability. Nonscalar inputs must have the same size.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "p = fcdf(x,nu1,nu2,tail)",
            inputs: &[
                param("x", "Observation."),
                param("nu1", "Numerator degrees of freedom."),
                param("nu2", "Denominator degrees of freedom."),
                BuiltinParamDescriptor {
                    name: "tail",
                    description: "Tail selector.",
                    arity: BuiltinParamArity::Optional,
                    ty: BuiltinParamType::Any,
                    default: None,
                },
            ],
            outputs: &[param("p", "Evaluate the cumulative probability of the F distribution.")],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.FCDF.INVALID_INPUT",
            identifier: Some("RunMat:fcdf:InvalidArgument"),
            when: "Input type, size or argument count is invalid.",
            message: "Invalid fcdf arguments.",
        }],
    },
    IdentityInferenceRule::new(fcdf),
    &[BuiltinExample {
        id: "probability",
        title: "Check a known probability",
        program: "p = fcdf(1,4,4);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(abs(p-0.5)<1e-12);" },
    }],
);
fn chi2inv(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    super::inference::infer(request, entry, DistributionKind::ChiSquareInv)
}
const CHI2INV: BuiltinCatalogEntry = entry(
    "chi2inv",
    "Find a chi-square quantile.",
    "Specify probabilities in [0,1] and positive degrees of freedom. Nonscalar inputs must have the same size.",
    &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "x = chi2inv(p,nu)",
            inputs: &[param("p", "Probability."), param("nu", "Degrees of freedom.")],
            outputs: &[param("x", "Find a chi-square quantile.")],
        }],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.CHI2INV.INVALID_INPUT",
            identifier: Some("RunMat:chi2inv:InvalidArgument"),
            when: "Input type, size or argument count is invalid.",
            message: "Invalid chi2inv arguments.",
        }],
    },
    IdentityInferenceRule::new(chi2inv),
    &[BuiltinExample {
        id: "probability",
        title: "Check a known probability",
        program: "x = chi2inv(0.5,2);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source: "assert(abs(x-2*log(2))<1e-12);" },
    }],
);
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&BETAINC, &BETAINCINV, &FCDF, &CHI2INV];
