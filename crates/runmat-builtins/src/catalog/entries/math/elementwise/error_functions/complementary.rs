use super::super::support::{provider_unary_numeric_catalog_entry, UnaryNumericCatalogSpec};
use super::erf::{ERF_DESCRIPTOR, ERF_INTEGER_CAPABILITIES};
use crate::*;

macro_rules! complementary {
    ($entry:ident,$name:literal,$id:literal,$rule:ident,$summary:literal,$detail:literal,$example:literal,$assert:literal) => {
        pub const $entry: BuiltinCatalogEntry = {
            const SIGNATURE: &str = concat!("Y = ", $name, "(X)");
            const ERRORS: &[BuiltinErrorDescriptor] = &[
                BuiltinErrorDescriptor {
                    code: concat!("RM.", $id, ".INVALID_ARGUMENT"),
                    identifier: Some(concat!("RunMat:", $name, ":InvalidArgument")),
                    when: ERF_DESCRIPTOR.errors[0].when,
                    message: concat!($name, ": invalid argument"),
                },
                BuiltinErrorDescriptor {
                    code: concat!("RM.", $id, ".INVALID_INPUT"),
                    identifier: Some(concat!("RunMat:", $name, ":InvalidInput")),
                    when: ERF_DESCRIPTOR.errors[1].when,
                    message: concat!($name, ": invalid input"),
                },
                BuiltinErrorDescriptor {
                    code: concat!("RM.", $id, ".INTERNAL"),
                    identifier: Some(concat!("RunMat:", $name, ":Internal")),
                    when: ERF_DESCRIPTOR.errors[2].when,
                    message: concat!($name, ": internal error"),
                },
                BuiltinErrorDescriptor {
                    code: concat!("RM.", $id, ".TOO_MANY_OUTPUTS"),
                    identifier: Some(concat!("RunMat:", $name, ":TooManyOutputs")),
                    when: ERF_DESCRIPTOR.errors[3].when,
                    message: concat!($name, ": too many output arguments"),
                },
            ];
            const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
                signatures: &[BuiltinSignatureDescriptor {
                    label: SIGNATURE,
                    inputs: ERF_DESCRIPTOR.signatures[0].inputs,
                    outputs: &[BuiltinParamDescriptor {
                        description: $summary,
                        ..ERF_DESCRIPTOR.signatures[0].outputs[0]
                    }],
                }],
                errors: ERRORS,
                ..ERF_DESCRIPTOR
            };
            const DOC: BuiltinDocumentation = BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $detail,
                related: &["erf","erfcinv"],
                keywords: &[$name,"complementary error function","Gaussian"],
                sections: &[BuiltinDocumentationSection {
                    heading: "Input and output",
                    paragraphs: &["Pass a dense real single or double array. The result retains its shape and precision. RunMat gathers GPU inputs to the host and returns results to the original provider."],
                }],
                examples: &[BuiltinExample {
                    id: "tail",
                    title: "Evaluate a positive tail",
                    program: $example,
                    display_output: None,
                    compatibility: BuiltinExampleCompatibility::Matlab,
                    harness: BuiltinExampleHarness::Portable,
                    fixture: BuiltinExampleFixture::None,
                    requirements: BuiltinExampleRequirements::NONE,
                    verification: BuiltinExampleVerification::Assertions { source: $assert },
                }],
                evidence: BuiltinDocumentationEvidence {
                    implementation: &[BuiltinDocumentationLink {
                        label: "Error functions",
                        target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/elementwise/error_functions/erf.rs"),
                    }],
                    verification: &[BuiltinEvidenceReference {
                        kind: BuiltinEvidenceKind::UnitTest,
                        label: "Tail values and limits",
                        location: "crates/runmat-runtime/src/builtins/math/elementwise/error_functions/erf.rs",
                    }],
                    notes: &[],
                },
                ..BuiltinDocumentation::EMPTY
            };
            const INTEGER: &[BuiltinIntegerCapabilityDescriptor] = &[BuiltinIntegerCapabilityDescriptor {
                form: concat!("Y = ", $name, "(X) with fixed-width integer X"),
                ..ERF_INTEGER_CAPABILITIES[0]
            }];
            provider_unary_numeric_catalog_entry(UnaryNumericCatalogSpec {
                provenance: BuiltinCatalogProvenance::new(file!(),module_path!()),
                identity: BuiltinCatalogIdentity {name:$name},
                documentation: DOC,
                descriptor: &DESCRIPTOR,
                inference_rule: BuiltinInferenceRule::Math(MathInferenceRule::ErrorFunction(ErrorFunctionInferenceRule::$rule)),
                bindings: &crate::REQUIRED_DEFAULT_BINDING,
                extensions: &[],
                integer_capabilities: INTEGER,
                integer_audit: None,
                fusion: BuiltinFusionPolicy::Never,
            })
        };
    };
}

complementary!(
    ERFC_CATALOG_ENTRY, "erfc", "ERFC", Complementary,
    "Evaluate the complementary error function element by element.",
    "Use `erfc(X)` to compute `1 - erf(X)` accurately when erf rounds to one. At negative and positive infinity the limits are two and zero.",
    "Y = erfc(8)",
    "assert(abs(Y / 1.1224297172982927e-29 - 1) < 1e-12);"
);
complementary!(
    ERFCX_CATALOG_ENTRY, "erfcx", "ERFCX", ScaledComplementary,
    "Evaluate the scaled complementary error function element by element.",
    "Use `erfcx(X)` to compute `exp(X.^2).*erfc(X)` even when the individual factors overflow and underflow for large positive X. Large negative inputs can overflow to Inf.",
    "Y = erfcx(30)",
    "assert(abs(Y - 0.01879588886141675) < 1e-14);"
);
