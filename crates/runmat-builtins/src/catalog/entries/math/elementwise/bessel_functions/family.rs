//! The host, precision and placement contracts are shared with besselj.

use super::besselj::{integer_capabilities, ARGUMENT, ORDER, SCALE};
use super::{BesselFamily, BESSELJ_CATALOG_ENTRY, BESSELJ_DESCRIPTOR};
use crate::{
    BuiltinCatalogEntry, BuiltinCatalogIdentity, BuiltinCatalogProvenance,
    BuiltinContractDeclaration, BuiltinDescriptor, BuiltinDocumentation,
    BuiltinDocumentationEvidence, BuiltinDocumentationFaq, BuiltinDocumentationLink,
    BuiltinDocumentationLinkTarget, BuiltinDocumentationSection, BuiltinErrorDescriptor,
    BuiltinEvidenceKind, BuiltinEvidenceReference, BuiltinExample, BuiltinExampleCompatibility,
    BuiltinExampleFixture, BuiltinExampleHarness, BuiltinExampleRequirements,
    BuiltinExampleVerification, BuiltinInferenceRule, BuiltinParamDescriptor,
    BuiltinSignatureDescriptor, MathInferenceRule,
};

const KIND: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "K",
    description: "Hankel function kind, 1 (default) or 2.",
    ..SCALE
};

macro_rules! signature {
    ($label:expr, $output:literal, $description:literal, $($input:expr),+) => {
        BuiltinSignatureDescriptor {
            label: $label,
            inputs: &[$($input),+],
            outputs: &[BuiltinParamDescriptor {
                name: $output,
                description: $description,
                ..ARGUMENT
            }],
        }
    };
}

macro_rules! errors {
    ($name:literal, $prefix:literal, $(($code:literal,$identifier:literal,$message:literal,$when:literal)),+ $(,)?) => {
        &[$(BuiltinErrorDescriptor {
            code: concat!("RM.", $prefix, ".", $code),
            identifier: Some(concat!("RunMat:", $name, ":", $identifier)),
            when: $when,
            message: concat!($name, ": ", $message),
        }),+]
    };
}

const fn example(
    id: &'static str,
    title: &'static str,
    program: &'static str,
    source: &'static str,
) -> BuiltinExample {
    BuiltinExample {
        id,
        title,
        program,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source },
    }
}

macro_rules! family {
    ($entry:ident, $variant:ident, $name:literal, $prefix:literal, $output:literal,
     $description:literal, $branch:literal, $scale:literal,
     $program:literal, $assert:literal, $scaled:literal, $check:literal,
     $signatures:expr) => {
        pub const $entry: BuiltinCatalogEntry = {
            const SCALING: BuiltinParamDescriptor = BuiltinParamDescriptor {
                description: $scale, ..SCALE
            };
            BuiltinCatalogEntry {
                identity: BuiltinCatalogIdentity { name: $name },
                provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
                contract: BuiltinContractDeclaration {
                    inference_rule: BuiltinInferenceRule::Math(MathInferenceRule::Bessel(BesselFamily::$variant)),
                    ..BESSELJ_CATALOG_ENTRY.contract
                },
                descriptor: &BuiltinDescriptor {
                    signatures: $signatures,
                    errors: errors!($name, $prefix,
                        ("INVALID_ARGUMENT","InvalidArgument","invalid argument","The number of arguments or a scalar option is invalid."),
                        ("INVALID_INPUT","InvalidInput","invalid input","The order or argument has an unsupported class or storage type."),
                        ("SIZE_MISMATCH","SizeMismatch","size mismatch","Nonscalar nu and Z have different dimensions."),
                        ("NUMERICAL","NumericalFailure","numerical failure","The backend reports invalid input, overflow, precision loss or nonconvergence."),
                        ("INTERNAL","Internal","internal error","RunMat could not construct the result."),
                        ("TOO_MANY_OUTPUTS","TooManyOutputs","too many output arguments","The call requests more than one output."),
                    ),
                    ..BESSELJ_DESCRIPTOR
                },
                integer_capabilities: &integer_capabilities(concat!($name, " with fixed-width integer input")),
                documentation: BuiltinDocumentation {
                    title: Some($name), slug: Some($name),
                    summary: concat!("Evaluate the ", $description, "."),
                    description: concat!("Use \x60", $name, "(nu,Z)\x60 to compute the ", $description, " for real orders and real or complex arguments. ", $branch),
                    keywords: &[$name, "Bessel", "special function", "complex", "scaled", "AMOS"],
                    related: &["besselj", "abs", "real", "imag", "single", "double"],
                    sections: &[
                        BuiltinDocumentationSection {
                            heading: "Branch and scaling",
                            paragraphs: &[$branch, $scale, "RunMat evaluates the scaled form directly to avoid exponential growth or decay in intermediate results."],
                        },
                        BuiltinDocumentationSection {
                            heading: "Arrays and precision",
                            paragraphs: &[
                                "Use dense host arrays of class single or double. Supply a real order and a real or complex argument. A scalar expands to the shape of the other input. Two arrays must have matching dimensions.",
                                "The result has single precision when either nu or Z has single precision. Otherwise the result has double precision. The host implementation propagates NaNs and reports numerical errors for infinite inputs, overflow, complete loss of precision or failure to converge.",
                            ],
                        },
                    ],
                    examples: &[
                        example("unit-argument", "Evaluate an order-zero function", $program, $assert),
                        example("scaled-complex", "Check exponential scaling at a complex argument", $scaled, $check),
                    ],
                    faqs: &[
                        BuiltinDocumentationFaq { question: "Which branch does RunMat use?", answer: $branch },
                        BuiltinDocumentationFaq { question: "How do I scale the result?", answer: $scale },
                        BuiltinDocumentationFaq { question: "Can I supply a vector of orders?", answer: "Yes. Supply a scalar argument or one argument for each order in an array of the same shape." },
                    ],
                    links: &[
                        BuiltinDocumentationLink {
                            label: concat!("MathWorks ", $name),
                            target: BuiltinDocumentationLinkTarget::Source(concat!("https://www.mathworks.com/help/matlab/ref/", $name, ".html")),
                        },
                        BuiltinDocumentationLink {
                            label: "NIST Bessel computation",
                            target: BuiltinDocumentationLinkTarget::Source("https://dlmf.nist.gov/10.74"),
                        },
                    ],
                    evidence: BuiltinDocumentationEvidence {
                        implementation: &[BuiltinDocumentationLink {
                            label: concat!($name, " host runtime"),
                            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/elementwise/bessel_functions/besselj/execution.rs"),
                        }],
                        verification: &[BuiltinEvidenceReference {
                            kind: BuiltinEvidenceKind::UnitTest,
                            label: "Branch, precision, scaling, shape and argument checks",
                            location: "crates/runmat-runtime/src/builtins/math/elementwise/bessel_functions/besselj/family_tests.rs",
                        }],
                        notes: &["RunMat uses the host AMOS implementation for dense inputs."],
                    },
                    ..BESSELJ_CATALOG_ENTRY.documentation
                },
                ..BESSELJ_CATALOG_ENTRY
            }
        };
    };
}

macro_rules! ordinary {
    ($entry:ident, $variant:ident, $name:literal, $prefix:literal, $output:literal,
     $description:literal, $($detail:literal),+) => {
        family!($entry, $variant, $name, $prefix, $output, $description, $($detail),+,
            &[
                signature!(concat!($output, " = ", $name, "(nu,Z)"), $output, $description, ORDER, ARGUMENT),
                signature!(concat!($output, " = ", $name, "(nu,Z,scale)"), $output, $description, ORDER, ARGUMENT, SCALING),
            ]
        );
    };
}

ordinary!(
    BESSELI_CATALOG_ENTRY, I, "besseli", "BESSELI", "I",
    "modified Bessel function of the first kind",
    "Negative real arguments use the principal complex branch for noninteger orders.",
    "Use besseli(nu,Z,1) to multiply by exp(-abs(real(Z))). A scale of 0 returns the ordinary result.",
    "v = besseli(0,1)", "assert(abs(v - 1.266065877752008) < 1e-12);",
    "z = 1+2i; v = besseli(0,z,1)", "assert(abs(v - exp(-1)*besseli(0,z)) < 1e-12);"
);
ordinary!(
    BESSELK_CATALOG_ENTRY, K, "besselk", "BESSELK", "K",
    "modified Bessel function of the second kind",
    "Negative real arguments use the upper side of the branch cut. At zero the result is positive infinity.",
    "Use besselk(nu,Z,1) to multiply by exp(Z). A scale of 0 returns the ordinary result.",
    "v = besselk(0,1)", "assert(abs(v - 0.4210244382407083) < 1e-12);",
    "z = 1+2i; v = besselk(0,z,1)", "assert(abs(v - exp(z)*besselk(0,z)) < 1e-12);"
);
ordinary!(
    BESSELY_CATALOG_ENTRY, Y, "bessely", "BESSELY", "Y",
    "Bessel function of the second kind",
    "Negative real arguments use the upper side of the branch cut. For nonnegative orders the result at zero is negative infinity.",
    "Use bessely(nu,Z,1) to multiply by exp(-abs(imag(Z))). A scale of 0 returns the ordinary result.",
    "v = bessely(0,1)", "assert(abs(v - 0.088256964215677) < 1e-12);",
    "z = 1+2i; v = bessely(0,z,1)", "assert(abs(v - exp(-2)*bessely(0,z)) < 1e-12);"
);
family!(
    BESSELH_CATALOG_ENTRY, H, "besselh", "BESSELH", "H",
    "Hankel function",
    "besselh(nu,Z) selects the first kind, J + iY. Use besselh(nu,2,Z) for the second kind, J - iY.",
    "Use besselh(nu,K,Z,1) to multiply by exp(-iZ) for K = 1 or exp(iZ) for K = 2. A scale of 0 returns the ordinary result.",
    "v = besselh(0,1)", "assert(abs(v - (0.765197686557967+0.088256964215677i)) < 1e-12);",
    "z = 1+2i; v = besselh(0,2,z,1)", "assert(abs(v - exp(1i*z)*besselh(0,2,z)) < 1e-12);",
    &[
        signature!("H = besselh(nu,Z)", "H", "Hankel values", ORDER, ARGUMENT),
        signature!("H = besselh(nu,K,Z)", "H", "Hankel values", ORDER, KIND, ARGUMENT),
        signature!("H = besselh(nu,K,Z,scale)", "H", "Hankel values", ORDER, KIND, ARGUMENT, SCALING),
    ]
);
