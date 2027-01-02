use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain, ResidencyFact,
    StorageFact, ValueFact, ValueKindFact,
};

/// One dense floating-point argument and one optional result.
#[derive(Clone, Copy)]
pub struct AngleForm {
    pub entry: &'static BuiltinCatalogEntry,
    pub accepts_complex: bool,
}

impl AngleForm {
    pub fn accepts_input(self, input: &ValueFact) -> bool {
        if input.storage == StorageFact::Sparse {
            return false;
        }
        match &input.kind {
            ValueKindFact::Numeric(n) => {
                matches!(n.class, NumericClass::Single | NumericClass::Double)
                    && (self.accepts_complex || n.domain == NumericDomain::Real)
            }
            ValueKindFact::Unknown | ValueKindFact::Never => true,
            _ => false,
        }
    }

    fn infer(self, request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
        let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
        let mut diagnostics = Vec::new();
        if !entry
            .descriptor
            .accepts_input_count(request.arguments.len())
        {
            diagnostics.push(argument_error(
                "RM-ANGLE-ARITY",
                format!("{} requires one input", entry.identity.name),
                0,
            ));
        } else if let Some(input) = request.arguments.first() {
            output.shape = input.shape.clone();
            output.residency = ResidencyFact::Host;
            if !self.accepts_input(input) {
                diagnostics.push(argument_error(
                    entry.descriptor.errors[0].code,
                    if self.accepts_complex {
                        "Expected dense single or double input"
                    } else {
                        "Expected dense real single or double input"
                    },
                    0,
                ));
            } else if let ValueKindFact::Numeric(numeric) = &input.kind {
                output.kind = input.kind.clone();
                crate::catalog::inference::materialize_floating_class(
                    &mut output,
                    numeric.class,
                    false,
                );
            }
        }
        finish_fixed_outputs(entry, request, vec![output], diagnostics)
    }
}

macro_rules! angle {
    ($id:ident, $complex:literal, $name:literal, $keyword:literal,
     $task:literal, $domain:literal, $program:literal, $check:literal) => {
        impl AngleForm {
            pub const $id: Self = Self {
                entry: &$id,
                accepts_complex: $complex,
            };
        }
        pub(super) const $id: BuiltinCatalogEntry = {
            fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
                AngleForm::$id.infer(request, entry)
            }
            BuiltinCatalogEntry {
                provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
                identity: BuiltinCatalogIdentity { name: $name },
                descriptor: &BuiltinDescriptor {
                    signatures: &[BuiltinSignatureDescriptor {
                        label: concat!("Y = ", $name, "(X)"),
                        inputs: &[BuiltinParamDescriptor {
                            name: "X",
                            ty: BuiltinParamType::NumericArray,
                            arity: BuiltinParamArity::Required,
                            default: None,
                            description: $domain,
                        }],
                        outputs: &[BuiltinParamDescriptor {
                            name: "Y",
                            ty: BuiltinParamType::NumericArray,
                            arity: BuiltinParamArity::Required,
                            default: None,
                            description: $task,
                        }],
                    }],
                    output_mode: BuiltinOutputMode::Fixed,
                    completion_policy: BuiltinCompletionPolicy::Public,
                    errors: &[
                        BuiltinErrorDescriptor {
                            code: concat!("RM.", stringify!($id), ".INVALID_INPUT"),
                            identifier: Some(concat!("RunMat:", $name, ":InvalidInput")),
                            when: "Unsupported input class, storage or domain.",
                            message: $domain,
                        },
                        BuiltinErrorDescriptor {
                            code: concat!("RM.", stringify!($id), ".TOO_MANY_OUTPUTS"),
                            identifier: Some(concat!("RunMat:", $name, ":TooManyOutputs")),
                            when: "More than one output is requested.",
                            message: concat!($name, ": too many output arguments"),
                        },
                    ],
                },
                contract: BuiltinContractDeclaration {
                    inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
                    maturity: BuiltinContractMaturity::Complete,
                    ..super::DEG2RAD_CATALOG_ENTRY.contract
                },
                placement: BuiltinPlacementContract {
                    residency: BuiltinResidencyPolicy::GatherToHost,
                    fusion: BuiltinFusionPolicy::Boundary,
                    distributed: BuiltinDistributedPolicy::MaterializeArguments,
                    ..super::DEG2RAD_CATALOG_ENTRY.placement
                },
                documentation: BuiltinDocumentation {
                    authority: BuiltinDocumentationAuthority::Catalog,
                    title: Some($name),
                    slug: Some($name),
                    summary: $task,
                    description: $domain,
                    keywords: &[$name, $keyword],
                    related: &["sin", "cos"],
                    sections: &[BuiltinDocumentationSection {
                        heading: "Output",
                        paragraphs: &["The output preserves the shape and precision of the input. RunMat gathers resident angles before evaluation."],
                    }],
                    examples: &[BuiltinExample {
                        id: "angles",
                        title: $task,
                        program: $program,
                        display_output: None,
                        compatibility: BuiltinExampleCompatibility::Matlab,
                        harness: BuiltinExampleHarness::Portable,
                        fixture: BuiltinExampleFixture::None,
                        requirements: BuiltinExampleRequirements::NONE,
                        verification: BuiltinExampleVerification::Assertions {
                            source: $check,
                        },
                    }],
                    example_exemption: None,
                    faqs: &[],
                    links: &[],
                    media: &[],
                    evidence: BuiltinDocumentationEvidence {
                        implementation: &[BuiltinDocumentationLink {
                            label: "Angle functions",
                            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/angle_conversion/radians.rs"),
                        }],
                        verification: &[BuiltinEvidenceReference {
                            kind: BuiltinEvidenceKind::UnitTest,
                            label: "Angle functions",
                            location: "crates/runmat-runtime/src/builtins/math/trigonometry/angle_conversion/tests.rs",
                        }],
                        notes: &[],
                    },
                    introduced: None,
                    status: Some(BuiltinDocumentationStatus::Stable),
                },
                extensions: &[],
                integer_capabilities: &[],
                bindings: &REQUIRED_DEFAULT_BINDING,
                ..super::DEG2RAD_CATALOG_ENTRY
            }
        };
    };
}
angle!(
    COT,
    true,
    "cot",
    "radians",
    "Compute the cotangent of each angle in radians.",
    "Use dense real or complex single or double angles.",
    "y = cot(pi/4)",
    "assert(abs(y-1)<1e-12)"
);
angle!(
    CSC,
    true,
    "csc",
    "radians",
    "Compute the cosecant of each angle in radians.",
    "Use dense real or complex single or double angles.",
    "y = csc(pi/6)",
    "assert(abs(y-2)<1e-12)"
);
angle!(
    SEC, true,
    "sec",
    "radians",
    "Compute the secant of each angle in radians.",
    "For dense real or complex single or double angles, sec(X) returns 1./cos(X). A floating-point approximation to π/2 can give a large finite result.",
    "y = sec([0 pi/3 pi])",
    "assert(all(abs(y-[1 2 -1]) < 1e-12))"
);
angle!(
    SECH, true,
    "sech",
    "hyperbolic",
    "Compute the hyperbolic secant of each element.",
    "For dense real or complex single or double inputs, sech(X) returns 1./cosh(X). The result approaches zero as the magnitude of the real part grows.",
    "y = sech([-1 0 1])",
    "assert(y(2)==1 && y(1)==y(3) && abs(y(3)-1/cosh(1)) < 1e-12)"
);
angle!(
    COTH, true,
    "coth",
    "hyperbolic",
    "Compute the hyperbolic cotangent of each element.",
    "For dense real or complex single or double inputs, coth(X) returns 1./tanh(X). Positive and negative real infinity map to 1 and −1 respectively.",
    "y = coth([-Inf 1 Inf])",
    "assert(y(1)==-1 && y(3)==1 && abs(y(2)-1/tanh(1)) < 1e-12)"
);
angle!(
    COTD, true,
    "cotd",
    "degrees",
    "Compute the cotangent of each angle in degrees.",
    "Use dense real or complex single or double angles. For real input, cotd returns exactly zero at odd multiples of 90 degrees and infinity at multiples of 180 degrees.",
    "y = cotd([45 90 135 180])",
    "assert(all(abs(y(1:3)-[1 0 -1]) < 1e-12) && y(4)==-Inf)"
);
angle!(
    WRAP_PI,
    false,
    "wrapToPi",
    "radians",
    "Wrap angles to the closed interval from −π to π.",
    "Use dense real single or double angles in radians. Odd multiples of π retain their sign.",
    "y = wrapToPi([-3*pi 3*pi])",
    "assert(isequal(y,[-pi pi]))"
);
angle!(
    WRAP_TAU,
    false,
    "wrapTo2Pi",
    "radians",
    "Wrap angles to the closed interval from zero to 2π.",
    "Use dense real single or double angles in radians. Positive multiples of 2π map to 2π and negative multiples map to zero.",
    "y = wrapTo2Pi([-2*pi 2*pi])",
    "assert(isequal(y,[0 2*pi]))"
);
