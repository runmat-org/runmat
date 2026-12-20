use super::*;
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use runmat_types::{
    broadcast_shape, CallInference, CallRequest, DynamicReason, NumericClass, NumericDomain,
    NumericFact, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 3 {
        diagnostics.push(argument_error(
            "RM-CART2SPH-ARITY",
            "cart2sph requires three coordinates",
            0,
        ));
    }
    output.shape = ShapeFact::from(vec![Some(1), Some(1)]);
    output.storage = StorageFact::Dense;
    output.residency = ResidencyFact::Host;
    let mut single = false;
    let mut known = true;
    for (i, a) in request.arguments.iter().enumerate() {
        output.shape = broadcast_shape(&output.shape, &a.shape).unwrap_or_else(|err| {
            diagnostics.push(err);
            ShapeFact::Unknown
        });
        match &a.kind {
            ValueKindFact::Numeric(n)
                if n.domain == NumericDomain::Real
                    && matches!(n.class, NumericClass::Single | NumericClass::Double)
                    && a.storage != StorageFact::Sparse =>
            {
                single |= n.class == NumericClass::Single
            }
            ValueKindFact::Unknown => known = false,
            _ => diagnostics.push(argument_error(
                "RM-CART2SPH-INPUT",
                "Expected dense real floating-point coordinates",
                i,
            )),
        }
    }
    if known {
        output.kind = ValueKindFact::Numeric(NumericFact {
            class: if single {
                NumericClass::Single
            } else {
                NumericClass::Double
            },
            domain: NumericDomain::Real,
        })
    }
    finish_fixed_outputs(entry, request, vec![output; 3], diagnostics)
}
pub(super) const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "cart2sph" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "[azimuth,elevation,r] = cart2sph(x,y,z)",
            inputs: &contract::OUTPUT_XYZ,
            outputs: &[
                BuiltinParamDescriptor {
                    name: "azimuth",
                    description: "Angle in the xy plane from the positive x axis.",
                    ..contract::OUTPUT_XYZ[0]
                },
                BuiltinParamDescriptor {
                    name: "elevation",
                    arity: BuiltinParamArity::Optional,
                    description: "Angle above the xy plane.",
                    ..contract::OUTPUT_XYZ[0]
                },
                BuiltinParamDescriptor {
                    name: "r",
                    arity: BuiltinParamArity::Optional,
                    description: "Distance from the origin.",
                    ..contract::OUTPUT_XYZ[0]
                },
            ],
        }],
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[BuiltinErrorDescriptor {
            code: "RM.CART2SPH.INVALID_INPUT",
            identifier: Some("RunMat:cart2sph:InvalidInput"),
            when: "Invalid input class or geometry.",
            message: "Expected compatible real floating-point coordinates.",
        }],
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        maturity: BuiltinContractMaturity::Incomplete,
        ..POL2CART_CATALOG_ENTRY.contract
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        residency: BuiltinResidencyPolicy::GatherToHost,
        ..POL2CART_CATALOG_ENTRY.placement
    },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("cart2sph"),
        slug: Some("cart2sph"),
        summary: "Convert Cartesian coordinates to azimuth, elevation and radius.",
        description:
            "Use three compatible dense real single or double arrays. Both angles are in radians.",
        keywords: &["cart2sph", "radians"],
        related: &["sin", "cos"],
        sections: &[BuiltinDocumentationSection {
            heading: "Output",
            paragraphs: &["RunMat gathers resident coordinates and expands singleton dimensions."],
        }],
        examples: &[BuiltinExample {
            id: "angles",
            title: "Convert Cartesian coordinates to azimuth, elevation and radius.",
            program: "[a,e,r] = cart2sph(0,1,1)",
            display_output: None,
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable,
            fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(abs(a-pi/2)<1e-12 && abs(e-pi/4)<1e-12 && abs(r-sqrt(2))<1e-12)",
            },
        }],
        example_exemption: None,
        faqs: &[],
        links: &[],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Angle functions",
                target: BuiltinDocumentationLinkTarget::Source(SOURCE),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Coordinate conversion",
                location: TEST,
            }],
            notes: &[],
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    },

    extensions: &[],
    integer_capabilities: &[],
    ..POL2CART_CATALOG_ENTRY
};
const SOURCE: &str="https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/trigonometry/pol2cart/host.rs";
const TEST: &str = "crates/runmat-runtime/src/builtins/math/trigonometry/pol2cart/tests.rs";
