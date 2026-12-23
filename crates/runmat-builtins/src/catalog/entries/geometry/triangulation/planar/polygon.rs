use super::*;
use crate::catalog::inference::{argument_error, finish_fixed};
use runmat_types::{ObjectFact, StaticClassIdentity};
const POLYGON: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::Any,
    description: "Scalar polyshape.",
    arity: BuiltinParamArity::Required,
    default: None,
};
const ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.POLYSHAPE.INVALID",
    identifier: Some("RunMat:polyshape:InvalidArgument"),
    when: "Invalid vertices or crossing boundaries.",
    message: "Expected nonintersecting polygon boundaries.",
}];
const DOC: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("polyshape"),
    keywords: &["polygon", "vertices", "area"],
    examples: &[crate::BuiltinExample::checked(
        "Measure a right triangle",
        "p = polyshape([0 3 0],[0 0 4]);",
        "assert(area(p)==6);",
        crate::BuiltinExampleHarness::Native,
    )],

    summary: "Create a planar polygon from coordinate vectors or an N-by-2 matrix.",
    description: concat!(
        "Separate boundaries with NaN pairs. ",
        "Nested boundaries alternate between filled regions and holes. ",
        "Use area(p) to sum filled regions. Simplify crossing or touching boundaries before import."
    ),
    status: Some(BuiltinDocumentationStatus::Partial),
    ..BuiltinDocumentation::EMPTY
};
pub(super) const SHAPE: BuiltinCatalogEntry = {
    let mut e = entry(
        "polyshape",
        DOC,
        &BuiltinDescriptor {
            signatures: &[
                BuiltinSignatureDescriptor {
                    label: "p = polyshape()",
                    inputs: &[],
                    outputs: &[POLYGON],
                },
                BuiltinSignatureDescriptor {
                    label: "p = polyshape(P)",
                    inputs: &[numeric("P", "Two columns of coordinates.")],
                    outputs: &[POLYGON],
                },
                BuiltinSignatureDescriptor {
                    label: "p = polyshape(x,y)",
                    inputs: XY,
                    outputs: &[POLYGON],
                },
            ],
            errors: ERRORS,
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
        },
    );
    e.contract.inference_rule = BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer));
    e
};
pub(super) const AREA: BuiltinCatalogEntry = {
    let mut e = entry(
        "polyshape.area",
        BuiltinDocumentation {
            title: Some("area"),
            summary: "Calculate the filled area of a polyshape.",
            ..DOC
        },
        &BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: "a = area(p)",
                inputs: &[POLYGON],
                outputs: &[numeric("a", "Filled area.")],
            }],
            errors: ERRORS,
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
        },
    );
    e.contract.inference_rule = BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer));
    e
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let shape = entry.identity.name == "polyshape";
    let mut diagnostics = Vec::new();
    if (shape && request.arguments.len() > 2) || (!shape && request.arguments.len() != 1) {
        diagnostics.push(argument_error(
            "RM-POLYSHAPE-ARITY",
            "Supply vertices to polyshape or one polygon to area.",
            0,
        ));
    }
    let output = if shape {
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(StaticClassIdentity::new("polyshape").owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        )
    } else {
        ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }))
    };
    finish_fixed(entry, request, output, diagnostics)
}
