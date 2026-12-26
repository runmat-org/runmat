use crate::*;
use runmat_types::*;

mod documentation;

const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "X",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Input data; output preserves its size and class.",
    },
    BuiltinParamDescriptor {
        name: "lower",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Lower bounds compatible with X; lower must not exceed upper.",
    },
    BuiltinParamDescriptor {
        name: "upper",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Upper bounds compatible with X; positive infinity removes upper clipping.",
    },
    BuiltinParamDescriptor {
        name: "NameValue",
        ty: BuiltinParamType::NameValuePairs,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Tabular DataVariables and ReplaceValues name-value pairs.",
    },
];
pub const CLIP_DESCRIPTOR:BuiltinDescriptor=BuiltinDescriptor{
    signatures:&[BuiltinSignatureDescriptor{label:"C = clip(X,lower,upper)",inputs:INPUTS,outputs:&[BuiltinParamDescriptor{name:"C",ty:BuiltinParamType::Any,arity:BuiltinParamArity::Required,default:None,description:"Class- and size-preserving clipped data."}]}],
    output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,
    errors:&[BuiltinErrorDescriptor{code:"RM.CLIP.INVALID_INPUT",identifier:Some("RunMat:clip:InvalidInput"),when:"Inputs, bounds, shape or output count are invalid, or a required unfinished domain form is requested.",message:"clip: invalid input or unsupported domain form"}],
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut output = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    if let ValueKindFact::Object(object) = &mut output.kind {
        // Selection changes stored components; tabular append can also change
        // variable schema. Keep class identity without stale property facts.
        object.properties.clear();
        object.properties_complete = false;
    }
    let mut contract = CallContract::fixed(vec![output.clone()]);
    contract.effects = entry.contract.effect_set();
    let mut result = infer_call(&contract, request);
    let error =
        |message, index| crate::catalog::inference::argument_error("RM.CLIP.INPUT", message, index);
    if request.arguments.len() < 3 || request.arguments.len() % 2 != 1 {
        result
            .diagnostics
            .push(error("expected X, lower and upper", 0));
    }
    for (index, input) in request.arguments.iter().take(3).enumerate() {
        let temporal = matches!(&input.kind, ValueKindFact::Object(object) if object.runtime_class.as_ref().is_none_or(|class| class == &standard::DATETIME.owned() || class == &standard::DURATION.owned() || class == &standard::CATEGORICAL.owned() || class == &standard::TABLE.owned() || class == &standard::TIMETABLE.owned()));
        let text_bound = index > 0
            && matches!(output.kind, ValueKindFact::Object(_))
            && matches!(
                input.kind,
                ValueKindFact::Character | ValueKindFact::String | ValueKindFact::Cell(_)
            );
        if !temporal
            && !text_bound
            && !matches!(
                input.kind,
                ValueKindFact::Unknown
                    | ValueKindFact::Logical
                    | ValueKindFact::Numeric(NumericFact {
                        domain: NumericDomain::Real,
                        ..
                    })
            )
        {
            result.diagnostics.push(error(
                "expected real numeric, logical, categorical, datetime, duration or tabular data",
                index,
            ));
        }
        if index > 0 && !matches!(output.kind, ValueKindFact::Object(_)) {
            if let Ok(shape) = broadcast_shape_checked(&output.shape, &input.shape) {
                if shape.element_count().is_some()
                    && output.shape.element_count().is_some()
                    && !shape.is_proven_equivalent(&output.shape)
                {
                    result
                        .diagnostics
                        .push(error("bounds must not expand the size of X", index));
                }
            } else {
                result
                    .diagnostics
                    .push(error("incompatible bound shape", index));
            }
        }
    }
    result
}
pub const CLIP_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),identity:BuiltinCatalogIdentity{name:"clip"},descriptor:&CLIP_DESCRIPTOR,
    documentation: documentation::DOCUMENTATION,
    contract:BuiltinContractDeclaration{maturity:BuiltinContractMaturity::Incomplete,inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..crate::TIMES_CATALOG_ENTRY.contract},
    placement:BuiltinPlacementContract{preparation:BuiltinOperandPreparation::RuntimeOwned,accelerator:BuiltinAcceleratorPolicy::Forbidden,residency:BuiltinResidencyPolicy::PreserveInputs,fusion:BuiltinFusionPolicy::Boundary,distributed:BuiltinDistributedPolicy::Unsupported,..crate::TIMES_CATALOG_ENTRY.placement},
    extensions:&[],integer_audit:None,
    integer_capabilities:&[BuiltinIntegerCapabilityDescriptor{form:"C = clip(X,lower,upper)",inputs:&[
        BuiltinIntegerInputCapability{name:"X",classes:&ALL_INTEGER_CLASSES,availability:BuiltinIntegerInputAvailability::Documented,scalar_double:BuiltinIntegerScalarDoubleRule::Allowed,notes:"Clipping preserves all native integer classes and exact 64-bit ordering."},
        BuiltinIntegerInputCapability{name:"lower",classes:&ALL_INTEGER_CLASSES,availability:BuiltinIntegerInputAvailability::Documented,scalar_double:BuiltinIntegerScalarDoubleRule::Allowed,notes:"Bounds are compared in authoritative native representation before selected values are converted to X's class."},
        BuiltinIntegerInputCapability{name:"upper",classes:&ALL_INTEGER_CLASSES,availability:BuiltinIntegerInputAvailability::Documented,scalar_double:BuiltinIntegerScalarDoubleRule::Allowed,notes:"Upper bounds use the same exact comparison and class-preserving selection contract."},
    ],computation_domain:BuiltinIntegerComputationDomain::ExactInteger,output_class:BuiltinIntegerOutputClassRule::PreserveInput,overflow:BuiltinIntegerOverflowRule::Saturate,backend:BuiltinIntegerBackendRule::HostOnly,overload:BuiltinIntegerOverloadKind::ElementwiseShapePreserving,notes:"Native integer selection never converts unchanged payloads through double. Chosen bounds use canonical rounding and saturating assignment conversion."}],
    ..crate::TIMES_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&CLIP_CATALOG_ENTRY];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clipping_inference_preserves_data_class_and_geometry_and_rejects_expansion() {
        let input = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Int64,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(2), Some(3)]),
            StorageFact::Dense,
        );
        let mut request = CallRequest {
            arguments: vec![
                input.clone(),
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
            ],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&request, &CLIP_CATALOG_ENTRY);
        assert!(result.diagnostics.is_empty());
        assert_eq!(result.outputs[0].kind, input.kind);
        assert_eq!(result.outputs[0].shape, input.shape);
        request.arguments[1].shape = ShapeFact::from(vec![Some(2), Some(3), Some(2)]);
        assert!(!infer(&request, &CLIP_CATALOG_ENTRY).diagnostics.is_empty());
        request.arguments[0] = ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                runtime_class: Some(standard::TABLE.owned()),
                class: None,
                properties: [(
                    "VariableNames".into(),
                    ValueFact::scalar(ValueKindFact::String),
                )]
                .into(),
                properties_complete: true,
                handle_semantics: Some(false),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        );
        let result = infer(&request, &CLIP_CATALOG_ENTRY);
        let ValueKindFact::Object(object) = &result.outputs[0].kind else {
            panic!("table class")
        };
        assert_eq!(object.runtime_class, Some(standard::TABLE.owned()));
        assert!(object.properties.is_empty());
        assert!(!object.properties_complete);
    }
}
