use crate::*;
use runmat_types::*;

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
        ty: BuiltinParamType::Any,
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
    documentation:BuiltinDocumentation{
        title:Some("clip"),slug:Some("clip"),summary:"Clip values to inclusive lower and upper bounds.",
        description:"`clip(X,lower,upper)` replaces values below the lower bound or above the upper bound and preserves the size and class of X. Missing input values stay unchanged. Bounds broadcast into the existing input geometry; they cannot expand the result.",
        keywords:&["clip","bounds","range","clipping"],related:&["min","max","isbetween","rescale"],
        sections:&[
            BuiltinDocumentationSection{heading:"Clip numeric and logical arrays",paragraphs:&["Real dense double, single, logical and all eight integer classes use borrowed native storage. Comparisons preserve wide integer ordering. Only selected bound values are converted to the input class, using the ordinary integer rounding and saturation rules. Negative and positive infinity remove lower and upper clipping respectively.","Every lower bound must compare less than or equal to its upper bound; missing bounds report an error. NaN input elements are preserved."]},
            BuiltinDocumentationSection{heading:"Clip datetime and duration arrays",paragraphs:&["Unzoned datetime and duration inputs clip their real floating components using bounds of the same temporal class. Scalar negative and positive infinity remove a clipping side. The result keeps the input shape, Format, class and retained object metadata. Missing NaT and duration components stay missing.","A nonempty TimeZone on any datetime operand is unavailable: the current datetime storage does not carry an absolute-instant/zone mapping, so its serial components cannot establish zoned comparisons. Finite numeric bounds and calendarDuration inputs are not accepted."]},
            BuiltinDocumentationSection{heading:"Clip ordinal categories",paragraphs:&["Categorical input must be ordinal. Categorical bounds must have the same categories in the same order. Text scalar, string-array and cell-array bounds identify existing input categories. Bounds outside the category dictionary report an error. The result retains its categories, order and protection metadata; undefined observations remain undefined.","Categorical clipping admits text-bound code storage before conversion and checks cancellation during dictionary lookup. Nonordinal categorical arrays do not define the ordering needed for clipping."]},
            BuiltinDocumentationSection{
                heading:"Choose table variables and keep original values",
                paragraphs:&[
                    "Table and timetable inputs accept DataVariables as names, numeric indices, logical vectors with omitted trailing false values, pattern objects, logical-scalar predicate functions, or vartype selectors. Variables outside the selection pass through unchanged. Each selected variable uses the same clipping rules as an independent array.",
                    "Use one-row tables with matching variable names for mixed-type bounds. When DataVariables is omitted, a subset of variables in the bound tables selects the operated variables. Two bound tables must identify the same set in this case. A timetable is not a valid bound container at the R2026a pin.",
                    "ReplaceValues defaults to true. Specify false or 0 to retain the original variables and append clipped variables named with the _clipped suffix. Name collisions receive numeric suffixes. Row names, timetable row times, Format and other retained table metadata are preserved; appended variables receive empty unit and description metadata."
                ]
            },
            BuiltinDocumentationSection{heading:"Run within allocation limits",paragraphs:&["Numeric, temporal and categorical host execution admits broadcast metadata and exact final output storage before selection. Tabular replacement borrows variable names and bound dictionaries and uses exact field replacement, including mixed-type one-row table bounds. Name, index, logical and vartype selections use an admitted bitmap. Predicate selections use exact argument slots and the existing selected-callable admission path. The scan checks cancellation and resource authority at bounded work intervals. An empty selection preserves the original table record and metadata without allocating a replacement record.","ReplaceValues=false also supports finite managed host execution. Only operated columns occupy its admitted append batch while the table owner constructs exact appended names, variable storage and metadata. Original columns, row names and timetable row times remain unchanged. Literal pattern selectors compare complete variable names without regex compilation and support finite execution. General regex selectors still require unrestricted workspace in the shared regex compiler and matcher. Sparse and provider-resident input routes are not available in this implementation."]},
        ],
        examples:&[BuiltinExample{id:"native-bounds",title:"Clip matrix columns",program:"X = [1 1; 3 3; 7 7]; C = clip(X,[2 4],6);",display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(C, [2 4;3 4;6 6])); assert(isequal(size(C),size(X)));"}}],
        example_exemption:None,faqs:&[],links:&[BuiltinDocumentationLink{label:"MathWorks R2026a clip reference",target:BuiltinDocumentationLinkTarget::Source("https://jp.mathworks.com/help/matlab/ref/clip.html")}],
        evidence:BuiltinDocumentationEvidence{implementation:&[BuiltinDocumentationLink{label:"Runtime host selection",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/elementwise/clip/numeric.rs")}],verification:&[BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Native clipping and managed ownership",location:"crates/runmat-runtime/src/builtins/math/elementwise/clip/tests.rs"},BuiltinEvidenceReference{kind:BuiltinEvidenceKind::UnitTest,label:"Tabular bound selection, callbacks and metadata",location:"crates/runmat-runtime/src/builtins/table/object/clip.rs"}],notes:&["General finite regex selection remains unfinished at the shared regex owner. The Japanese official reference is labeled R2026a and documents one-row table bounds; current English R2026b per-element/timetable bounds are not imported. NaN-bound, temporal, categorical text-bound, mixed-class and append-name collision edge cases require reference qualification."]},
        ..crate::TIMES_CATALOG_ENTRY.documentation
    },
    contract:BuiltinContractDeclaration{maturity:BuiltinContractMaturity::Incomplete,inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..crate::TIMES_CATALOG_ENTRY.contract},
    placement:BuiltinPlacementContract{preparation:BuiltinOperandPreparation::RuntimeOwned,accelerator:BuiltinAcceleratorPolicy::Forbidden,residency:BuiltinResidencyPolicy::Host,fusion:BuiltinFusionPolicy::Boundary,distributed:BuiltinDistributedPolicy::Unsupported,..crate::TIMES_CATALOG_ENTRY.placement},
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
