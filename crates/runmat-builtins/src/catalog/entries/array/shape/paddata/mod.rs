use crate::*;
use runmat_types::*;

const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "A",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Array to grow without trimming existing elements.",
    },
    BuiltinParamDescriptor {
        name: "m",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Nonnegative integer target sizes.",
    },
    BuiltinParamDescriptor {
        name: "NameValue",
        ty: BuiltinParamType::NameValuePairs,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Dimension, FillValue, Pattern and Side controls.",
    },
];
pub const PADDATA_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "B = paddata(A,m,Name=Value)",
        inputs: INPUTS,
        outputs: &[BuiltinParamDescriptor {
            name: "B",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Padded array retaining the input array class.",
        }],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[BuiltinErrorDescriptor {
        code: "RM.PADDATA.INVALID_INPUT",
        identifier: Some("RunMat:paddata:InvalidInput"),
        when: "Controls are invalid or an unfinished input owner is requested.",
        message: "paddata: invalid input or unavailable domain form",
    }],
};
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut output = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    output.shape = ShapeFact::Unknown;
    output.alias = AliasFact::Unknown;
    output.view = ViewFact::Unknown;
    output.layout = LayoutFact::Unknown;
    output.contiguity = ContiguityFact::Unknown;
    if request.arguments.len() > 2 {
        if let ValueKindFact::Numeric(numeric) = &mut output.kind {
            if matches!(numeric.class, NumericClass::Single | NumericClass::Double) {
                numeric.domain = NumericDomain::Complex;
            }
        }
    }
    if output.storage == StorageFact::Scalar {
        output.storage = StorageFact::Dense;
    }
    if let ValueKindFact::Cell(cell) = &mut output.kind {
        cell.element = Box::new(ValueFact::unknown(DynamicReason::RuntimeValue));
        cell.elements.clear();
        cell.elements_complete = false;
    }
    if let ValueKindFact::Struct(structure) = &mut output.kind {
        for field in structure.fields.values_mut() {
            *field = ValueFact::unknown(DynamicReason::RuntimeValue);
        }
        structure.elements.clear();
        structure.elements_complete = false;
    }
    if let ValueKindFact::Object(object) = &mut output.kind {
        for name in [
            crate::DATETIME_SERIAL_PROPERTY,
            crate::DURATION_DAYS_PROPERTY,
            crate::CALENDAR_MONTHS_PROPERTY,
            crate::CALENDAR_DAYS_PROPERTY,
            "Codes",
            "Categories",
            "__table_variables",
            "__table_empty_height",
            "__table_properties",
            "Properties",
        ] {
            if let Some(value) = object.properties.get_mut(name) {
                *value = ValueFact::unknown(DynamicReason::RuntimeValue);
            }
        }
    }
    let mut diagnostics = Vec::new();
    if request.arguments.len() < 2 || !request.arguments.len().is_multiple_of(2) {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.PADDATA.ARITY",
            "expected A, m and complete name-value pairs",
            0,
        ));
    }
    crate::catalog::inference::finish_fixed(entry, request, output, diagnostics)
}
pub const PADDATA_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()), identity:BuiltinCatalogIdentity{name:"paddata"}, descriptor:&PADDATA_DESCRIPTOR,
    documentation:BuiltinDocumentation {
        title:Some("paddata"), slug:Some("paddata"), summary:"Grow data by padding selected dimensions.",
        description:"`paddata(A,m)` adds trailing elements until the selected dimensions reach their target sizes. Targets below the current size leave existing data unchanged.",
        keywords:&["padding","extend","array size"], related:&["reshape","repmat"],
        sections:&[
            BuiltinDocumentationSection { heading:"Choose dimensions and sides", paragraphs:&["A scalar target uses the first nonsingleton dimension, or dimension 1 for a scalar input. Pass a row or column vector of targets to select dimensions 1 through numel(m), or supply one target per explicit dimension. A target of 0 or 1 on an implicit trailing singleton axis leaves the result rank unchanged.","Side accepts trailing, leading or both. Both splits new elements evenly and places an odd extra element on the trailing side."] },
            BuiltinDocumentationSection { heading:"Choose padding values", paragraphs:&["Pattern accepts constant, edge, circular, flip or reflect. Flip repeats endpoints; reflect omits repeated endpoints. FillValue supplies a scalar instead and cannot be combined with Pattern. The default numeric fill is zero. Native integer, single and logical storage are retained. Floating complex input keeps both components; complex fill promotes floating real output to complex."] },
            BuiltinDocumentationSection { heading:"Pad text and cell arrays", paragraphs:&["Character padding operates on raw UTF-16 code units and uses a zero code unit by default. String padding adds missing strings, preserving empty strings and literal text separately. Cell padding adds 0-by-0 double arrays and copies whole cell contents without resizing them. All dimensions and patterns retain the original page layout.","Character FillValue uses the scalar char conversion rules. String FillValue currently accepts a string scalar or character row vector. Cell FillValue currently accepts a scalar cell and uses its contents for new cells. Other string and cell fill conversions remain unqualified."] },
            BuiltinDocumentationSection { heading:"Pad structures by element", paragraphs:&["Structure padding preserves field names and copies whole field values. New elements have empty double arrays in every field by default. A custom FillValue must be a scalar structure with the same field names and count; its field order may differ. Patterns repeat complete structure elements rather than resize arrays stored inside fields."] },
            BuiltinDocumentationSection { heading:"Pad date and time arrays", paragraphs:&["Datetime padding adds NaT values by default. Duration and calendarDuration padding add zero-length intervals. A custom FillValue currently must be a scalar of the input class. Padding preserves the input display format and other metadata, and patterns repeat complete temporal elements. The runtime's existing timezone limitations also apply here."] },
            BuiltinDocumentationSection { heading:"Pad categorical arrays", paragraphs:&["Categorical padding adds undefined values by default and preserves category order, ordinal status and protection. Patterns repeat observations, including undefined observations. Custom scalar categorical or text fills can select an existing category. A new text category is appended for unprotected input; protected input rejects new categories. Empty and missing text produce undefined observations. Categorical fills currently require the same category set and ordinal status as the input; ordinal fills also require the same category order.","Categorical fills with different category sets remain unqualified. The current route accepts the canonical floating code storage used by categorical construction; native integer code storage remains unsupported."] },
            BuiltinDocumentationSection {
                heading:"Pad table observations",
                paragraphs:&[
                    "Tables with canonical metadata and no row names support a scalar row target, automatic or explicit Dimension=1, and every padding pattern and side. Each variable is padded along its first dimension, including variables with multiple columns or pages. A FillValue cell array supplies one fill per variable; a scalar fill applies to every variable. Variable names, order and other metadata are retained.",
                    "Named tables grow on every Side. New rows receive RowN, where N is the row's position in the result, independently of Pattern or FillValue; the existing names keep their order. For example, padding a table named {'a';'b'} to 4 rows with Side=\"both\" gives Row1, a, b, Row4. When a generated name equals an existing name, it takes the first free _1, _2, ... suffix, so Row4 becomes Row4_1. Only an exact name matches: Row+4 and Row04 remain distinct from Row4. Targets that do not grow the table preserve its row names.",
                    "Zero-variable inputs retain and update their canonical row count. Their padding supports managed allocation; default metadata construction, empty-width slicing and first-variable name-metadata growth currently require an unrestricted workspace.",
                    "Timetables with at least two finite, strictly increasing, regular row times support trailing, leading and both-side growth. Row times may be duration values or datetime values, with or without a time zone. Unzoned and duration row times are regular when every time lies on the line through the first and last time, within the rounding of the stored values; for example, datetime(2024,1,1) + hours(0:2) has a one-hour step. Zoned row times hold exact instants; they are regular when every instant lies exactly on the elapsed-time step from the first, and the added times extend that elapsed step, so their clock times can shift across a daylight-saving transition just as t + hours(n) does. Row times extend by the step on the same sides as the data, regardless of its pattern or fill. The duration or datetime format is retained, including for zero-variable timetables. Targets above 2^53 rows are refused.",
                    "Irregular row times raise RunMat:paddata:InvalidInput: the R2026a paddata page does not define a step for them, so RunMat does not invent one. A table variable that is itself a table or timetable is padded the same way as the outer table, with the same Side, Pattern and fill. Broader table dimensions and empty or singleton axes remain unqualified."
                ]
            },
            BuiltinDocumentationSection { heading:"Check supported input classes", paragraphs:&["gpuArray inputs (numeric or logical, nonsparse) stay on their device and return a gpuArray: the provider gathers the source elements and scatters the fill into the added positions. A provider without indexing kernels, or a fill that needs a class conversion on the host (integer, logical or complex fills), pads on the host and returns the result to the same device. Numeric, logical, character, string, cell, structure, datetime, duration, calendarDuration, categorical and the table forms above support managed allocation. Complex fill for integer or logical arrays, complex integer storage, remaining tabular forms, sparse and distributed routes remain unfinished or unqualified."] },
        ],
        examples:&[BuiltinExample { id:"pad-row", title:"Extend a row vector", program:"B = paddata([2 4 6 8],6);", display_output:None, compatibility:BuiltinExampleCompatibility::Matlab, harness:BuiltinExampleHarness::Portable, fixture:BuiltinExampleFixture::None, requirements:BuiltinExampleRequirements::NONE, verification:BuiltinExampleVerification::Assertions { source:"assert(isequal(B,[2 4 6 8 0 0]));" } }],
        links:&[
            BuiltinDocumentationLink {
                label:"MathWorks paddata reference",
                target:BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/ref/paddata.html")
            },
            BuiltinDocumentationLink {
                label:"MathWorks resize reference",
                target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/resize.html")
            },
            BuiltinDocumentationLink {
                label:"MathWorks trimdata reference",
                target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/trimdata.html")
            },
            BuiltinDocumentationLink {
                label:"MathWorks cell-array expansion defaults",
                target:BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/matlab_prog/add-cells-to-a-cell-array.html")
            },
            BuiltinDocumentationLink {
                label:"MathWorks string-array expansion defaults",
                target:BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/matlab_prog/create-string-arrays.html")
            },
            BuiltinDocumentationLink {
                label:"MathWorks structure-array fields and expansion",
                target:BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/matlab_prog/create-a-structure-array.html")
            }
        ],
        evidence:BuiltinDocumentationEvidence {
            implementation:&[
                BuiltinDocumentationLink {
                    label:"Host padding owner",
                    target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/array/shape/paddata/numeric.rs")
                },
                BuiltinDocumentationLink {
                    label:"Text and cell padding owner",
                    target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/array/shape/paddata/containers.rs")
                }
            ],
            verification:&[
                BuiltinEvidenceReference {
                    kind:BuiltinEvidenceKind::UnitTest,
                    label:"Patterns, native classes, container layout, roots and managed output",
                    location:"crates/runmat-runtime/src/builtins/array/shape/paddata/tests.rs"
                }
            ],
            notes:&[
                "The current official reference is R2026b; R2026a paddata archive access and pin-specific control edge cases remain unverified. The R2026a vertcat table example (https://www.mathworks.com/help/releases/R2026a/matlab/ref/double.vertcat.html) establishes trailing default row names Row4 through Row6. Applying that property behavior to paddata also follows the current paddata reference; a direct pinned paddata oracle remains open, including collisions and leading/both sides.",
                "Character default follows the existing zero-code-unit assignment owner; pinned MATLAB confirmation remains open. Explicit scalar-target expansion over a dimension vector, empty targets, empty-source nonconstant patterns and mixed-class fill edges need oracle qualification."
            ]
        },
        ..crate::REPMAT_CATALOG_ENTRY.documentation
    },
    contract:BuiltinContractDeclaration { maturity:BuiltinContractMaturity::Incomplete, inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)), ..crate::REPMAT_CATALOG_ENTRY.contract },
    placement:BuiltinPlacementContract { preparation:BuiltinOperandPreparation::RuntimeOwned, accelerator:BuiltinAcceleratorPolicy::Optional, residency:BuiltinResidencyPolicy::PreserveInputs, fusion:BuiltinFusionPolicy::Boundary, distributed:BuiltinDistributedPolicy::Unsupported, ..crate::REPMAT_CATALOG_ENTRY.placement },
    extensions:&[], integer_audit:None, integer_capabilities:&[BuiltinIntegerCapabilityDescriptor {
        form:"B = paddata(A,m)", inputs:&[BuiltinIntegerInputCapability { name:"A", classes:&ALL_INTEGER_CLASSES, availability:BuiltinIntegerInputAvailability::Documented, scalar_double:BuiltinIntegerScalarDoubleRule::Allowed, notes:"Original integer elements retain their native representation." }, BuiltinIntegerInputCapability { name:"m", classes:&ALL_INTEGER_CLASSES, availability:BuiltinIntegerInputAvailability::Documented, scalar_double:BuiltinIntegerScalarDoubleRule::Allowed, notes:"Integer size controls are checked exactly against platform limits." }], computation_domain:BuiltinIntegerComputationDomain::ExactInteger, output_class:BuiltinIntegerOutputClassRule::PreserveInput, overflow:BuiltinIntegerOverflowRule::Saturate, backend:BuiltinIntegerBackendRule::HostOnly, overload:BuiltinIntegerOverloadKind::FunctionSpecific, notes:"Padding changes geometry; scalar fill assignment uses canonical integer rounding and saturation." }],
    ..crate::REPMAT_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&PADDATA_CATALOG_ENTRY];

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn padding_inference_retains_class_without_claiming_unchanged_geometry() {
        let source = ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt64,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(1), Some(3)]),
            StorageFact::Dense,
        );
        let request = CallRequest {
            arguments: vec![
                source.clone(),
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
            ],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&request, &PADDATA_CATALOG_ENTRY);
        assert!(result.diagnostics.is_empty());
        assert_eq!(result.outputs[0].kind, source.kind);
        assert_eq!(result.outputs[0].shape, ShapeFact::Unknown);
    }
    #[test]
    fn padding_inference_widens_cell_contents_for_added_default_values() {
        let element = ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class: NumericClass::UInt64,
            domain: NumericDomain::Real,
        }));
        let source = ValueFact::proven(
            ValueKindFact::Cell(CellFact {
                element: Box::new(element.clone()),
                elements: vec![element],
                elements_complete: true,
            }),
            ShapeFact::from(vec![Some(1), Some(1)]),
            StorageFact::Dense,
        );
        let request = CallRequest {
            arguments: vec![
                source,
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
            ],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&request, &PADDATA_CATALOG_ENTRY);
        let ValueKindFact::Cell(cell) = &result.outputs[0].kind else {
            panic!("cell fact")
        };
        assert_eq!(cell.element.kind, ValueKindFact::Unknown);
        assert!(cell.elements.is_empty());
        assert!(!cell.elements_complete);
    }
    #[test]
    fn padding_inference_preserves_structure_names_and_widens_field_values() {
        let fields = std::collections::BTreeMap::from([(
            "Count".to_string(),
            ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                class: NumericClass::UInt64,
                domain: NumericDomain::Real,
            })),
        )]);
        let source = ValueFact::scalar(ValueKindFact::Struct(StructFact::scalar(fields, true)));
        let request = CallRequest {
            arguments: vec![
                source,
                ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                })),
            ],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&request, &PADDATA_CATALOG_ENTRY);
        let ValueKindFact::Struct(structure) = &result.outputs[0].kind else {
            panic!("structure fact")
        };
        assert!(structure.fields_complete);
        assert_eq!(structure.fields["Count"].kind, ValueKindFact::Unknown);
        assert!(structure.elements.is_empty());
        assert!(!structure.elements_complete);
    }
    #[test]
    fn padding_inference_widens_temporal_components_and_retains_metadata() {
        let metadata = ValueFact::scalar(ValueKindFact::String);
        let source = ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(runmat_types::standard::DATETIME.into()),
            properties: std::collections::BTreeMap::from([
                (
                    crate::DATETIME_SERIAL_PROPERTY.into(),
                    ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                        class: NumericClass::Double,
                        domain: NumericDomain::Real,
                    })),
                ),
                ("Format".into(), metadata.clone()),
            ]),
            properties_complete: true,
            handle_semantics: Some(false),
        }));
        let request = CallRequest {
            arguments: vec![source, ValueFact::unknown(DynamicReason::RuntimeValue)],
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::One),
        };
        let result = infer(&request, &PADDATA_CATALOG_ENTRY);
        let ValueKindFact::Object(object) = &result.outputs[0].kind else {
            panic!("object fact")
        };
        assert_eq!(
            object.properties[crate::DATETIME_SERIAL_PROPERTY].kind,
            ValueKindFact::Unknown
        );
        assert_eq!(object.properties["Format"], metadata);
    }
}
