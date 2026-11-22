use crate::*;
use runmat_types::*;

const INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Numeric, logical, character, symbolic or overloaded object operand.",
}];
const OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "C", ty: BuiltinParamType::Any, arity: BuiltinParamArity::Required, default: None,
    description: "Unary arithmetic result; numeric inputs preserve size and class, logical and character inputs promote to double.",
}];

fn is_elapsed_class(class: &ClassIdentity) -> bool {
    class.is(standard::DURATION) || class.is(standard::CALENDAR_DURATION)
}
pub const UPLUS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "C = uplus(A)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.UPLUS.UNSUPPORTED_INPUT",
            identifier: Some("RunMat:uplus:UnsupportedInput"),
            when: "Input has no numeric fallback or registered unary method.",
            message: "uplus: input has no supported unary arithmetic implementation",
        },
        BuiltinErrorDescriptor {
            code: "RM.UPLUS.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:uplus:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "uplus: expected at most one output",
        },
    ],
};
pub const UMINUS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "C = uminus(A)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.UMINUS.UNSUPPORTED_INPUT",
            identifier: Some("RunMat:uminus:UnsupportedInput"),
            when: "Input has no numeric fallback or registered unary method.",
            message: "uminus: input has no supported unary arithmetic implementation",
        },
        BuiltinErrorDescriptor {
            code: "RM.UMINUS.TOO_MANY_OUTPUTS",
            identifier: Some("RunMat:uminus:TooManyOutputs"),
            when: "More than one output is requested.",
            message: "uminus: expected at most one output",
        },
    ],
};

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.len() != 1 {
        diagnostics.push(crate::catalog::inference::argument_error(
            "RM.UNARY.ARITY",
            "expected one input",
            0,
        ));
    }
    let mut output = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    match &output.kind {
        ValueKindFact::Numeric(numeric) => {
            if numeric.domain == NumericDomain::Complex && numeric.class.integer_class().is_some() {
                diagnostics.push(crate::catalog::inference::argument_error(
                    "RM.UNARY.COMPLEX_INTEGER",
                    "complex integer arithmetic is unsupported",
                    0,
                ));
            }
        }
        ValueKindFact::Logical | ValueKindFact::Character => {
            output.kind = ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            });
            output.storage = if output.shape.element_count() == Some(1) {
                StorageFact::Scalar
            } else {
                StorageFact::Dense
            };
            output.residency = ResidencyFact::Unknown;
        }
        ValueKindFact::Object(object)
            if object.runtime_class.as_ref().is_some_and(is_elapsed_class) =>
        {
            // The elapsed methods preserve their typed array facts. Both a
            // shared identity and a newly signed value have value semantics;
            // the caller must not infer exclusive backing from either.
            output.alias = AliasFact::Unknown;
        }
        ValueKindFact::Object(_) => output = ValueFact::unknown(DynamicReason::RuntimeValue),
        ValueKindFact::Symbolic | ValueKindFact::Unknown => {}
        _ => diagnostics.push(crate::catalog::inference::argument_error(
            "RM.UNARY.CLASS",
            "input has no supported unary arithmetic implementation",
            0,
        )),
    }
    let mut contract = CallContract::fixed(vec![output]);
    contract.effects = entry.contract.effect_set();
    let mut result = infer_call(&contract, request);
    result.diagnostics.extend(diagnostics);
    result
}

const fn documentation(name: &'static str, minus: bool) -> BuiltinDocumentation {
    BuiltinDocumentation {
        title: Some(name), slug: Some(name),
        summary: if minus { "Negate array elements using unary arithmetic." } else { "Apply unary plus to an array." },
        description: if minus { "`uminus(A)` executes the same unary minus implementation as `-A`. Numeric elements are negated without changing shape or numeric class. Logical and character inputs produce double values." } else { "`uplus(A)` executes the same unary plus implementation as `+A`. Numeric inputs retain their shape, class and values. Logical and UTF-16 character inputs produce their double numeric values." },
        keywords: &["uplus", "uminus", "unary", "operator"], related: &["uplus", "uminus", "plus", "minus"],
        sections: &[
            BuiltinDocumentationSection { heading: "Integer and object behavior", paragraphs: &["All eight integer classes retain exact native storage. Unary minus saturates at class bounds: the signed minimum negates to the signed maximum, and unsigned values negate to zero. Complex integer inputs are rejected.", "Registered object and handle methods run before numeric fallback. Method errors propagate once. Objects without a corresponding unary method and string, cell or structure inputs report an unsupported-input error."] },
            BuiltinDocumentationSection {
                heading: "Tables, time values, and deferred arrays",
                paragraphs: &[
                    "Duration and calendarDuration arrays keep their class, shape, and metadata. Unary minus negates the elapsed components without converting them to date serials or changing their dimensions. Unary plus returns the original value. RunMat does not implement unary signs for datetime instants.",
                    "For a table or timetable, the operation acts on each variable. It keeps the variable order, row names, row times, and Properties. Every variable must support the operation and keep the same number of rows. A failed operation leaves the input unchanged.",
                    "Distributed numeric and logical arrays keep their partitioning. The operator and function forms both return a distributed array. Use `gather` to bring that result back to the host. This path covers numeric and logical arrays; it does not cover distributed tables, timetables, or time values.",
                    "With a tall host array, table, or timetable, the operation is recorded in the current session. Call `gather` to compute the value. This also works with a row-wise `arrayDatastore` that uses `OutputType='same'`. Tall plans require an unbounded host workspace.",
                ]
            },
        ],
        examples: &[BuiltinExample { id: "integer-and-logical", title: "Apply callable unary operations", program: "x = int8([-128 2]); p = uplus(x); n = uminus(x); codes = uplus('AZ');", display_output: None, compatibility: BuiltinExampleCompatibility::Matlab, harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None, requirements: BuiltinExampleRequirements::NONE, verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(p, x)); assert(isequal(n, int8([127 -2]))); assert(isequal(codes, [65 90])); assert(isequal(uplus(true), 1)); assert(isequal(uminus(true), -1));" } }],
        example_exemption: None, faqs: &[],
        links: &[
            BuiltinDocumentationLink { label: "MathWorks uplus reference", target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/ref/double.uplus.html") },
            BuiltinDocumentationLink { label: "MathWorks uminus reference", target: BuiltinDocumentationLinkTarget::Source("https://www.mathworks.com/help/matlab/ref/double.uminus.html") },
        ],
        evidence: BuiltinDocumentationEvidence { implementation: &[BuiltinDocumentationLink { label: "Shared unary operator implementation", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/unary_arithmetic.rs") }], verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Callable unary and shared operator regressions", location: "crates/runmat-runtime/src/builtins/math/elementwise/binary_arithmetic/unary.rs" }, BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Operator class and overload behavior", location: "crates/runmat-runtime/src/unary_arithmetic/tests.rs" }], notes: &["Distributed temporal/tabular schemas, datetime unary-minus behavior and end-to-end execution qualification remain open."] },
        ..super::TIMES_CATALOG_ENTRY.documentation
    }
}

const INTEGER_INPUTS: &[BuiltinIntegerInputCapability] = &[BuiltinIntegerInputCapability {
    name: "A", classes: &ALL_INTEGER_CLASSES, availability: BuiltinIntegerInputAvailability::Documented,
    scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
    notes: "All native integer scalars and arrays retain class and shape; typed complex integer inputs are rejected.",
}];

const fn entry(
    name: &'static str,
    descriptor: &'static BuiltinDescriptor,
    minus: bool,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        descriptor,
        documentation: documentation(name, minus),
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
            ..super::TIMES_CATALOG_ENTRY.contract
        },
        placement: BuiltinPlacementContract {
            preparation: BuiltinOperandPreparation::RuntimeOwned,
            fusion: BuiltinFusionPolicy::Boundary,
            distributed: BuiltinDistributedPolicy::MapUnary,
            ..super::TIMES_CATALOG_ENTRY.placement
        },
        extensions: &[],
        integer_capabilities: if minus {
            &[BuiltinIntegerCapabilityDescriptor { form: "C = uminus(A)", inputs: INTEGER_INPUTS, computation_domain: BuiltinIntegerComputationDomain::ExactInteger, output_class: BuiltinIntegerOutputClassRule::PreserveInput, overflow: BuiltinIntegerOverflowRule::Saturate, backend: BuiltinIntegerBackendRule::GatherFallback, overload: BuiltinIntegerOverloadKind::ElementwiseShapePreserving, notes: "Negation preserves class and saturates; signed minima map to maxima, unsigned nonzero elements to zero. Uses the canonical exact integer multiplication path." }]
        } else {
            &[BuiltinIntegerCapabilityDescriptor { form: "C = uplus(A)", inputs: INTEGER_INPUTS, computation_domain: BuiltinIntegerComputationDomain::ExactInteger, output_class: BuiltinIntegerOutputClassRule::PreserveInput, overflow: BuiltinIntegerOverflowRule::NotApplicable, backend: BuiltinIntegerBackendRule::HostAndGpu, overload: BuiltinIntegerOverloadKind::ElementwiseShapePreserving, notes: "Unary plus retains authoritative integer payload storage without conversion or gather." }]
        },
        integer_audit: None,
        ..super::TIMES_CATALOG_ENTRY
    }
}
pub const UPLUS_CATALOG_ENTRY: BuiltinCatalogEntry = entry("uplus", &UPLUS_DESCRIPTOR, false);
pub const UMINUS_CATALOG_ENTRY: BuiltinCatalogEntry = entry("uminus", &UMINUS_DESCRIPTOR, true);

fn temporal_infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut output = request
        .arguments
        .first()
        .cloned()
        .unwrap_or_else(|| ValueFact::unknown(DynamicReason::RuntimeValue));
    if entry.identity.name.starts_with("table.") || entry.identity.name.starts_with("timetable.") {
        if let ValueKindFact::Object(object) = &mut output.kind {
            // Variable methods may promote classes or alter inner widths.
            object.properties.clear();
            object.properties_complete = false;
        }
    } else if matches!(&output.kind, ValueKindFact::Object(object)
        if object.runtime_class.as_ref().is_some_and(is_elapsed_class))
    {
        output.alias = AliasFact::Unknown;
    }
    let mut contract = CallContract::fixed(vec![output]);
    contract.effects = entry.contract.effect_set();
    let mut result = infer_call(&contract, request);
    if request.arguments.len() != 1 {
        result
            .diagnostics
            .push(crate::catalog::inference::argument_error(
                "RM.TEMPORAL_UNARY.ARITY",
                "expected one temporal receiver",
                0,
            ));
    }
    if let Some(input) = request.arguments.first() {
        let expected = entry
            .identity
            .name
            .split('.')
            .next()
            .expect("method class name");
        let invalid = match &input.kind {
            ValueKindFact::Unknown => false,
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .is_some_and(|class| class.display_name() != expected),
            _ => true,
        };
        if invalid {
            result
                .diagnostics
                .push(crate::catalog::inference::argument_error(
                    "RM.TEMPORAL_UNARY.CLASS",
                    "incorrect temporal receiver class",
                    0,
                ));
        }
    }
    result
}

macro_rules! temporal_entry {
    ($entry:ident, $descriptor:ident, $name:literal, $label:literal, $minus:literal) => {
        pub const $descriptor: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor { label: $label, inputs: INPUTS, outputs: OUTPUTS }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::MethodOnly,
            errors: &[BuiltinErrorDescriptor { code: "RM.TEMPORAL_UNARY.INVALID_INPUT", identifier: Some("RunMat:UnaryTemporal:InvalidInput"), when: "Receiver class or real temporal component storage is invalid.", message: "unary temporal operation: invalid receiver or component storage" }],
        };
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            identity: BuiltinCatalogIdentity { name: $name },
            descriptor: &$descriptor,
            documentation: BuiltinDocumentation {
                title: Some($name), slug: Some($name), summary: "Apply unary arithmetic to a temporal array.",
                description: "Unary plus preserves the temporal value. Unary minus negates every stored temporal component while preserving shape, class, Format and other metadata. Exact replacement retains the existing class declaration and managed allocation ownership.",
                sections: &[],
                ..documentation($name, $minus)
            },
            contract: BuiltinContractDeclaration { maturity: BuiltinContractMaturity::Complete, inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(temporal_infer)), ..UPLUS_CATALOG_ENTRY.contract },
            integer_capabilities: &[],
            integer_audit: Some(&BuiltinIntegerAuditDescriptor { kind: BuiltinIntegerAuditKind::NotApplicable, canonical_builtin: None, notes: "The unary receiver is a duration or calendarDuration object with real floating temporal component storage. Native integer inputs are not temporal aliases." }),
            placement: BuiltinPlacementContract { distributed: BuiltinDistributedPolicy::Unsupported, ..UPLUS_CATALOG_ENTRY.placement },
            ..UPLUS_CATALOG_ENTRY
        };
    };
}
temporal_entry!(
    DURATION_UPLUS_CATALOG_ENTRY,
    DURATION_UPLUS_DESCRIPTOR,
    "duration.uplus",
    "C = uplus(durationArray)",
    false
);
temporal_entry!(
    DURATION_UMINUS_CATALOG_ENTRY,
    DURATION_UMINUS_DESCRIPTOR,
    "duration.uminus",
    "C = uminus(durationArray)",
    true
);
temporal_entry!(
    CALENDAR_DURATION_UPLUS_CATALOG_ENTRY,
    CALENDAR_DURATION_UPLUS_DESCRIPTOR,
    "calendarDuration.uplus",
    "C = uplus(calendarDurationArray)",
    false
);
temporal_entry!(
    CALENDAR_DURATION_UMINUS_CATALOG_ENTRY,
    CALENDAR_DURATION_UMINUS_DESCRIPTOR,
    "calendarDuration.uminus",
    "C = uminus(calendarDurationArray)",
    true
);

macro_rules! tabular_entry {
    ($entry:ident,$descriptor:ident,$name:literal,$minus:literal) => {
        pub const $descriptor: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor { label:if $minus { "C = T.uminus()" } else { "C = T.uplus()" },inputs:INPUTS,outputs:OUTPUTS }],
            output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::MethodOnly,
            errors:&[BuiltinErrorDescriptor { code:"RM.TABULAR_UNARY.INVALID_INPUT",identifier:Some("RunMat:UnaryTable:InvalidInput"),when:"Receiver class, variable storage or result row count is invalid, or excess outputs are requested.",message:"tabular unary operation: invalid receiver or variable result" }],
        };
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            identity:BuiltinCatalogIdentity { name:$name },descriptor:&$descriptor,
            documentation:BuiltinDocumentation {
                title:Some($name),slug:Some($name),summary:"Apply unary arithmetic to each tabular variable.",
                description:"The bound unary method applies unary arithmetic once to each variable and preserves the table or timetable class, variable ordering, Properties, row names and row times. Every variable must support the operation and preserve its row count. Errors leave the input unchanged. Exact structure and object replacement retain managed ownership across variable calls.",
                sections:&[],
                examples:&[BuiltinExample {
                    id:"bound-tabular-unary",title:"Call a bound tabular unary method",
                    program:if $minus { "T = table([1;-2]); U = T.uminus();" } else { "T = table([1;-2]); U = T.uplus();" },
                    display_output:None,compatibility:BuiltinExampleCompatibility::Matlab,harness:BuiltinExampleHarness::Portable,fixture:BuiltinExampleFixture::None,requirements:BuiltinExampleRequirements::NONE,
                    verification:BuiltinExampleVerification::Assertions { source:if $minus { "assert(isequal(U.Var1, [-1;2])); assert(isequal(T.Var1, [1;-2]));" } else { "assert(isequal(U.Var1, [1;-2]));" } },
                }],
                ..documentation($name,$minus)
            },
            contract:BuiltinContractDeclaration { maturity:BuiltinContractMaturity::Complete,inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(temporal_infer)),..UPLUS_CATALOG_ENTRY.contract },
            placement:BuiltinPlacementContract { distributed:BuiltinDistributedPolicy::Unsupported,..UPLUS_CATALOG_ENTRY.placement },
            integer_capabilities:&[],integer_audit:Some(&BuiltinIntegerAuditDescriptor { kind:BuiltinIntegerAuditKind::NotApplicable,canonical_builtin:None,notes:"The receiver is a tabular value object. Integer variables use the ordinary uplus/uminus integer contract; the receiver is not an integer alias." }),
            ..UPLUS_CATALOG_ENTRY
        };
    };
}
tabular_entry!(
    TABLE_UPLUS_CATALOG_ENTRY,
    TABLE_UPLUS_DESCRIPTOR,
    "table.uplus",
    false
);
tabular_entry!(
    TABLE_UMINUS_CATALOG_ENTRY,
    TABLE_UMINUS_DESCRIPTOR,
    "table.uminus",
    true
);
tabular_entry!(
    TIMETABLE_UPLUS_CATALOG_ENTRY,
    TIMETABLE_UPLUS_DESCRIPTOR,
    "timetable.uplus",
    false
);
tabular_entry!(
    TIMETABLE_UMINUS_CATALOG_ENTRY,
    TIMETABLE_UMINUS_DESCRIPTOR,
    "timetable.uminus",
    true
);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numeric_facts_and_logical_promotion_preserve_shape() {
        for entry in [&UPLUS_CATALOG_ENTRY, &UMINUS_CATALOG_ENTRY] {
            let mut input = ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Int64,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::from(vec![Some(2), Some(3)]),
                StorageFact::Dense,
            );
            for logical in [false, true] {
                if logical {
                    input.kind = ValueKindFact::Logical;
                }
                let request = CallRequest {
                    arguments: vec![input.clone()],
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
                };
                let result = infer(&request, entry);
                assert!(result.diagnostics.is_empty());
                assert_eq!(result.outputs[0].shape, input.shape);
                assert_eq!(
                    result.outputs[0].numeric().unwrap().class,
                    if logical {
                        NumericClass::Double
                    } else {
                        NumericClass::Int64
                    }
                );
            }
        }
    }

    #[test]
    fn distributed_unary_preserves_owner_and_partition_schema_through_existing_map_policy() {
        for entry in [&UPLUS_CATALOG_ENTRY, &UMINUS_CATALOG_ENTRY] {
            for logical in [false, true] {
                let local = ValueFact::scalar(if logical {
                    ValueKindFact::Logical
                } else {
                    ValueKindFact::Numeric(NumericFact {
                        class: NumericClass::Int64,
                        domain: NumericDomain::Real,
                    })
                });
                let distributed = DistributedFact {
                    id: DistributedValueId {
                        function: ProgramFunctionId(11),
                        ordinal: 0,
                    },
                    owner: DistributedOwner::Client(ProgramFunctionId(11)),
                    scheme: Some(DistributionScheme::Replicated),
                    value: Box::new(local),
                    materializable: true,
                };
                let request = CallRequest {
                    arguments: vec![ValueFact::scalar(ValueKindFact::Distributed(
                        distributed.clone(),
                    ))],
                    literals: LiteralContext::default(),
                    outputs: OutputSelection::new(RequestedOutputCount::One),
                };
                let result = infer_catalog_call(entry, &request);
                assert!(result.diagnostics.is_empty(), "{:?}", result.diagnostics);
                let ValueKindFact::Distributed(output) = &result.outputs[0].kind else {
                    panic!("distributed output")
                };
                assert_eq!(output.id, distributed.id);
                assert_eq!(output.owner, distributed.owner);
                assert_eq!(output.scheme, distributed.scheme);
                assert_eq!(
                    output.value.numeric().unwrap().class,
                    if logical {
                        NumericClass::Double
                    } else {
                        NumericClass::Int64
                    }
                );
            }
        }
    }
}
