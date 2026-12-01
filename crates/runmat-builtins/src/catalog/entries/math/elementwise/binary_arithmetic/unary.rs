use crate::*;
use runmat_types::*;

fn is_elapsed_class(class: &ClassIdentity) -> bool {
    class.is(standard::DURATION) || class.is(standard::CALENDAR_DURATION)
}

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

mod descriptors;
mod tabular;
mod temporal;

use descriptors::{INPUTS, OUTPUTS};
pub use descriptors::{UMINUS_DESCRIPTOR, UPLUS_DESCRIPTOR};
pub use tabular::*;
pub use temporal::*;

#[cfg(test)]
mod tests;
