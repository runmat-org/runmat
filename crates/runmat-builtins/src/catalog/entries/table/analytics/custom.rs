use super::transformation::{param, Transformation};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{standard, CallInference, CallRequest, DynamicReason, ValueFact, ValueKindFact};

pub(crate) fn infer_custom_properties(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    count: usize,
) -> CallInference {
    let mut diagnostics = vec![];
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    if request.arguments.len() != count {
        diagnostics.push(argument_error(
            "RM-CUSTOM-PROPERTY-ARITY",
            "incorrect number of custom property arguments",
            request.arguments.len().saturating_sub(1),
        ));
    }
    if let Some(first) = request.arguments.first() {
        match &first.kind {
            ValueKindFact::Unknown => {}
            ValueKindFact::Object(o)
                if o.runtime_class.as_ref().is_none_or(|name| {
                    name == &standard::TABLE.owned() || name == &standard::TIMETABLE.owned()
                }) =>
            {
                if let Some(class) = &o.runtime_class {
                    output = ValueFact::proven(
                        ValueKindFact::Object(runmat_types::ObjectFact {
                            class: None,
                            runtime_class: Some(class.clone()),
                            properties: Default::default(),
                            properties_complete: false,
                            handle_semantics: Some(false),
                        }),
                        runmat_types::ShapeFact::Scalar,
                        runmat_types::StorageFact::Opaque,
                    );
                }
            }
            _ => diagnostics.push(argument_error(
                "RM-CUSTOM-PROPERTY-CLASS",
                "expected table or timetable",
                0,
            )),
        }
    }
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer_custom_properties(request, entry, 2)
}
const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "T2 = rmprop(T, names)",
        inputs: &[
            param("T", "Table or timetable."),
            param("names", "Names of existing custom properties."),
        ],
        outputs: &[param("T2", "Copy without the selected custom properties.")],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &super::super::shared::TABLE_ERRORS,
};
const REMOVE_PROPERTIES:Transformation=Transformation{
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    sections:&[BuiltinDocumentationSection{
        heading:"Custom properties",
        paragraphs:&["Use the names from T.Properties.CustomProperties. Built-in properties and table variables remain unchanged."],
    }],
    implementation:&[BuiltinDocumentationLink{
        label:"Table metadata",
        target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/object/custom.rs"),
    }],
    infer,
};
pub(super) const REMOVE: BuiltinCatalogEntry = {
    let mut entry=REMOVE_PROPERTIES.entry("rmprop",&DESCRIPTOR,"Remove named custom properties from a table or timetable.",&[BuiltinExample {
        id:"remove-source",
        title:"Remove a table property",
        program:"T=table([1;2]); T=addprop(T,'Source','table'); T.Properties.CustomProperties.Source='file'; B=rmprop(T,'Source');",
        display_output:None,
        compatibility:BuiltinExampleCompatibility::Matlab,
        harness:BuiltinExampleHarness::Portable,
        fixture:BuiltinExampleFixture::None,
        requirements:BuiltinExampleRequirements::NONE,
        verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(B.Var1,[1;2])); assert(isequal(T.Properties.CustomProperties.Source,'file'));"},
    }]);
    entry.integer_capabilities = &[];
    entry.integer_audit = Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Table metadata names are text.",
    });
    entry
};
