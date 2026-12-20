use crate::*;
use runmat_types::{CallInference, CallRequest, StaticClassIdentity};

pub const TEXT_DATASTORE_CLASS: StaticClassIdentity =
    StaticClassIdentity::new("tabularTextDatastore");

const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "location",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Text file, folder, or list of locations.",
    },
    BuiltinParamDescriptor {
        name: "name,value",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "ReadSize or IncludeSubfolders.",
    },
];
const OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "ds",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Tabular text datastore.",
}];

const fn entry(name: &'static str, descriptor: &'static BuiltinDescriptor) -> BuiltinCatalogEntry {
    let mut entry=super::contract::entry(super::contract::Definition{
        provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
        name,category:"io/tabular",
        documentation:BuiltinDocumentation{
            authority:BuiltinDocumentationAuthority::Catalog,title:Some(name),slug:Some(name),
            summary:"Read delimited text files as batches of table rows.",
            description:"Pass file names or folders to select text files. Set ReadSize to a positive integer for a row limit or to 'file' for a whole file. The default limit is 20000 rows. Set IncludeSubfolders to true to search nested folders.",
            keywords:&["datastore","text","CSV"],related:&["readtable","readall","tall"],
            sections:&[BuiltinDocumentationSection{heading:"Reading rows",paragraphs:&["Use read(ds) to advance, preview(ds) to inspect the first rows and reset(ds) to start over. readall(ds) reads the full selection independently of the current position.","The reader decodes one file at a time using readtable. Each file must fit in memory. The generic datastore constructor currently selects delimited text files. Use parquetDatastore for Parquet inputs."]}],
            examples:&[],example_exemption:Some("The input must name readable delimited files in the selected workspace."),faqs:&[],links:&[BuiltinDocumentationLink{label:"MATLAB tabular text datastore",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.io.datastore.tabulartextdatastore.html")}],media:&[],evidence:BuiltinDocumentationEvidence::EMPTY,introduced:None,status:Some(BuiltinDocumentationStatus::Partial)
        },
        descriptor,inference:infer,extensions:&[],integer_capabilities:&[],
        integer_audit:Some(&BuiltinIntegerAuditDescriptor{kind:BuiltinIntegerAuditKind::NotApplicable,canonical_builtin:None,notes:"Locations are text. The row limit uses the double scalar control contract."})
    });
    entry.contract.maturity = BuiltinContractMaturity::Incomplete;
    entry
}
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use super::facts::*;
    let mut diagnostics = Vec::new();
    option_pairs(request, &mut diagnostics);
    for i in (1..request.arguments.len().saturating_sub(1)).step_by(2) {
        text(request, i, &mut diagnostics);
        if let Some(key) = request.literals.literal_string_at(i) {
            if key.eq_ignore_ascii_case("ReadSize") {
                if !request
                    .literals
                    .literal_string_at(i + 1)
                    .is_some_and(|v| v.eq_ignore_ascii_case("file"))
                {
                    positive_double(request, i + 1, &mut diagnostics);
                }
            } else if !key.eq_ignore_ascii_case("IncludeSubfolders") {
                diagnostics.push(crate::catalog::inference::argument_error(
                    "RM-DATASTORE-OPTION",
                    "Unsupported text datastore option",
                    i,
                ));
            }
        }
    }
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        object(
            TEXT_DATASTORE_CLASS,
            &[
                ("Files", retained(request, 0)),
                (
                    "ReadSize",
                    runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
                ),
                (
                    "IncludeSubfolders",
                    runmat_types::ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
                ),
            ],
        ),
        diagnostics,
    )
}
pub const TEXT_DATASTORE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "ds = tabularTextDatastore(location, Name, Value, ...)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
pub const TEXT_DATASTORE_ENTRY: BuiltinCatalogEntry =
    entry("tabularTextDatastore", &TEXT_DATASTORE_DESCRIPTOR);
pub const DATASTORE_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "ds = datastore(location, Name, Value, ...)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
pub const DATASTORE_ENTRY: BuiltinCatalogEntry = entry("datastore", &DATASTORE_DESCRIPTOR);
