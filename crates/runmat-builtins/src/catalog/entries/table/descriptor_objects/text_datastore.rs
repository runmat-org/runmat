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
        ty: BuiltinParamType::NameValuePairs,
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

const TEXT_ROWS: &[BuiltinExample] = &[BuiltinExample::checked(
    "Read three rows in two batches",
    "file = [tempname '.csv']; t = table([1;2;3], 'VariableNames', {'Sample'}); writetable(t,file); ds = tabularTextDatastore(file,'ReadSize',2); first = read(ds); rest = read(ds); delete(file);",
    "assert(isequal(first.Sample,[1;2])); assert(isequal(rest.Sample,3));",
    BuiltinExampleHarness::NativeFilesystem,
)];
const AUTO_ROWS: &[BuiltinExample] = &[BuiltinExample::checked(
    "Read three rows in two batches",
    "file = [tempname '.csv']; t = table([1;2;3], 'VariableNames', {'Sample'}); writetable(t,file); ds = datastore(file,'ReadSize',2); first = read(ds); rest = read(ds); delete(file);",
    "assert(isequal(first.Sample,[1;2])); assert(isequal(rest.Sample,3));",
    BuiltinExampleHarness::NativeFilesystem,
)];
const fn entry(
    name: &'static str,
    descriptor: &'static BuiltinDescriptor,
    examples: &'static [BuiltinExample],
) -> BuiltinCatalogEntry {
    let mut entry=super::contract::entry(super::contract::Definition{
        provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
        name,category:"io/tabular",
        documentation:BuiltinDocumentation{
            authority:BuiltinDocumentationAuthority::Catalog,title:Some(name),slug:Some(name),
            summary:"Read delimited text files as batches of table rows.",
            description:"Pass file names or folders to select text files. Set ReadSize to a positive integer for a row limit or to 'file' for a whole file. The default limit is 20000 rows. Set IncludeSubfolders to true to search nested folders.",
            keywords:&["datastore","text","CSV"],related:&["readtable","readall","tall"],
            sections:&[BuiltinDocumentationSection{heading:"Reading rows",paragraphs:&["Use read(ds) to advance, preview(ds) to inspect the first rows and reset(ds) to start over. readall(ds) reads the full selection independently of the current position.","The reader decodes one file at a time using readtable. Each file must fit in memory. The generic datastore constructor currently selects delimited text files. Use parquetDatastore for Parquet inputs."]}],
            examples,example_exemption:None,faqs:&[],links:&[BuiltinDocumentationLink{label:"MATLAB tabular text datastore",target:BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/matlab/ref/matlab.io.datastore.tabulartextdatastore.html")}],media:&[],evidence:BuiltinDocumentationEvidence::EMPTY,introduced:None,status:Some(BuiltinDocumentationStatus::Partial)
        },
        descriptor,inference:infer,extensions:&[],integer_capabilities:&[],
        integer_audit:Some(&BuiltinIntegerAuditDescriptor{kind:BuiltinIntegerAuditKind::NotApplicable,canonical_builtin:None,notes:"Locations are text. The row limit uses the double scalar control contract."})
    });
    entry.contract.maturity = BuiltinContractMaturity::Incomplete;
    entry
}
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use super::facts::*;
    use crate::catalog::inference::argument_error;
    use runmat_types::{NumericClass, NumericDomain, NumericFact, ValueFact, ValueKindFact};
    let mut diagnostics = Vec::new();
    if let Some(location) = request.arguments.first() {
        if !matches!(
            location.kind,
            ValueKindFact::Unknown
                | ValueKindFact::String
                | ValueKindFact::Character
                | ValueKindFact::Cell(_)
        ) || request
            .literals
            .literal_string_at(0)
            .is_some_and(|s| s.trim().is_empty() || s.contains('\0'))
        {
            diagnostics.push(argument_error(
                "RM-DATASTORE-LOCATION",
                "Expected text file or folder names",
                0,
            ));
        }
    }
    let mut size = double();
    let names = option_pairs(entry, request, &mut diagnostics);
    for i in names {
        text(request, i, &mut diagnostics);
        if let Some(key) = request.literals.literal_string_at(i) {
            if key.eq_ignore_ascii_case("ReadSize") {
                let value = &request.arguments[i + 1];
                if matches!(value.kind, ValueKindFact::String | ValueKindFact::Character)
                    || request.literals.literal_string_at(i + 1).is_some()
                {
                    text(request, i + 1, &mut diagnostics);
                    if request
                        .literals
                        .literal_string_at(i + 1)
                        .is_some_and(|s| !s.eq_ignore_ascii_case("file"))
                    {
                        diagnostics.push(argument_error(
                            "RM-DATASTORE-READSIZE",
                            "ReadSize must be a positive integer or 'file'",
                            i + 1,
                        ));
                    }
                    size = string();
                } else {
                    positive_double(request, i + 1, &mut diagnostics);
                    size = retained(request, i + 1);
                }
            } else if key.eq_ignore_ascii_case("IncludeSubfolders") {
                let value = &request.arguments[i + 1];
                if !matches!(
                    value.kind,
                    ValueKindFact::Unknown
                        | ValueKindFact::Logical
                        | ValueKindFact::Numeric(NumericFact {
                            class: NumericClass::Double,
                            domain: NumericDomain::Real
                        })
                ) || value.shape.element_count().is_some_and(|n| n != 1)
                    || request
                        .literals
                        .numeric_at(i + 1)
                        .is_some_and(|n| n != 0. && n != 1.)
                {
                    diagnostics.push(argument_error(
                        "RM-DATASTORE-SUBFOLDERS",
                        "IncludeSubfolders must be true or false",
                        i + 1,
                    ));
                }
            } else {
                diagnostics.push(crate::catalog::inference::argument_error(
                    "RM-DATASTORE-OPTION",
                    "Unsupported text datastore option",
                    i,
                ));
            }
        } else {
            size = ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue);
        }
    }
    crate::catalog::inference::finish_fixed(
        entry,
        request,
        object(
            TEXT_DATASTORE_CLASS,
            &[
                ("Files", retained(request, 0)),
                ("ReadSize", size),
                (
                    "IncludeSubfolders",
                    ValueFact::scalar(ValueKindFact::Logical),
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
pub const TEXT_DATASTORE_ENTRY: BuiltinCatalogEntry = entry(
    "tabularTextDatastore",
    &TEXT_DATASTORE_DESCRIPTOR,
    TEXT_ROWS,
);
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
pub const DATASTORE_ENTRY: BuiltinCatalogEntry =
    entry("datastore", &DATASTORE_DESCRIPTOR, AUTO_ROWS);
