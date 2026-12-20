use super::*;
fn dictionary_method_inference(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    let n = request.arguments.len();
    let mut diagnostics = receiver_diagnostics(request, standard::DICTIONARY, n..=n);
    if !entry
        .descriptor
        .signatures
        .iter()
        .any(|s| s.inputs.len() == n)
    {
        diagnostics.push(argument_error(
            "RM-OBJECT-FUNCTION-ARITY",
            format!("invalid number of inputs for {}", entry.identity.name),
            0,
        ));
    }
    let output = match entry.identity.name {
        "dictionary.insert" | "dictionary.remove" => request
            .arguments
            .first()
            .cloned()
            .unwrap_or_else(|| ValueFact::unknown(DynamicReason::DynamicDispatch)),
        _ => ValueFact::unknown(DynamicReason::DynamicDispatch),
    };
    finish_fixed(entry, request, output, diagnostics)
}
pub(in super::super) const VALUES_ENTRY: BuiltinCatalogEntry = super::super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.values",
    BuiltinDocumentation {
        title: Some("dictionary.values"),
        slug: Some("dictionary.values"),
        summary: "List values in key insertion order.",
        description: "Use the cell option for a column of cells.",
        keywords: &["dictionary", "values"],
        related: &["dictionary", "dictionary.keys"],
        sections: &[],
        examples: &[example(
            "dictionary-values",
            "List values in key insertion order",
            r#"d = dictionary([1 2],[10 20]); v = values(d);"#,
            "assert(isequal(v, [10;20]));",
        )],
        links: &[
            link(
                "MathWorks dictionary values reference",
                "https://www.mathworks.com/help/matlab/ref/dictionary.values.html",
            ),
            IMPLEMENTATION,
        ],
        ..KEYS_DOCUMENTATION
    },
    &descriptor(&[
        BuiltinSignatureDescriptor {
            label: "v = values(d)",
            inputs: &[D],
            outputs: &[param("v", "List values in key insertion order.")],
        },
        BuiltinSignatureDescriptor {
            label: "v = values(d, \"cell\")",
            inputs: &[D, param("\"cell\"", "Return a cell column.")],
            outputs: &[param("v", "List values in key insertion order.")],
        },
    ]),
    dictionary_method_inference,
    false,
    &[],
);
pub(in super::super) const LOOKUP_ENTRY: BuiltinCatalogEntry = super::super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.lookup",
    BuiltinDocumentation {
        title: Some("dictionary.lookup"),
        slug: Some("dictionary.lookup"),
        summary: "Look up values by key.",
        description: "Supply FallbackValue to replace missing results. Without it a missing key raises an error.",
        keywords: &["dictionary", "lookup"],
        related: &["dictionary", "dictionary.keys"],
        sections: &[],
        examples: &[example(
            "dictionary-lookup",
            "Look up values by key",
            r#"d = dictionary([1 2],[10 20]); v = lookup(d,[2 3],"FallbackValue",0);"#,
            "assert(isequal(v,[20 0]));",
        )],
        links: &[
            link(
                "MathWorks dictionary lookup reference",
                "https://www.mathworks.com/help/matlab/ref/dictionary.lookup.html",
            ),
            IMPLEMENTATION,
        ],
        ..KEYS_DOCUMENTATION
    },
    &descriptor(&[
        BuiltinSignatureDescriptor {
            label: "v = lookup(d, keys)",
            inputs: &[D, QUERY],
            outputs: &[param("v", "Look up values by key.")],
        },
        BuiltinSignatureDescriptor {
            label: "v = lookup(d, keys, \"FallbackValue\", fallback)",
            inputs: &[
                D,
                QUERY,
                param("FallbackValue", "Option name."),
                param("fallback", "Scalar for absent keys."),
            ],
            outputs: &[param("v", "Look up values by key.")],
        },
    ]),
    dictionary_method_inference,
    false,
    &[],
);
pub(in super::super) const INSERT_ENTRY: BuiltinCatalogEntry = super::super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.insert",
    BuiltinDocumentation {
        title: Some("dictionary.insert"),
        slug: Some("dictionary.insert"),
        summary: "Add or replace dictionary entries.",
        description: "Set Overwrite to false to retain the existing values of duplicate keys.",
        keywords: &["dictionary", "insert"],
        related: &["dictionary", "dictionary.keys"],
        sections: &[],
        examples: &[example(
            "dictionary-insert",
            "Add or replace dictionary entries",
            r#"d = dictionary([1 2],[10 20]); d = insert(d,[2 3],[25 30],"Overwrite",false);"#,
            "assert(d(2)==20 && d(3)==30);",
        )],
        links: &[
            link(
                "MathWorks dictionary insert reference",
                "https://www.mathworks.com/help/matlab/ref/dictionary.insert.html",
            ),
            IMPLEMENTATION,
        ],
        ..KEYS_DOCUMENTATION
    },
    &descriptor(&[
        BuiltinSignatureDescriptor {
            label: "d = insert(d, keys, values)",
            inputs: &[D, QUERY, param("values", "Values for the supplied keys.")],
            outputs: &[D],
        },
        BuiltinSignatureDescriptor {
            label: "d = insert(d, keys, values, \"Overwrite\", flag)",
            inputs: &[
                D,
                QUERY,
                param("values", "Values for the supplied keys."),
                param("Overwrite", "Option name."),
                param("flag", "Logical overwrite flag."),
            ],
            outputs: &[D],
        },
    ]),
    dictionary_method_inference,
    false,
    &[],
);
pub(in super::super) const REMOVE_ENTRY: BuiltinCatalogEntry = super::super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.remove",
    BuiltinDocumentation {
        title: Some("dictionary.remove"),
        slug: Some("dictionary.remove"),
        summary: "Remove entries by key.",
        description: "The returned dictionary retains the order of the remaining entries.",
        keywords: &["dictionary", "remove"],
        related: &["dictionary", "dictionary.keys"],
        sections: &[],
        examples: &[example(
            "dictionary-remove",
            "Remove entries by key",
            r#"d = dictionary([1 2],[10 20]); d = remove(d,1);"#,
            "assert(numEntries(d)==1 && d(2)==20);",
        )],
        links: &[
            link(
                "MathWorks dictionary remove reference",
                "https://www.mathworks.com/help/matlab/ref/dictionary.remove.html",
            ),
            IMPLEMENTATION,
        ],
        ..KEYS_DOCUMENTATION
    },
    &descriptor(&[BuiltinSignatureDescriptor {
        label: "d = remove(d, keys)",
        inputs: &[D, QUERY],
        outputs: &[D],
    }]),
    dictionary_method_inference,
    false,
    &[],
);
pub(in super::super) const ENTRIES_ENTRY: BuiltinCatalogEntry = super::super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.entries",
    BuiltinDocumentation {
        title: Some("dictionary.entries"),
        slug: Some("dictionary.entries"),
        summary: "List key and value pairs.",
        description: "The default table contains Key and Value columns. Request cell or struct to change the output format.",
        keywords: &["dictionary", "entries"],
        related: &["dictionary", "dictionary.keys"],
        sections: &[],
        examples: &[example(
            "dictionary-entries",
            "List key and value pairs",
            r#"d = dictionary([1 2],[10 20]); t = entries(d);"#,
            "assert(isequal(t.Key,[1;2]) && isequal(t.Value,[10;20]));",
        )],
        links: &[
            link(
                "MathWorks dictionary entries reference",
                "https://www.mathworks.com/help/matlab/ref/dictionary.entries.html",
            ),
            IMPLEMENTATION,
        ],
        ..KEYS_DOCUMENTATION
    },
    &descriptor(&[
        BuiltinSignatureDescriptor {
            label: "t = entries(d)",
            inputs: &[D],
            outputs: &[param("t", "List key and value pairs.")],
        },
        BuiltinSignatureDescriptor {
            label: "t = entries(d, format)",
            inputs: &[D, param("format", "table, cell or struct.")],
            outputs: &[param("t", "List key and value pairs.")],
        },
    ]),
    dictionary_method_inference,
    false,
    &[],
);

fn configuration_inference(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = vec![];
    let outputs = if entry.identity.name == "configureDictionary" {
        if request.arguments.len() != 2 {
            diagnostics.push(argument_error(
                "RM-OBJECT-FUNCTION-ARITY",
                "configureDictionary requires key and value types",
                0,
            ));
        }
        vec![ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(standard::DICTIONARY.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(false),
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        )]
    } else {
        diagnostics = receiver_diagnostics(request, standard::DICTIONARY, 1..=1);
        if entry.identity.name == "dictionary.types" {
            vec![
                ValueFact::proven(
                    ValueKindFact::String,
                    ShapeFact::Scalar,
                    StorageFact::Scalar
                );
                2
            ]
        } else {
            vec![ValueFact::proven(
                ValueKindFact::Logical,
                ShapeFact::Scalar,
                StorageFact::Scalar,
            )]
        }
    };
    crate::catalog::inference::finish_fixed_outputs(entry, request, outputs, diagnostics)
}

pub(in super::super) const CONFIGURE_ENTRY: BuiltinCatalogEntry = super::super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "configureDictionary",
    BuiltinDocumentation {
        title: Some("configureDictionary"),
        slug: Some("configureDictionary"),
        summary: "Create an empty dictionary with specified key and value types.",
        description:
            "Numeric, logical, string and cell types are supported. The char type selects string.",
        keywords: &["dictionary", "configureDictionary"],
        related: &["dictionary"],
        sections: &[],
        examples: &[example(
            "dictionary-configure",
            "Create an empty dictionary with specified key and value types.",
            r#"d=configureDictionary("string","double");"#,
            r#"assert(numEntries(d)==0 && isConfigured(d));"#,
        )],
        links: &[
            link(
                "MathWorks configureDictionary reference",
                "https://www.mathworks.com/help/matlab/ref/dictionary.configuredictionary.html",
            ),
            IMPLEMENTATION,
        ],
        ..KEYS_DOCUMENTATION
    },
    &BuiltinDescriptor {
        completion_policy: BuiltinCompletionPolicy::Public,
        ..descriptor(&[BuiltinSignatureDescriptor {
            label: "d = configureDictionary(keyType,valueType)",
            inputs: &[
                param("keyType", "Key class name."),
                param("valueType", "Value class name."),
            ],
            outputs: &[D],
        }])
    },
    configuration_inference,
    false,
    &[],
);

pub(in super::super) const CONFIGURED_ENTRY: BuiltinCatalogEntry = super::super::entry(
    BuiltinCatalogProvenance::new(file!(), module_path!()),
    "dictionary.isConfigured",
    BuiltinDocumentation {
        title: Some("dictionary.isConfigured"),
        slug: Some("dictionary.isConfigured"),
        summary: "Check whether a dictionary has assigned key and value types.",
        description: "An empty dictionary may still have assigned types.",
        keywords: &["dictionary", "dictionary.isConfigured"],
        related: &["dictionary"],
        sections: &[],
        examples: &[example(
            "dictionary-configured",
            "Check whether a dictionary has assigned key and value types.",
            r#"d=configureDictionary("string","double");"#,
            r#"assert(isConfigured(d) && ~isConfigured(dictionary()));"#,
        )],
        links: &[
            link(
                "MathWorks dictionary.isConfigured reference",
                "https://www.mathworks.com/help/matlab/ref/dictionary.isconfigured.html",
            ),
            IMPLEMENTATION,
        ],
        ..KEYS_DOCUMENTATION
    },
    &BuiltinDescriptor {
        completion_policy: BuiltinCompletionPolicy::MethodOnly,
        ..descriptor(&[BuiltinSignatureDescriptor {
            label: "tf = isConfigured(d)",
            inputs: &[D],
            outputs: &[TF],
        }])
    },
    configuration_inference,
    false,
    &[],
);

pub(in super::super) const TYPES_ENTRY:BuiltinCatalogEntry=super::super::entry(
    BuiltinCatalogProvenance::new(file!(),module_path!()),"dictionary.types",
    BuiltinDocumentation{
        title:Some("dictionary.types"),slug:Some("dictionary.types"),summary:"Return the key and value types of a dictionary.",description:"Request one output for the key type. An unconfigured dictionary returns missing strings.",
        keywords:&["dictionary","dictionary.types"],related:&["dictionary"],
        sections:&[],examples:&[example("dictionary-types","Return the key and value types of a dictionary.",r#"d=configureDictionary("string","double");"#,r#"[k,v]=types(d); assert(k=="string" && v=="double");"#)],
        links:&[link("MathWorks dictionary.types reference","https://www.mathworks.com/help/matlab/ref/dictionary.types.html"),IMPLEMENTATION],
        ..KEYS_DOCUMENTATION
    },
    &BuiltinDescriptor{completion_policy:BuiltinCompletionPolicy::MethodOnly,..descriptor(&[BuiltinSignatureDescriptor{label:"[keyType,valueType] = types(d)",inputs:&[D],outputs:&[param("keyType","Key class name."),param("valueType","Value class name.")]}])},
    configuration_inference,false,&[]
);
