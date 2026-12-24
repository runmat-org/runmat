use super::*;
use runmat_types::*;

fn call(arguments: Vec<ValueFact>, outputs: usize) -> CallRequest {
    CallRequest {
        arguments,
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
    }
}

fn receiver(class: StaticClassIdentity) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    )
}

fn path() -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Struct(StructFact::array(
            Default::default(),
            false,
            Vec::new(),
            false,
        )),
        ShapeFact::Unknown,
        StorageFact::Opaque,
    )
}

#[test]
fn methods_have_distinct_canonical_bindings_and_signatures() {
    let operations = [
        CategoryOperation::Count,
        CategoryOperation::Rename,
        CategoryOperation::Remove,
        CategoryOperation::Add,
        CategoryOperation::Merge,
        CategoryOperation::Reorder,
    ];
    let dictionary_configuration = [
        object_functions::CONFIGURE_ENTRY.identity,
        object_functions::CONFIGURED_ENTRY.identity,
        object_functions::TYPES_ENTRY.identity,
    ];
    assert_eq!(
        ENTRIES.len(),
        28 + operations.len() + dictionary_configuration.len()
    );
    for identity in dictionary_configuration {
        assert_eq!(ENTRIES.iter().filter(|e| e.identity == identity).count(), 1);
    }
    for op in operations {
        let entry = op.entry();
        assert!(ENTRIES
            .iter()
            .any(|candidate| candidate.identity == entry.identity));
        for form in entry.descriptor.signatures {
            let mut args = vec![ValueFact::unknown(DynamicReason::RuntimeValue); form.inputs.len()];
            args[0] = receiver(standard::CATEGORICAL);
            assert!(op
                .infer(&call(args.clone(), 1), entry)
                .diagnostics
                .is_empty());
            args[0] = receiver(standard::NOMINAL);
            assert!(!op.infer(&call(args, 1), entry).diagnostics.is_empty());
        }
        assert!(!op.accepts(0, None));
        assert!(!op.accepts(5, None));
    }
    assert!(!CategoryOperation::Add.accepts(4, Some("Beside")));
    for entry in ENTRIES {
        assert_eq!(entry.bindings, &REQUIRED_DEFAULT_BINDING);
        assert_eq!(
            entry.documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(
            entry.descriptor.completion_policy,
            if entry.identity == object_functions::CONFIGURE_ENTRY.identity
                || entry.identity == nominal::ISLEVEL_ENTRY.identity
                || entry.identity == categorical::CATEGORIES_ENTRY.identity
                || operations
                    .iter()
                    .any(|op| op.entry().identity == entry.identity)
            {
                BuiltinCompletionPolicy::Public
            } else {
                BuiltinCompletionPolicy::MethodOnly
            }
        );
        // keys, isKey, numEntries and isundefined are documented in their
        // MATLAB function form, e.g. `k = keys(d)`.
        let function_form = dictionary_configuration.contains(&entry.identity)
            || [
                object_functions::KEYS_ENTRY.identity,
                object_functions::VALUES_ENTRY.identity,
                object_functions::LOOKUP_ENTRY.identity,
                object_functions::INSERT_ENTRY.identity,
                object_functions::REMOVE_ENTRY.identity,
                object_functions::ENTRIES_ENTRY.identity,
                object_functions::ISKEY_ENTRY.identity,
                object_functions::NUMENTRIES_ENTRY.identity,
                object_functions::ISUNDEFINED_ENTRY.identity,
            ]
            .contains(&entry.identity);
        let expected = if function_form {
            let method = entry.identity.name.rsplit('.').next().unwrap_or_default();
            format!(" {method}(")
        } else {
            entry.identity.name.to_string()
        };
        assert!(
            entry.descriptor.signatures[0].label.contains(&expected),
            "{}",
            entry.identity.name
        );
        assert!(entry.documentation.examples.iter().all(|example| matches!(
            example.verification,
            BuiltinExampleVerification::Assertions { .. }
        )));
    }
}

#[test]
fn read_paths_remain_dynamic_and_assignment_keeps_only_known_class() {
    for (read, write, class) in [
        (
            &table_subsref::ENTRY,
            &table_subsasgn::ENTRY,
            standard::TABLE,
        ),
        (
            &dictionary_subsref::ENTRY,
            &dictionary_subsasgn::ENTRY,
            standard::DICTIONARY,
        ),
    ] {
        let input = receiver(class);
        let read_result = infer_catalog_call(read, &call(vec![input.clone(), path()], 1));
        assert!(read_result.diagnostics.is_empty());
        assert_eq!(read_result.outputs[0].kind, ValueKindFact::Unknown);
        assert_eq!(read_result.outputs[0].residency, ResidencyFact::Unknown);

        let write_result = infer_catalog_call(
            write,
            &call(
                vec![
                    input,
                    path(),
                    ValueFact::unknown(DynamicReason::RuntimeValue),
                ],
                1,
            ),
        );
        assert!(write_result.diagnostics.is_empty());
        let ValueKindFact::Object(object) = &write_result.outputs[0].kind else {
            panic!("assignment should preserve known receiver class");
        };
        assert_eq!(object.runtime_class, Some(class.owned()));
        assert!(object.properties.is_empty());
        assert!(!object.properties_complete);
        assert_eq!(write_result.outputs[0].shape, ShapeFact::Scalar);
    }
}

#[test]
fn unknown_and_invalid_inputs_do_not_produce_invented_output_facts() {
    for entry in ENTRIES.iter().copied().filter(|entry| {
        entry.identity.name.ends_with("subsref") || entry.identity.name.ends_with("subsasgn")
    }) {
        let assignment = entry.identity.name.ends_with("subsasgn");
        let mut unknown_args = vec![ValueFact::unknown(DynamicReason::RuntimeValue), path()];
        if assignment {
            unknown_args.push(ValueFact::unknown(DynamicReason::RuntimeValue));
        }
        let unknown = infer_catalog_call(entry, &call(unknown_args, 1));
        assert_eq!(unknown.outputs[0].kind, ValueKindFact::Unknown);
        assert!(!infer_catalog_call(entry, &call(Vec::new(), 1))
            .diagnostics
            .is_empty());

        let class = if entry.identity.name.starts_with("table.") {
            standard::TABLE
        } else if entry.identity.name.starts_with("nominal.") {
            standard::NOMINAL
        } else if entry.identity.name.starts_with("categorical.") {
            standard::CATEGORICAL
        } else {
            standard::DICTIONARY
        };
        let mut invalid_args = vec![
            receiver(class),
            ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })),
        ];
        if assignment {
            invalid_args.push(ValueFact::scalar(ValueKindFact::String));
        }
        let invalid = infer_catalog_call(entry, &call(invalid_args, 1));
        assert!(invalid
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "RM-TABULAR-SUBSCRIPT-PATH"));
        assert!(!infer_catalog_call(entry, &call(vec![receiver(class)], 1))
            .diagnostics
            .is_empty());
    }
}

#[test]
fn nominal_labels_are_cell_character_rows_and_general_paths_remain_unknown() {
    let labels = infer_catalog_call(
        &nominal::GETLABELS_ENTRY,
        &call(vec![receiver(standard::NOMINAL)], 1),
    );
    assert!(labels.diagnostics.is_empty());
    assert_eq!(
        labels.outputs[0].shape,
        ShapeFact::from(vec![Some(1), None])
    );
    let ValueKindFact::Cell(cell) = &labels.outputs[0].kind else {
        panic!("cell labels")
    };
    assert_eq!(cell.element.kind, ValueKindFact::Character);
    assert_eq!(cell.element.shape, ShapeFact::from(vec![Some(1), None]));
    assert!(!cell.elements_complete);
    let levels = infer_catalog_call(
        &nominal::GETLEVELS_ENTRY,
        &call(vec![receiver(standard::NOMINAL)], 1),
    );
    assert!(levels.diagnostics.is_empty());
    assert_eq!(
        levels.outputs[0].shape,
        ShapeFact::from(vec![Some(1), None])
    );
    assert!(
        matches!(&levels.outputs[0].kind, ValueKindFact::Object(object)
        if object.runtime_class == Some(standard::NOMINAL.owned()))
    );
    let dimension = |class| {
        ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
            class,
            domain: NumericDomain::Real,
        }))
    };
    let counts = infer_catalog_call(
        &nominal::LEVELCOUNTS_ENTRY,
        &call(
            vec![receiver(standard::NOMINAL), dimension(NumericClass::Single)],
            1,
        ),
    );
    assert!(counts.diagnostics.is_empty());
    assert_eq!(
        counts.outputs[0].kind,
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        })
    );
    for args in [
        vec![receiver(standard::CATEGORICAL)],
        vec![receiver(standard::NOMINAL), dimension(NumericClass::Int8)],
    ] {
        assert!(
            !infer_catalog_call(&nominal::LEVELCOUNTS_ENTRY, &call(args, 1))
                .diagnostics
                .is_empty()
        );
    }
    let mut labels = ValueFact::scalar(ValueKindFact::String);
    labels.shape = ShapeFact::from(vec![Some(1), Some(3)]);
    let membership = infer_catalog_call(
        &nominal::ISLEVEL_ENTRY,
        &call(vec![labels.clone(), receiver(standard::NOMINAL)], 1),
    );
    assert!(membership.diagnostics.is_empty());
    assert_eq!(membership.outputs[0].shape, labels.shape);
    assert_eq!(membership.outputs[0].kind, ValueKindFact::Logical);
    assert!(!infer_catalog_call(
        &nominal::ISLEVEL_ENTRY,
        &call(vec![receiver(standard::NOMINAL), labels.clone()], 1)
    )
    .diagnostics
    .is_empty());
    let mut input = receiver(standard::NOMINAL);
    input.shape = ShapeFact::from(vec![Some(2), Some(4)]);
    let dropped = infer_catalog_call(
        &nominal::DROPLEVELS_ENTRY,
        &call(vec![input.clone(), labels], 1),
    );
    assert!(dropped.diagnostics.is_empty());
    assert_eq!(dropped.outputs[0].shape, input.shape);
    let args = vec![input.clone(), ValueFact::scalar(ValueKindFact::String)];
    for entry in [&nominal::ADDLEVELS_ENTRY, &nominal::SETLABELS_ENTRY] {
        let changed = infer_catalog_call(entry, &call(args.clone(), 1));
        assert!(changed.diagnostics.is_empty());
        assert_eq!(changed.outputs[0].shape, input.shape);
    }
    let mut subset = args.clone();
    subset.push(ValueFact::scalar(ValueKindFact::Character));
    assert!(
        infer_catalog_call(&nominal::SETLABELS_ENTRY, &call(subset.clone(), 1))
            .diagnostics
            .is_empty()
    );
    assert!(
        !infer_catalog_call(&nominal::ADDLEVELS_ENTRY, &call(subset, 1))
            .diagnostics
            .is_empty()
    );
    assert!(!infer_catalog_call(
        &nominal::GETLABELS_ENTRY,
        &call(vec![receiver(standard::CATEGORICAL)], 1)
    )
    .diagnostics
    .is_empty());
    assert!(
        !infer_catalog_call(&nominal::GETLABELS_ENTRY, &call(vec![], 1))
            .diagnostics
            .is_empty()
    );
    assert!(!infer_catalog_call(
        &nominal::GETLABELS_ENTRY,
        &call(vec![receiver(standard::NOMINAL)], 2)
    )
    .diagnostics
    .is_empty());
    let selected = infer_catalog_call(
        &nominal::SUBSREF_ENTRY,
        &call(vec![receiver(standard::NOMINAL), path()], 1),
    );
    assert!(selected.diagnostics.is_empty());
    assert_eq!(selected.outputs[0].kind, ValueKindFact::Unknown);
    let mut nominal = receiver(standard::NOMINAL);
    nominal.shape = ShapeFact::from(vec![Some(0), Some(3)]);
    let mask = infer_catalog_call(&nominal::ISUNDEFINED_ENTRY, &call(vec![nominal], 1));
    assert!(mask.diagnostics.is_empty());
    assert_eq!(mask.outputs[0].kind, ValueKindFact::Logical);
    assert_eq!(
        mask.outputs[0].shape,
        ShapeFact::from(vec![Some(0), Some(3)])
    );
}

#[test]
fn table_indexing_admits_timetable_receiver_without_changing_its_identity() {
    let result = infer_catalog_call(
        &table_subsasgn::ENTRY,
        &call(
            vec![
                receiver(standard::TIMETABLE),
                path(),
                ValueFact::scalar(ValueKindFact::String),
            ],
            1,
        ),
    );
    assert!(result.diagnostics.is_empty());
    let ValueKindFact::Object(object) = &result.outputs[0].kind else {
        panic!("expected timetable");
    };
    assert_eq!(object.runtime_class, Some(standard::TIMETABLE.owned()));
    assert!(!infer_catalog_call(
        &dictionary_subsref::ENTRY,
        &call(vec![receiver(standard::TABLE), path()], 1),
    )
    .diagnostics
    .is_empty());
}
