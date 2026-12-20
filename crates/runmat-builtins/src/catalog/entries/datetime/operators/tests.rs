use super::*;
use runmat_types::*;
use std::collections::BTreeMap;
const OPERATIONS: [DatetimeBinaryOperation; 8] = [
    DatetimeBinaryOperation::Eq,
    DatetimeBinaryOperation::Ne,
    DatetimeBinaryOperation::Lt,
    DatetimeBinaryOperation::Le,
    DatetimeBinaryOperation::Gt,
    DatetimeBinaryOperation::Ge,
    DatetimeBinaryOperation::Plus,
    DatetimeBinaryOperation::Minus,
];
fn object(class: StaticClassIdentity, shape: ShapeFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties: BTreeMap::new(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        shape,
        StorageFact::Opaque,
    )
}
fn ordinary_rhs(op: DatetimeBinaryOperation, shape: ShapeFact) -> ValueFact {
    if op.is_comparison() {
        inference::datetime(shape)
    } else {
        number(shape)
    }
}
fn number(shape: ShapeFact) -> ValueFact {
    ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        shape,
        StorageFact::Dense,
    )
}
fn call(
    operation: DatetimeBinaryOperation,
    arguments: Vec<ValueFact>,
    count: usize,
) -> CallInference {
    let request = CallRequest {
        arguments,
        literals: LiteralContext::default(),
        outputs: OutputSelection::new(RequestedOutputCount::Exactly(count)),
    };
    let entry = operation.catalog_entry();
    match operation {
        DatetimeBinaryOperation::Eq => inference::infer_eq(&request, entry),
        DatetimeBinaryOperation::Ne => inference::infer_ne(&request, entry),
        DatetimeBinaryOperation::Lt => inference::infer_lt(&request, entry),
        DatetimeBinaryOperation::Le => inference::infer_le(&request, entry),
        DatetimeBinaryOperation::Gt => inference::infer_gt(&request, entry),
        DatetimeBinaryOperation::Ge => inference::infer_ge(&request, entry),
        DatetimeBinaryOperation::Plus => inference::infer_plus(&request, entry),
        DatetimeBinaryOperation::Minus => inference::infer_minus(&request, entry),
    }
}
#[test]
fn method_inventory_default_contracts_documentation_and_class_declaration_are_joined() {
    let declaration = standard_class_declaration(&standard::DATETIME.owned()).unwrap();
    assert_eq!(ENTRIES.len(), 8);
    for operation in OPERATIONS {
        let entry = operation.catalog_entry();
        assert!(declaration
            .methods
            .iter()
            .any(|method| method.callable.display_name().as_deref() == Some(operation.name())));
        assert_eq!(
            entry.descriptor.completion_policy,
            BuiltinCompletionPolicy::MethodOnly
        );
        assert_eq!(
            entry.documentation.authority,
            BuiltinDocumentationAuthority::Catalog
        );
        assert_eq!(entry.documentation.examples.len(), 2);
        assert!(entry.documentation.examples.iter().all(|example| matches!(
            example.verification,
            BuiltinExampleVerification::Assertions { .. }
        )));
        let arguments = vec![
            object(standard::DATETIME, ShapeFact::Scalar),
            ordinary_rhs(operation, ShapeFact::Scalar),
        ];
        for count in [0, 1, 2] {
            let result = call(operation, arguments.clone(), count);
            assert_eq!(result.diagnostics.is_empty(), count <= 1);
            assert_eq!(result.effects, entry.contract.effect_set());
            if count == 1 {
                assert_eq!(result.outputs[0].residency, ResidencyFact::Host);
            }
        }
        assert!(!call(operation, vec![], 1).diagnostics.is_empty());
    }
}
#[test]
fn operation_specific_rhs_classes_and_logical_comparison_results_are_proven_without_name_dispatch()
{
    let scalar = ShapeFact::Scalar;
    for operation in OPERATIONS {
        let lhs = inference::datetime(scalar.clone());
        for (rhs_class, allowed, comparison) in [
            (
                standard::DATETIME,
                operation != DatetimeBinaryOperation::Plus,
                operation.is_comparison(),
            ),
            (standard::DURATION, !operation.is_comparison(), false),
            (
                standard::CALENDAR_DURATION,
                !operation.is_comparison(),
                false,
            ),
        ] {
            let rhs = if rhs_class == standard::DATETIME {
                inference::datetime(scalar.clone())
            } else {
                object(rhs_class, scalar.clone())
            };
            let result = call(operation, vec![lhs.clone(), rhs], 1);
            assert_eq!(result.diagnostics.is_empty(), allowed);
            if allowed {
                if comparison {
                    assert_eq!(result.outputs[0].kind, ValueKindFact::Logical);
                } else {
                    let ValueKindFact::Object(object) = &result.outputs[0].kind else {
                        panic!("datetime output")
                    };
                    if rhs_class == standard::DATETIME {
                        // Elapsed time between two datetimes is a duration.
                        assert_eq!(object.runtime_class, Some(standard::DURATION.owned()));
                        continue;
                    }
                    assert_eq!(object.runtime_class, Some(standard::DATETIME.owned()));
                    assert_eq!(
                        object.properties[DATETIME_SERIAL_PROPERTY]
                            .numeric()
                            .unwrap()
                            .class,
                        NumericClass::Double
                    );
                }
            }
        }
        let unknown = ValueFact::unknown(DynamicReason::RuntimeValue);
        let result = call(operation, vec![lhs, unknown], 1);
        if operation == DatetimeBinaryOperation::Minus {
            assert_eq!(result.outputs[0].kind, ValueKindFact::Unknown);
        }
    }

    fn zoned(shape: ShapeFact) -> ValueFact {
        let mut value = object(standard::DATETIME, shape.clone());
        let ValueKindFact::Object(object) = &mut value.kind else {
            unreachable!()
        };
        object.properties_complete = true;
        for name in ["Format", standard::DATETIME_TIME_ZONE_PROPERTY] {
            object
                .properties
                .insert(name.into(), ValueFact::scalar(ValueKindFact::String));
        }
        for (field, class) in [
            (
                standard::DATETIME_INSTANT_SECONDS_PROPERTY,
                NumericClass::Int64,
            ),
            (
                standard::DATETIME_INSTANT_NANOS_PROPERTY,
                NumericClass::UInt32,
            ),
        ] {
            object.properties.insert(
                field.into(),
                ValueFact::proven(
                    ValueKindFact::Numeric(NumericFact {
                        class,
                        domain: NumericDomain::Real,
                    }),
                    shape.clone(),
                    StorageFact::Dense,
                ),
            );
        }
        value
    }

    let shape = ShapeFact::from(vec![Some(2), Some(0), Some(3)]);
    let civil = inference::datetime(shape.clone());
    let zoned_array = zoned(shape.clone());
    let zoned_scalar = zoned(scalar.clone());
    let incomplete = object(standard::DATETIME, shape.clone());
    let unproven = |test: &dyn Fn(&mut ValueFact, &mut ObjectFact)| {
        let mut value = zoned_scalar.clone();
        let ValueKindFact::Object(mut object) =
            std::mem::replace(&mut value.kind, ValueKindFact::Unknown)
        else {
            unreachable!()
        };
        test(&mut value, &mut object);
        value.kind = ValueKindFact::Object(object);
        value
    };
    let no_zone = unproven(&|_, object| {
        object
            .properties
            .remove(standard::DATETIME_TIME_ZONE_PROPERTY);
    });
    let plane = standard::DATETIME_INSTANT_SECONDS_PROPERTY;
    let wrong_shape = unproven(&|_, object| {
        object.properties.get_mut(plane).unwrap().shape = shape.clone();
    });
    let unknown_shape = unproven(&|_, object| {
        object.properties.get_mut(plane).unwrap().shape = ShapeFact::Unknown;
    });
    let unknown_storage = unproven(&|_, object| {
        object.properties.get_mut(plane).unwrap().storage = StorageFact::Unknown;
    });
    let unknown_residency = unproven(&|_, object| {
        object.properties.get_mut(plane).unwrap().residency = ResidencyFact::Unknown;
    });
    let unknown_properties = unproven(&|_, object| object.properties_complete = false);
    let mut partial = zoned_scalar.clone();
    let ValueKindFact::Object(partial_object) = &mut partial.kind else {
        unreachable!()
    };
    partial_object
        .properties
        .remove(standard::DATETIME_INSTANT_NANOS_PROPERTY);
    let civil_scalar = inference::datetime(scalar.clone());
    let numeric_scalar = number(scalar);
    let logical_scalar = ValueFact::scalar(ValueKindFact::Logical);
    for operation in OPERATIONS
        .into_iter()
        .filter(|operation| operation.is_comparison())
    {
        for invalid in [&numeric_scalar, &logical_scalar] {
            assert!(!call(operation, vec![civil.clone(), invalid.clone()], 1)
                .diagnostics
                .is_empty());
        }
        for (lhs, rhs, expected) in [
            (&incomplete, &partial, ValueKindFact::Unknown),
            (&incomplete, &zoned_scalar, ValueKindFact::Unknown),
            (&zoned_array, &partial, ValueKindFact::Unknown),
            (&civil, &partial, ValueKindFact::Unknown),
            (&civil, &zoned_scalar, ValueKindFact::Unknown),
            (&zoned_array, &no_zone, ValueKindFact::Unknown),
            (&zoned_array, &wrong_shape, ValueKindFact::Unknown),
            (&zoned_array, &unknown_shape, ValueKindFact::Unknown),
            (&zoned_array, &unknown_storage, ValueKindFact::Unknown),
            (&zoned_array, &unknown_residency, ValueKindFact::Unknown),
            (&zoned_array, &unknown_properties, ValueKindFact::Unknown),
            (&zoned_array, &zoned_scalar, ValueKindFact::Logical),
            (&civil, &civil_scalar, ValueKindFact::Logical),
            (
                &civil,
                &ValueFact::scalar(ValueKindFact::String),
                ValueKindFact::Logical,
            ),
        ] {
            let result = call(operation, vec![lhs.clone(), rhs.clone()], 1);
            assert!(result.diagnostics.is_empty());
            assert_eq!(result.outputs[0].kind, expected);
            assert_eq!(result.outputs[0].shape, shape);
            assert_eq!(result.outputs[0].residency, ResidencyFact::Host);
        }
    }
}
#[test]
fn scalar_or_exact_full_geometry_includes_empty_low_rank_and_rejects_general_broadcasting() {
    for operation in OPERATIONS {
        for dims in [
            vec![Some(0), Some(5)],
            vec![Some(2), Some(0), Some(3)],
            vec![Some(3)],
        ] {
            let shape = ShapeFact::from(dims);
            let lhs = object(standard::DATETIME, shape.clone());
            let result = call(
                operation,
                vec![lhs.clone(), ordinary_rhs(operation, ShapeFact::Scalar)],
                1,
            );
            assert!(result.diagnostics.is_empty());
            assert_eq!(result.outputs[0].shape, shape);
            let result = call(
                operation,
                vec![lhs, ordinary_rhs(operation, shape.clone())],
                1,
            );
            assert!(result.diagnostics.is_empty());
            assert_eq!(result.outputs[0].shape, shape);
        }
        let result = call(
            operation,
            vec![
                object(standard::DATETIME, ShapeFact::from(vec![Some(2), Some(1)])),
                number(ShapeFact::from(vec![Some(1), Some(3)])),
            ],
            1,
        );
        assert!(!result.diagnostics.is_empty());
        let mut resident = number(ShapeFact::Scalar);
        resident.residency = ResidencyFact::Device { provider: None };
        assert!(!call(
            operation,
            vec![object(standard::DATETIME, ShapeFact::Scalar), resident],
            1
        )
        .diagnostics
        .is_empty());
    }
}

#[test]
fn authoritative_payload_shape_sparse_rejection_and_exact_integer_literal_bounds_are_not_erased() {
    for operation in OPERATIONS {
        let shape = ShapeFact::from(vec![Some(2), Some(0), Some(3)]);
        let mut lhs = object(standard::DATETIME, ShapeFact::Unknown);
        let ValueKindFact::Object(object) = &mut lhs.kind else {
            unreachable!()
        };
        object
            .properties
            .insert(DATETIME_SERIAL_PROPERTY.into(), number(shape.clone()));
        let result = call(
            operation,
            vec![lhs, ordinary_rhs(operation, ShapeFact::Scalar)],
            1,
        );
        assert!(result.diagnostics.is_empty());
        assert_eq!(result.outputs[0].shape, shape);
        let mut sparse = number(ShapeFact::Scalar);
        sparse.storage = StorageFact::Sparse;
        assert!(!call(
            operation,
            vec![inference::datetime(ShapeFact::Scalar), sparse],
            1
        )
        .diagnostics
        .is_empty());
    }
    let mut integer = number(ShapeFact::Scalar);
    integer.kind = ValueKindFact::Numeric(NumericFact {
        class: NumericClass::UInt64,
        domain: NumericDomain::Real,
    });
    let request = CallRequest {
        arguments: vec![inference::datetime(ShapeFact::Scalar), integer],
        literals: LiteralContext {
            literal_args: vec![
                LiteralValue::Unknown,
                LiteralValue::Integer {
                    text: u64::MAX.to_string(),
                    class: NumericClass::UInt64,
                },
            ],
        },
        outputs: OutputSelection::default(),
    };
    assert!(
        !inference::infer_plus(&request, &DATETIME_PLUS_CATALOG_ENTRY)
            .diagnostics
            .is_empty()
    );
}
