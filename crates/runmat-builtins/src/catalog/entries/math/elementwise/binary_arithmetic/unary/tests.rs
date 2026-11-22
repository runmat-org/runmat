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
