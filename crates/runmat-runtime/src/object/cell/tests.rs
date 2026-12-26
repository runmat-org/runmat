use super::{expand_cell_indices, map_cell_shape_error, resolve_cell_assignment_positions};
use runmat_value::{CellArray, IntegerStorage, Tensor, Value};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn cell_index_and_deletion_preserve_rank_boundaries() {
    let cell = || CellArray::new(vec![Value::Num(10.0), Value::Num(20.0)], 1, 2).unwrap();
    for shape in [vec![], vec![1]] {
        let index = Value::Tensor(Tensor::new(vec![2.0], shape).unwrap());
        assert_eq!(
            expand_cell_indices(&cell(), &[index]).unwrap(),
            vec![Value::Num(20.0)]
        );
    }
    let scalar_rhs = Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap());
    let Value::Cell(result) =
        super::assign_cell_paren_with_policy(cell(), &[1], &scalar_rhs, true).unwrap()
    else {
        panic!("expected cell after deletion");
    };
    assert_eq!(result.data(), &[Value::Num(20.0)]);
    let vector_rhs = Value::Tensor(Tensor::new(vec![7.0], vec![1]).unwrap());
    let error = super::assign_cell_paren_with_policy(cell(), &[1], &vector_rhs, true).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:DeletionRequiresEmptyRhs"));
}

#[test]
fn cell_shape_error_mapping_reports_identifier() {
    let err = map_cell_shape_error("cell creation", "invalid shape");
    assert_eq!(err.identifier(), Some("RunMat:ShapeMismatch"));
}

#[test]
fn assign_cell_value_linear_growth_records_write_barrier() {
    let cell = CellArray::new(Vec::new(), 0, 0).expect("empty cell");
    let mut writes = Vec::new();
    let result = super::assign_cell_value(cell, &[3], Value::Num(42.0), |old, new| {
        writes.push((old.clone(), new.clone()));
    })
    .expect("linear growth assignment");

    assert_eq!(writes.len(), 1);
    let empty_filler = Tensor::new(Vec::new(), vec![0, 0]).expect("empty filler");
    assert_eq!(writes[0], (Value::Tensor(empty_filler), Value::Num(42.0)));
    let Value::Cell(cell) = result else {
        panic!("expected cell result");
    };
    assert_eq!(cell.data()[2], Value::Num(42.0));
}

#[test]
fn scalar_brace_replication_uses_the_shared_mutation_and_barrier_order() {
    let cell = CellArray::new(vec![Value::Num(10.0), Value::Num(20.0)], 1, 2).unwrap();
    let positions = [2, 1, 2];
    let rhs = Value::Num(7.0);
    let mut scalar_writes = Vec::new();
    let scalar = super::assign_cell_value_scalar_in_context(
        None,
        cell.clone(),
        &positions,
        &rhs,
        |old, new| scalar_writes.push((old.clone(), new.clone())),
    )
    .unwrap();
    let mut explicit_writes = Vec::new();
    let explicit = super::assign_cell_value_multi(
        cell,
        &positions,
        &[rhs.clone(), rhs.clone(), rhs],
        |old, new| explicit_writes.push((old.clone(), new.clone())),
    )
    .unwrap();
    assert_eq!(scalar, explicit);
    assert_eq!(scalar_writes, explicit_writes);
    assert_eq!(scalar_writes.len(), positions.len());
}

#[test]
fn bounded_typed_brace_positions_and_mutation_retain_original_payloads() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
        RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use crate::object::indexing::ObjectIndexComponent;
    use std::rc::Rc;
    struct Parallel(ManagedHostEffectLedger);
    impl RuntimeParallelService for Parallel {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let state = self.0.snapshot();
            RuntimeParallelResources {
                cpu_millicores_available: 1000,
                memory_available_bytes: Some(state.free_bytes()),
                epoch: state.epoch,
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    let context = |ledger: &ManagedHostEffectLedger| {
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default().with_parallel(Rc::new(Parallel(ledger.clone()))),
            )
    };
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = context(&ledger);
    {
        let original = CellArray::new(
            vec![
                Value::Num(11.),
                Value::Num(12.),
                Value::Num(21.),
                Value::Num(22.),
            ],
            2,
            2,
        )
        .unwrap();
        let indices = [ObjectIndexComponent::Value(Value::Tensor(
            Tensor::new(vec![4., 1., 4.], vec![1, 3]).unwrap(),
        ))];
        let positions = super::resolve_cell_assignment_components_in_context(
            Some(&runtime),
            &original,
            &indices,
        )
        .unwrap();
        assert_eq!(positions.as_slice(), &[4, 1, 4]);
        let native_indices = [Value::Tensor(
            Tensor::new(vec![4., 1., 4.], vec![1, 3]).unwrap(),
        )];
        let native_positions = super::resolve_cell_assignment_positions_in_context(
            Some(&runtime),
            &original,
            &native_indices,
        )
        .unwrap();
        assert_eq!(native_positions.as_slice(), positions.as_slice());
        let selected =
            super::expand_cell_indices_in_context(&runtime, &original, &native_indices).unwrap();
        assert_eq!(
            selected.values(),
            &[Value::Num(22.), Value::Num(11.), Value::Num(22.)]
        );
        let invalid = [Value::Tensor(
            Tensor::new(vec![1., 5.], vec![1, 2]).unwrap(),
        )];
        let error = super::expand_cell_indices_in_context(&runtime, &original, &invalid)
            .expect_err("later selected index must fail");
        assert_eq!(error.identifier(), Some("RunMat:CellIndexOutOfBounds"));
        let rhs = Value::Tensor(Tensor::new(vec![7., 8.], vec![1, 2]).unwrap());
        let Value::Tensor(tensor) = &rhs else {
            unreachable!()
        };
        let pointer = tensor.as_f64_slice().unwrap().as_ptr();
        let mut writes = Vec::new();
        let result = super::assign_cell_value_scalar_in_context(
            Some(&runtime),
            original.clone(),
            &positions,
            &rhs,
            |old, _| writes.push(old.clone()),
        )
        .unwrap();
        assert_eq!(writes, [Value::Num(22.), Value::Num(11.), rhs.clone()]);
        assert_eq!(
            original.data(),
            &[
                Value::Num(11.),
                Value::Num(12.),
                Value::Num(21.),
                Value::Num(22.)
            ]
        );
        let Value::Cell(result) = result else {
            panic!("Cell output")
        };
        for position in [0, 3] {
            let Value::Tensor(tensor) = &result.data()[position] else {
                panic!("retained Tensor")
            };
            assert_eq!(tensor.as_f64_slice().unwrap().as_ptr(), pointer);
        }
        assert!(ledger.snapshot().live_claimed_bytes > 0);
        let all = super::resolve_cell_assignment_components_in_context(
            Some(&runtime),
            &original,
            &[ObjectIndexComponent::Colon],
        )
        .unwrap();
        assert_eq!(all.as_slice(), &[1, 2, 3, 4]);
        let subscripts = super::resolve_cell_assignment_components_in_context(
            Some(&runtime),
            &original,
            &[ObjectIndexComponent::Colon, ObjectIndexComponent::Colon],
        )
        .unwrap();
        assert_eq!(subscripts.as_slice(), &[1, 2, 3, 4]);
        let denied = ManagedHostEffectLedger::new(1);
        assert!(super::expand_cell_indices_in_context(
            &context(&denied),
            &original,
            &native_indices,
        )
        .is_err());
        assert!(super::resolve_cell_assignment_positions_in_context(
            Some(&context(&denied)),
            &original,
            &native_indices,
        )
        .is_err());
        assert!(super::resolve_cell_assignment_components_in_context(
            Some(&context(&denied)),
            &original,
            &indices
        )
        .is_err());
        assert_eq!(denied.snapshot().live_claimed_bytes, 0);
        assert_eq!(denied.snapshot().live_reserved_bytes, 0);
        let mut denied_writes = 0;
        assert!(super::assign_cell_value_multi_in_context(
            Some(&runtime),
            original.clone(),
            &positions,
            &[],
            |_, _| denied_writes += 1
        )
        .is_err());
        assert_eq!(denied_writes, 0);
    }
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    {
        let original = CellArray::new(Vec::new(), 0, 0).unwrap();
        let result = super::assign_cell_value_scalar_in_context(
            Some(&runtime),
            original,
            &[3],
            &Value::Num(9.),
            |_, _| {},
        )
        .unwrap();
        let Value::Cell(result) = result else {
            panic!("grown Cell")
        };
        assert_eq!(result.shape(), &[1, 3]);
        let (Value::Tensor(left), Value::Tensor(right)) = (&result.data()[0], &result.data()[1])
        else {
            panic!("empty fillers")
        };
        assert_eq!(left.shape(), &[0, 0]);
        assert_eq!(left.shape().as_ptr(), right.shape().as_ptr());
    }
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[test]
fn expand_cell_indices_rejects_fractional_linear_index() {
    let cell = CellArray::new(vec![Value::Num(10.0), Value::Num(20.0)], 1, 2).expect("cell");
    let err =
        expand_cell_indices(&cell, &[Value::Num(1.5)]).expect_err("fractional index should fail");
    assert_eq!(err.identifier(), Some("RunMat:CellIndexType"));
}

#[test]
fn expand_cell_indices_rejects_fractional_tensor_indices() {
    let cell = CellArray::new(vec![Value::Num(10.0), Value::Num(20.0)], 1, 2).expect("cell");
    let tensor = Tensor::new(vec![1.0, 1.25], vec![1, 2]).expect("tensor");
    let err = expand_cell_indices(&cell, &[Value::Tensor(tensor)])
        .expect_err("fractional tensor index should fail");
    assert_eq!(err.identifier(), Some("RunMat:CellIndexType"));
}

#[test]
fn empty_typed_numeric_brace_assignment_selectors_have_zero_positions() {
    let cell = CellArray::new(vec![Value::Num(10.0)], 1, 1).expect("cell");
    let mut selectors = vec![
        Value::Tensor(Tensor::new(Vec::new(), vec![1, 0]).expect("empty double")),
        Value::Tensor(Tensor::from_f32(Vec::new(), vec![1, 0]).expect("empty single")),
    ];
    for storage in [
        IntegerStorage::I8(Vec::new()),
        IntegerStorage::I16(Vec::new()),
        IntegerStorage::I32(Vec::new()),
        IntegerStorage::I64(Vec::new()),
        IntegerStorage::U8(Vec::new()),
        IntegerStorage::U16(Vec::new()),
        IntegerStorage::U32(Vec::new()),
        IntegerStorage::U64(Vec::new()),
    ] {
        selectors.push(Value::Tensor(
            Tensor::new_integer(storage, vec![1, 0]).expect("empty integer"),
        ));
    }
    for selector in selectors {
        let positions = resolve_cell_assignment_positions(&cell, &[selector])
            .expect("empty numeric selector has zero destinations");
        assert!(positions.is_empty());
        let unchanged = super::assign_cell_value_multi(cell.clone(), &positions, &[], |_, _| {
            panic!("zero-output assignment must not write a cell element")
        })
        .expect("zero-output assignment is a no-op");
        assert_eq!(unchanged, Value::Cell(cell.clone()));
    }
}

#[test]
fn expand_cell_indices_accepts_scalar_tensor_subscripts_for_2d_cells() {
    let cell = CellArray::new(
        vec![
            Value::Num(11.0),
            Value::Num(12.0),
            Value::Num(21.0),
            Value::Num(22.0),
        ],
        2,
        2,
    )
    .expect("2d cell");
    let row = Tensor::new(vec![2.0], vec![1, 1]).expect("row scalar tensor");
    let col = Tensor::new(vec![1.0], vec![1, 1]).expect("col scalar tensor");
    let values = expand_cell_indices(&cell, &[Value::Tensor(row), Value::Tensor(col)])
        .expect("scalar tensor selectors should index 2d cell expansion");
    assert_eq!(values, vec![Value::Num(21.0)]);
}

#[test]
fn expand_cell_indices_reads_scalar_typed_integer_storage_exactly() {
    let cell = CellArray::new(
        vec![
            Value::Num(11.0),
            Value::Num(12.0),
            Value::Num(21.0),
            Value::Num(22.0),
        ],
        2,
        2,
    )
    .expect("2d cell");
    let row = Tensor::new_integer(IntegerStorage::U16(vec![2]), vec![1, 1]).expect("row selector");
    let col = Tensor::new_integer(IntegerStorage::U16(vec![1]), vec![1, 1]).expect("col selector");

    let values = expand_cell_indices(&cell, &[Value::Tensor(row), Value::Tensor(col)])
        .expect("typed integer selectors should use exact storage");
    assert_eq!(values, vec![Value::Num(21.0)]);
}

#[test]
fn cell_scalar_indices_read_all_integer_classes_exactly() {
    let cell = CellArray::new(vec![Value::Num(10.0), Value::Num(20.0)], 1, 2).expect("cell");
    macro_rules! assert_index {
        ($storage:expr) => {{
            let index = Tensor::new_integer($storage, vec![1, 1]).expect("index");
            let values = expand_cell_indices(&cell, &[Value::Tensor(index)])
                .expect("exact typed scalar index");
            assert_eq!(values, vec![Value::Num(20.0)]);
        }};
    }

    assert_index!(IntegerStorage::I8(vec![2]));
    assert_index!(IntegerStorage::I16(vec![2]));
    assert_index!(IntegerStorage::I32(vec![2]));
    assert_index!(IntegerStorage::I64(vec![2]));
    assert_index!(IntegerStorage::U8(vec![2]));
    assert_index!(IntegerStorage::U16(vec![2]));
    assert_index!(IntegerStorage::U32(vec![2]));
    assert_index!(IntegerStorage::U64(vec![2]));
}

#[test]
fn expand_cell_indices_reads_vector_typed_integer_storage_exactly() {
    let cell = CellArray::new(
        vec![Value::Num(10.0), Value::Num(20.0), Value::Num(30.0)],
        1,
        3,
    )
    .expect("cell");
    let indices =
        Tensor::new_integer(IntegerStorage::U16(vec![3, 1]), vec![1, 2]).expect("indices");

    let values = expand_cell_indices(&cell, &[Value::Tensor(indices)])
        .expect("typed integer vector indices should use exact storage");
    assert_eq!(values, vec![Value::Num(30.0), Value::Num(10.0)]);
}

#[test]
fn expand_cell_indices_accepts_native_single_vector_indices() {
    let cell = CellArray::new(
        vec![Value::Num(10.0), Value::Num(20.0), Value::Num(30.0)],
        1,
        3,
    )
    .expect("cell");
    let indices = Tensor::from_f32(vec![3.0, 1.0], vec![1, 2]).expect("single indices");
    let values = expand_cell_indices(&cell, &[Value::Tensor(indices)])
        .expect("native-single vector indices");
    assert_eq!(values, vec![Value::Num(30.0), Value::Num(10.0)]);
}

#[test]
fn typed_integer_cell_subscripts_use_exact_storage() {
    let cell = CellArray::new(
        vec![Value::Num(10.0), Value::Num(20.0), Value::Num(30.0)],
        1,
        3,
    )
    .expect("cell");

    let scalar = Tensor::new_integer(IntegerStorage::U64(vec![3]), vec![1, 1])
        .expect("wide scalar selector");
    let values =
        expand_cell_indices(&cell, &[Value::Tensor(scalar)]).expect("typed scalar selector");
    assert_eq!(values, vec![Value::Num(30.0)]);

    let vector = Tensor::new_integer(IntegerStorage::I64(vec![3, 1]), vec![1, 2])
        .expect("signed vector selector");
    assert_eq!(
        resolve_cell_assignment_positions(&cell, &[Value::Tensor(vector)])
            .expect("typed vector selector"),
        vec![3, 1]
    );

    let wide = Tensor::new_integer(IntegerStorage::U64(vec![(1_u64 << 53) + 1]), vec![1, 1])
        .expect("wide unsigned selector");
    let err = expand_cell_indices(&cell, &[Value::Tensor(wide)])
        .expect_err("wide uint64 index must remain exact");
    assert_eq!(err.identifier(), Some("RunMat:CellIndexOutOfBounds"));
}

#[test]
fn typed_integer_cell_subscript_bounds_use_exact_storage() {
    let cell = CellArray::new(vec![Value::Num(10.0)], 1, 1).expect("cell");
    let index = Tensor::new_integer(IntegerStorage::I64(vec![i64::MIN]), vec![1, 1])
        .expect("signed edge selector");

    let err = expand_cell_indices(&cell, &[Value::Tensor(index)])
        .expect_err("signed edge index must be rejected from exact storage");
    assert_eq!(err.identifier(), Some("RunMat:CellIndexOutOfBounds"));
}

#[test]
fn expand_cell_indices_rejects_nonscalar_tensor_subscripts_for_2d_cells() {
    let cell = CellArray::new(
        vec![
            Value::Num(11.0),
            Value::Num(12.0),
            Value::Num(21.0),
            Value::Num(22.0),
        ],
        2,
        2,
    )
    .expect("2d cell");
    let row = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("non-scalar row tensor");
    let err = expand_cell_indices(&cell, &[Value::Tensor(row), Value::Num(1.0)])
        .expect_err("non-scalar tensor row selector should fail");
    assert_eq!(err.identifier(), Some("RunMat:CellIndexType"));
}

#[test]
fn expand_cell_indices_supports_end_selectors_for_2d_cells() {
    let cell = CellArray::new(
        vec![
            Value::Num(11.0),
            Value::Num(12.0),
            Value::Num(21.0),
            Value::Num(22.0),
        ],
        2,
        2,
    )
    .expect("2d cell");
    let row_end = expand_cell_indices(&cell, &[Value::Num(-0.0), Value::Num(1.0)])
        .expect("row end selector should resolve");
    assert_eq!(row_end, vec![Value::Num(21.0)]);

    let col_end = expand_cell_indices(&cell, &[Value::Num(1.0), Value::Num(-0.0)])
        .expect("col end selector should resolve");
    assert_eq!(col_end, vec![Value::Num(12.0)]);
}

#[test]
fn colon_brace_subscripts_over_a_huge_empty_cell_select_nothing() {
    use crate::object::indexing::ObjectIndexComponent;
    let cell = CellArray::new_with_shape(Vec::new(), vec![0, 1 << 60]).unwrap();
    for components in [
        [ObjectIndexComponent::Colon, ObjectIndexComponent::Colon],
        [
            ObjectIndexComponent::Colon,
            ObjectIndexComponent::Value(Value::Num(2.)),
        ],
    ] {
        let positions =
            super::resolve_cell_assignment_components_in_context(None, &cell, &components).unwrap();
        assert!(positions.as_slice().is_empty());
    }
    let error = super::resolve_cell_assignment_components_in_context(
        None,
        &cell,
        &[
            ObjectIndexComponent::Value(Value::Num(1.)),
            ObjectIndexComponent::Colon,
        ],
    )
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:CellIndexOutOfBounds"));
}
