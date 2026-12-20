use futures::executor::block_on;
use runmat_value::{IntegerStorage, Tensor};

use super::*;

#[test]
fn sliced_assembly_preserves_native_integer_storage() {
    let destination = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![0; 6]), vec![2, 3]).expect("destination"),
    );
    let worker = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![1, u64::MAX, 3, u64::MAX - 1, 5, 6]),
            vec![2, 3],
        )
        .expect("worker"),
    );
    let assembled = block_on(merge_slice(
        destination,
        &worker,
        runmat_types::ParallelSliceAccess::dimension(2),
        &Value::Num(2.0),
        None,
    ))
    .expect("assemble second column");
    let Value::Tensor(assembled) = assembled else {
        panic!("expected integer tensor");
    };
    assert!(matches!(
        assembled.integer_storage(),
        Some(IntegerStorage::U64(values))
            if values == &[0, 0, 3, u64::MAX - 1, 0, 0]
    ));
}

#[test]
fn sliced_assembly_distinguishes_linear_from_dimensional_indexing() {
    let destination = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U16(vec![0; 4]), vec![1, 4]).expect("row destination"),
    );
    let worker = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U16(vec![0, 7, 0, 0]), vec![1, 4]).expect("row worker"),
    );
    let assembled = block_on(merge_slice(
        destination,
        &worker,
        runmat_types::ParallelSliceAccess::linear(),
        &Value::Num(2.0),
        None,
    ))
    .expect("assemble second linear element");
    assert!(matches!(
        assembled,
        Value::Tensor(value)
            if matches!(value.integer_storage(), Some(IntegerStorage::U16(values)) if values == &[0, 7, 0, 0])
    ));
}

#[test]
fn sliced_assembly_applies_typed_constant_and_broadcast_offsets() {
    let destination = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U16(vec![0; 4]), vec![1, 4]).expect("row destination"),
    );
    let worker = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U16(vec![0, 0, 9, 0]), vec![1, 4]).expect("row worker"),
    );
    let constant_access = runmat_types::ParallelSliceAccess {
        axis: runmat_types::ParallelSliceAxis::Linear,
        offset: runmat_types::ParallelSliceOffset::Add(
            runmat_types::ParallelSliceOffsetOperand::Constant(
                runmat_types::ParallelIndexConstant::Unsigned(1),
            ),
        ),
    };
    let assembled = block_on(merge_slice(
        destination.clone(),
        &worker,
        constant_access,
        &Value::Num(2.0),
        None,
    ))
    .expect("assemble affine constant slice");
    assert!(matches!(
        assembled,
        Value::Tensor(value)
            if matches!(value.integer_storage(), Some(IntegerStorage::U16(values)) if values == &[0, 0, 9, 0])
    ));

    let broadcast_access = runmat_types::ParallelSliceAccess {
        axis: runmat_types::ParallelSliceAxis::Linear,
        offset: runmat_types::ParallelSliceOffset::Add(
            runmat_types::ParallelSliceOffsetOperand::Broadcast(runmat_types::RegionValueId {
                function: runmat_types::ProgramFunctionId(0),
                local: 1,
            }),
        ),
    };
    block_on(merge_slice(
        destination,
        &worker,
        broadcast_access,
        &Value::Num(2.0),
        Some(&Value::Int(runmat_value::IntValue::I32(1))),
    ))
    .expect("assemble affine broadcast slice");
}

#[test]
fn sliced_assembly_uses_column_major_indices_for_logical_and_nd_cells() {
    let logical = Value::LogicalArray(
        LogicalArray::new(vec![0; 4], vec![2, 2]).expect("logical destination"),
    );
    let worker_logical = Value::LogicalArray(
        LogicalArray::new(vec![0, 0, 1, 1], vec![2, 2]).expect("logical worker"),
    );
    let logical = block_on(merge_slice(
        logical,
        &worker_logical,
        runmat_types::ParallelSliceAccess::dimension(2),
        &Value::Num(2.0),
        None,
    ))
    .expect("assemble logical column");
    assert!(matches!(
        logical,
        Value::LogicalArray(value) if value.data.as_slice() == [0, 0, 1, 1]
    ));

    let cells = (0..8).map(|_| Value::Num(0.0)).collect::<Vec<_>>();
    let destination =
        Value::Cell(CellArray::from_column_major(cells, vec![2, 2, 2]).expect("cell destination"));
    let worker_values = (1..=8).map(|value| Value::Num(f64::from(value))).collect();
    let worker = Value::Cell(
        CellArray::from_column_major(worker_values, vec![2, 2, 2]).expect("cell worker"),
    );
    let assembled = block_on(merge_slice(
        destination,
        &worker,
        runmat_types::ParallelSliceAccess::dimension(3),
        &Value::Num(2.0),
        None,
    ))
    .expect("assemble second cell page");
    let Value::Cell(assembled) = assembled else {
        panic!("expected cell array");
    };
    assert_eq!(
        assembled.to_column_major(),
        vec![
            Value::Num(0.0),
            Value::Num(0.0),
            Value::Num(0.0),
            Value::Num(0.0),
            Value::Num(5.0),
            Value::Num(6.0),
            Value::Num(7.0),
            Value::Num(8.0),
        ]
    );
}
