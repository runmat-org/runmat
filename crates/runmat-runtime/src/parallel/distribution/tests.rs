use futures::executor::block_on;
use runmat_value::{IntegerStorage, Tensor};

use super::*;

#[test]
fn row_preview_refuses_invalid_logical_and_sparse_payloads_before_formatting() {
    let mut logical = LogicalArray::new(vec![0, 1], vec![2, 1]).unwrap();
    logical.data = runmat_value::HostLogicalBuffer::new(vec![0]);
    let mut sparse = runmat_value::SparseTensor::new(2, 1, vec![0, 1], vec![0], vec![1.0]).unwrap();
    sparse.row_indices = vec![2].into();
    for value in [Value::LogicalArray(logical), Value::SparseTensor(sparse)] {
        let kind = crate::value_fact::value_fact(&value).kind;
        let error = validate_row_preview(&value, 2, &[1], &kind).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:tail:DistributedDisplayUnavailable")
        );
    }
}

#[test]
fn block_and_cyclic_round_trips_preserve_wide_integer_storage() {
    let input = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![1, u64::MAX, 3, u64::MAX - 1, 5, 6]),
            vec![2, 3],
        )
        .unwrap(),
    );
    for scheme in [
        DistributionScheme::Block { dimension: 2 },
        DistributionScheme::Cyclic { dimension: 2 },
    ] {
        let (shape, parts) = block_on(partition_value(&input, &scheme, LabCount(2))).unwrap();
        assert_eq!(parts.len(), 2);
        let output = block_on(materialize_partitions(&shape, &scheme, &parts)).unwrap();
        assert_eq!(output, input);
    }
}

#[test]
fn public_codistributor_schemes_round_trip_exact_integer_storage() {
    let input = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                8,
                9,
                10,
                11,
                12,
                13,
                14,
                15,
                u64::MAX,
            ]),
            vec![4, 4],
        )
        .unwrap(),
    );
    let schemes = [
        DistributionScheme::OneDimensional {
            dimension: 2,
            partition: vec![1, 1, 1, 1],
        },
        DistributionScheme::TwoDimensionalBlockCyclic {
            worker_grid: [2, 2],
            block_size: 1,
            orientation: runmat_types::WorkerGridOrientation::Row,
        },
        DistributionScheme::TwoDimensionalBlockCyclic {
            worker_grid: [2, 2],
            block_size: 2,
            orientation: runmat_types::WorkerGridOrientation::Column,
        },
    ];
    for scheme in schemes {
        let (shape, parts) = block_on(partition_value(&input, &scheme, LabCount(4))).unwrap();
        assert_eq!(parts.len(), 4);
        let output = block_on(materialize_partitions(&shape, &scheme, &parts)).unwrap();
        assert_eq!(output, input);
    }
}

#[test]
fn worker_partitioning_extracts_only_the_requested_rank_from_the_shared_layout() {
    let input = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![1, 2, 3, u64::MAX]), vec![1, 4]).unwrap(),
    );
    let scheme = DistributionScheme::OneDimensional {
        dimension: 2,
        partition: vec![2, 2],
    };
    let (shape, layouts, local) = block_on(partition_local_value(
        &input,
        &scheme,
        LabCount(2),
        LabRank(2),
    ))
    .unwrap();

    assert_eq!(shape, vec![1, 4]);
    assert_eq!(layouts.len(), 2);
    assert_eq!(local.layout, layouts[1]);
    assert_eq!(
        local.value,
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![3, u64::MAX]), vec![1, 2]).unwrap()
        )
    );
}

#[test]
fn one_element_numeric_shards_materialize_from_their_exact_scalar_class() {
    let input = Value::Tensor(
        Tensor::new_integer(
            IntegerStorage::U64(vec![1, 9_007_199_254_740_993]),
            vec![1, 2],
        )
        .unwrap(),
    );
    let scheme = DistributionScheme::OneDimensional {
        dimension: 2,
        partition: vec![1, 1],
    };
    let (shape, partitions) = block_on(partition_value(&input, &scheme, LabCount(2))).unwrap();
    assert!(partitions
        .iter()
        .all(|partition| matches!(partition.value, Value::Int(_))));
    let output = block_on(materialize_partitions(&shape, &scheme, &partitions)).unwrap();
    assert_eq!(output, input);
}

#[test]
fn scalar_partitioning_retains_exact_class_and_typed_empty_shards() {
    let input = Value::Int(runmat_value::IntValue::U64(9_007_199_254_740_993));
    let scheme = DistributionScheme::Block { dimension: 1 };
    let (shape, partitions) = block_on(partition_value(&input, &scheme, LabCount(3))).unwrap();

    assert_eq!(shape, vec![1, 1]);
    assert_eq!(partitions[0].value, input);
    for partition in &partitions[1..] {
        assert_eq!(
            partition.value,
            Value::Tensor(
                Tensor::new_integer(IntegerStorage::U64(Vec::new()), vec![0, 1]).unwrap()
            )
        );
    }
    assert_eq!(
        block_on(materialize_partitions(&shape, &scheme, &partitions)).unwrap(),
        Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![9_007_199_254_740_993]), vec![1, 1],)
                .unwrap()
        )
    );
}
