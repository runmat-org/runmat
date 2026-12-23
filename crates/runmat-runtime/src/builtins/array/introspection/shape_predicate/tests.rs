use super::*;
use futures::executor::block_on;
use runmat_execution::{
    DistributedObjectId, DistributedValueHandle, ExecutionScopeId, PoolHandle, PoolId,
};
use runmat_types::{
    DistributedOwner, DistributedValueId, DistributionScheme, LabCount, NumericClass,
    NumericDomain, NumericFact, ParallelRegionId, ProgramFunctionId, RegionId, ValueFact,
    ValueKindFact,
};

fn distributed_value(global_shape: Vec<u64>) -> Value {
    distributed_value_with_generation(global_shape, 1)
}

fn distributed_value_with_generation(global_shape: Vec<u64>, generation: u64) -> Value {
    let scope_id = ExecutionScopeId::derive(&[b"shape-predicate"]);
    let function = ProgramFunctionId(7);
    let owner = ParallelRegionId(RegionId {
        function,
        ordinal: 2,
    });
    Value::Distributed(
        Box::new(DistributedValueHandle {
            id: DistributedObjectId::derive(&[b"shape-predicate-value"]),
            contract: DistributedValueId {
                function,
                ordinal: 1,
            },
            owner: DistributedOwner::Region(owner),
            scope_id,
            generation,
            pool: PoolHandle {
                id: PoolId::derive(&[b"shape-predicate-pool"]),
                scope_id,
                generation: 1,
            },
            partition_count: LabCount(2),
            value: ValueFact::scalar(ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            })),
            global_shape,
            scheme: DistributionScheme::Replicated,
            materializable: true,
        })
        .into(),
    )
}

fn classify_distributed(predicate: ShapePredicate, global_shape: Vec<u64>) -> bool {
    let boundary = ShapePredicateBoundary::new(
        &runmat_builtins::ISEMPTY_CATALOG_ENTRY,
        &runmat_builtins::ISEMPTY_ERROR_INTERNAL,
        &runmat_builtins::ISEMPTY_ERROR_TOO_MANY_OUTPUTS,
        predicate,
    );
    match block_on(boundary.execute(distributed_value(global_shape))).expect("valid handle") {
        Value::Bool(value) => value,
        other => panic!("expected logical scalar, got {other:?}"),
    }
}

#[test]
fn distributed_values_use_validated_global_shape_without_materialization() {
    assert!(classify_distributed(ShapePredicate::Empty, vec![0, 4]));
    assert!(classify_distributed(ShapePredicate::Scalar, vec![1, 1]));
    assert!(classify_distributed(ShapePredicate::Vector, vec![8, 1, 1]));
    assert!(classify_distributed(ShapePredicate::Matrix, vec![8, 3, 1]));
    assert!(classify_distributed(ShapePredicate::Row, vec![1, 8]));
    assert!(classify_distributed(ShapePredicate::Column, vec![8, 1]));
    assert!(!classify_distributed(ShapePredicate::Matrix, vec![8, 3, 2]));
}

#[test]
fn invalid_distributed_metadata_uses_the_catalog_error() {
    let boundary = ShapePredicateBoundary::new(
        &runmat_builtins::ISEMPTY_CATALOG_ENTRY,
        &runmat_builtins::ISEMPTY_ERROR_INTERNAL,
        &runmat_builtins::ISEMPTY_ERROR_TOO_MANY_OUTPUTS,
        ShapePredicate::Empty,
    );
    let error = block_on(boundary.execute(distributed_value_with_generation(vec![2, 2], 0)))
        .expect_err("invalid");
    assert_eq!(error.identifier(), Some("RunMat:isempty:InternalError"));
}
