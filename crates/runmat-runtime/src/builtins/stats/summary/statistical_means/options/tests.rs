use super::*;
async fn parse(kind: ReductionKind, args: Vec<Value>) -> BuiltinResult<Options> {
    let retained = crate::call::BuiltinArguments::from_borrowed(&args, None)?;
    super::parse(kind, &retained).await
}
use futures::executor::block_on;

#[test]
fn duplicate_selectors_and_flags_are_rejected_before_data_access() {
    let duplicate = block_on(parse(
        ReductionKind::Geometric,
        vec![Value::Num(1.0), Value::Num(2.0)],
    ));
    assert!(duplicate.is_err());
    let flags = block_on(parse(
        ReductionKind::RootMeanSquare,
        vec![Value::from("omitnan"), Value::from("includemissing")],
    ));
    assert!(flags.is_err());
}

#[test]
fn weighted_multi_axis_is_rejected_before_materialization() {
    let axes = Value::Tensor(runmat_value::Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap());
    let outcome = block_on(parse(
        ReductionKind::RootMeanSquaredError,
        vec![axes, Value::from("Weights"), Value::Num(1.0)],
    ));
    assert!(outcome.is_err());
}

#[test]
fn missing_aliases_follow_the_shared_typed_policy() {
    for kind in [ReductionKind::Geometric, ReductionKind::Harmonic] {
        assert!(block_on(parse(kind, vec![Value::from("omitmissing")])).is_err());
        assert!(block_on(parse(kind, vec![Value::from("includemissing")])).is_err());
        assert!(block_on(parse(kind, vec![Value::from("omitnan")])).is_ok());
    }
    for kind in [
        ReductionKind::RootMeanSquare,
        ReductionKind::RootMeanSquaredError,
    ] {
        assert!(block_on(parse(kind, vec![Value::from("omitmissing")])).is_ok());
        assert!(block_on(parse(kind, vec![Value::from("includemissing")])).is_ok());
    }
}
