use super::*;

#[test]
fn precomputed_signals_need_no_generator_host() {
    let bindings = FrozenGeneratorInventory::default();
    let empty = futures::executor::block_on(materialize_signals(&[], &bindings, 1));
    assert!(empty.unwrap().is_empty());
    let signal = constant_signal(
        "constant-force".into(),
        SignalShape::Scalar,
        SignalValue::Scalar(Force::new(1.0)),
        PhysicalSignal::Force,
    );
    let signals = vec![signal];
    let materialized = futures::executor::block_on(materialize_signals(&signals, &bindings, 1));
    assert_eq!(materialized.unwrap(), signals);
}
