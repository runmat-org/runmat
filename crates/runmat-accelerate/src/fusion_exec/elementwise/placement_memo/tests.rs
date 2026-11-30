use super::*;
use crate::simple_provider::InProcessProvider;
use runmat_value::{NumericStorage, Tensor};

fn facts(provider: &dyn AccelProvider) -> KeyFacts<'_> {
    KeyFacts {
        provider,
        session: None,
        correlated: true,
        finite_host_preparation: false,
        load_occurrences: true,
    }
}

fn double(len: usize) -> Value {
    Value::Tensor(Tensor::new((0..len).map(|i| i as f64).collect(), vec![1, len]).unwrap())
}

fn single(len: usize) -> Value {
    Value::Tensor(
        Tensor::from_numeric_storage(
            NumericStorage::F32((0..len).map(|i| i as f32).collect()),
            vec![1, len],
        )
        .unwrap(),
    )
}

/// One loop iteration of an installed region: reuse an equal key, otherwise
/// plan afresh and record the shared-runtime outcome. Returns whether the
/// iteration planned.
fn iterate(installation: u64, provider: &dyn AccelProvider, inputs: &[Value]) -> bool {
    let key = Key::new(facts(provider), inputs).expect("host inputs have a memo key");
    if shared_runtime_hit(installation, &key).is_some() {
        return false;
    }
    record_shared_runtime(installation, key, None);
    true
}

#[test]
fn loop_with_mid_way_type_change_replans_once_per_change() {
    let provider = InProcessProvider::new();
    let installation = 0x7a11_0001;
    let planned = (1..=6)
        .map(|k| {
            let x = if k < 4 { double(100) } else { single(100) };
            iterate(
                installation,
                &provider,
                &[x, Value::Num(2.0), Value::Num(1.0)],
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(planned, vec![true, false, false, true, false, false]);
}

#[test]
fn shape_scalar_bits_and_literal_controls_replan() {
    let provider = InProcessProvider::new();
    let installation = 0x7a11_0002;
    assert!(iterate(
        installation,
        &provider,
        &[double(100), Value::Num(2.0)]
    ));
    assert!(!iterate(
        installation,
        &provider,
        &[double(100), Value::Num(2.0)]
    ));
    // Shape change.
    assert!(iterate(
        installation,
        &provider,
        &[double(101), Value::Num(2.0)]
    ));
    // A scalar can be an exact control (e.g. an exponent).
    assert!(iterate(
        installation,
        &provider,
        &[double(101), Value::Num(3.0)]
    ));
    // Small tensors can be literal controls; their values take part.
    let small = |v: f64| Value::Tensor(Tensor::new(vec![v, 1.0], vec![1, 2]).unwrap());
    assert!(iterate(installation, &provider, &[small(1.0)]));
    assert!(!iterate(installation, &provider, &[small(1.0)]));
    assert!(iterate(installation, &provider, &[small(2.0)]));
    // Data values of a larger tensor do not.
    let large = |v: f64| Value::Tensor(Tensor::new(vec![v; 64], vec![8, 8]).unwrap());
    assert!(iterate(installation, &provider, &[large(1.0)]));
    assert!(!iterate(installation, &provider, &[large(5.0)]));
}

#[test]
fn provider_session_or_residency_change_replans() {
    let first = InProcessProvider::new();
    let second = InProcessProvider::new();
    let installation = 0x7a11_0003;
    let inputs = [double(100)];
    assert!(iterate(installation, &first, &inputs));
    assert!(!iterate(installation, &first, &inputs));
    assert!(iterate(installation, &second, &inputs));

    let mut changed = facts(&second);
    changed.session = Some((
        PlacementExecutionAuthorityRevision::Provider(Digest::sha256(b"a")),
        Digest::sha256(b"policy"),
    ));
    let key = Key::new(changed, &inputs).unwrap();
    assert!(shared_runtime_hit(installation, &key).is_none());

    // Representations outside host scalars and tensors have no key.
    assert!(Key::new(facts(&second), &[Value::Bool(true)]).is_none());
}

#[test]
fn hit_returns_the_admitted_host_operations() {
    use runmat_runtime::context::VmFusionHostOperation;
    let provider = InProcessProvider::new();
    let installation = 0x7a11_0005;
    let key = Key::new(facts(&provider), &[double(100)]).unwrap();
    let operations = vec![VmFusionHostOperation::Intrinsic(
        runmat_types::OperatorKind::ElementwiseMultiply,
    )];
    record_shared_runtime(installation, key.clone(), Some(operations.clone()));
    assert_eq!(
        shared_runtime_hit(installation, &key),
        Some(Some(operations))
    );
}

#[test]
fn provider_decision_retires_the_shared_runtime_key() {
    let provider = InProcessProvider::new();
    let installation = 0x7a11_0004;
    let inputs = [double(100)];
    assert!(iterate(installation, &provider, &inputs));
    forget(installation);
    assert!(iterate(installation, &provider, &inputs));
}
