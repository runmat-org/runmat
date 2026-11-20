use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use futures::executor::block_on;
use runmat_value::{CharArray, ObjectInstance};
use std::rc::Rc;

fn run(runtime: &RuntimeContext, args: &[Value]) -> BuiltinResult<RootedValue> {
    block_on(construct(runtime, FunctionArgumentView::from_slice(args)))
}

fn object(result: &RootedValue) -> &ObjectInstance {
    let Value::Object(object) = result.value() else {
        panic!("typed Portfolio object");
    };
    assert!(object.class_name().is(standard::PORTFOLIO));
    object
}

fn expect_tensor(object: &ObjectInstance, key: &str, shape: [usize; 2], data: &[f64]) {
    let Some(Value::Tensor(tensor)) = object.property(key) else {
        panic!("missing numeric property {key}");
    };
    assert_eq!(tensor.shape(), shape);
    assert_eq!(tensor.as_f64_slice().unwrap(), data);
}

fn tensor(shape: [usize; 2], data: &[f64]) -> Value {
    Value::Tensor(Tensor::new(data.to_vec(), shape.to_vec()).unwrap())
}

#[test]
fn empty_authored_and_copy_portfolios_keep_their_own_dimensions_and_data() {
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let empty = run(&runtime, &[]).unwrap();
    expect_tensor(object(&empty), "NumAssets", [0, 0], &[]);
    expect_tensor(object(&empty), "AssetCovar", [0, 0], &[]);
    let original = run(
        &runtime,
        &[
            empty.value().clone(),
            Value::CharArray(CharArray::new_row("CoVaR")),
            Value::Num(0.125),
            Value::string("mean"),
            tensor([1, 2], &[0.25, 0.5]),
            Value::string("LB"),
            Value::Num(0.0),
            Value::string("budget"),
            Value::Num(1.0),
            Value::string("InitPort"),
            Value::Num(0.5),
            Value::string("Name"),
            Value::CharArray(CharArray::new_row("Test model")),
        ],
    )
    .unwrap();
    let p = object(&original);
    assert_eq!(p.property("NumAssets"), Some(&Value::Num(2.0)));
    assert_eq!(p.property("LowerBudget"), Some(&Value::Num(1.0)));
    assert_eq!(p.property("UpperBudget"), Some(&Value::Num(1.0)));
    assert_eq!(
        p.property("Name"),
        Some(&Value::CharArray(CharArray::new_row("Test model")))
    );
    expect_tensor(p, "AssetMean", [2, 1], &[0.25, 0.5]);
    expect_tensor(p, "AssetCovar", [2, 2], &[0.125, 0., 0., 0.125]);
    expect_tensor(p, "LowerBound", [2, 1], &[0., 0.]);
    expect_tensor(p, "InitPort", [2, 1], &[0.5, 0.5]);
    expect_tensor(object(&empty), "NumAssets", [0, 0], &[]);

    let revised = run(
        &runtime,
        &[
            original.value().clone(),
            Value::string("UPPERBOUND"),
            Value::Num(0.75),
            Value::string("AssetCovar"),
            tensor([2, 1], &[0.5, 0.75]),
            Value::string("InitPort"),
            tensor([0, 0], &[]),
        ],
    )
    .unwrap();
    let q = object(&revised);
    expect_tensor(q, "AssetCovar", [2, 2], &[0.5, 0., 0., 0.75]);
    expect_tensor(q, "UpperBound", [2, 1], &[0.75, 0.75]);
    expect_tensor(q, "InitPort", [0, 0], &[]);
    expect_tensor(p, "AssetCovar", [2, 2], &[0.125, 0., 0., 0.125]);
    expect_tensor(p, "UpperBound", [0, 0], &[]);
    expect_tensor(p, "InitPort", [2, 1], &[0.5, 0.5]);

    for (args, expected) in [
        (
            vec![
                original.value().clone(),
                Value::string("n"),
                Value::Num(3.0),
            ],
            "cannot change",
        ),
        (
            vec![
                original.value().clone(),
                Value::string("mean"),
                tensor([3, 1], &[0.; 3]),
            ],
            "incompatible asset dimensions",
        ),
        (
            vec![Value::string("covar"), tensor([2, 2], &[1., 2., 0., 1.])],
            "must be symmetric",
        ),
        (
            vec![Value::string("mean"), Value::Num(f64::NAN)],
            "nonfinite",
        ),
        (
            vec![
                Value::string("budget"),
                Value::Num(1.),
                Value::string("LowerBudget"),
                Value::Num(0.5),
            ],
            "duplicate",
        ),
    ] {
        let error = run(&runtime, &args)
            .err()
            .expect("invalid property must refuse");
        assert!(error.message().contains(expected), "{}", error.message());
    }
}

struct Finite(ManagedHostEffectLedger);

impl RuntimeParallelService for Finite {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let snapshot = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(snapshot.free_bytes()),
            epoch: snapshot.epoch,
            ..Default::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

#[test]
fn portfolio_expansion_is_admitted_by_the_selected_host_and_releases_the_claim() {
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        );
    let before = ledger.snapshot().free_bytes();
    let result = run(
        &runtime,
        &[
            Value::string("n"),
            Value::Num(2.),
            Value::string("covar"),
            Value::Num(1.),
        ],
    )
    .unwrap();
    expect_tensor(object(&result), "AssetCovar", [2, 2], &[1., 0., 0., 1.]);
    assert!(ledger.snapshot().free_bytes() < before);
    let retained = ledger.snapshot().free_bytes();
    let denied = block_on(frontier::minimum(&runtime, result.value(), 1))
        .err()
        .expect("solver workspace cannot be assumed finite");
    assert_eq!(
        denied.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence"),
    );
    assert_eq!(ledger.snapshot().free_bytes(), retained);
    drop(result);
    assert_eq!(ledger.snapshot().free_bytes(), before);
    let error = run(
        &runtime,
        &[
            Value::string("n"),
            Value::Num(10_000.),
            Value::string("covar"),
            Value::Num(1.),
        ],
    )
    .err()
    .expect("large covariance cannot be expanded under this selected budget");
    assert_eq!(error.identifier(), Some("RunMat:Portfolio:Allocation"));
    assert_eq!(ledger.snapshot().free_bytes(), before);

    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = runtime.with_cancellation_token(cancellation.token());
    runtime.set_error_namespace("PortfolioFixture");
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let error = run(&runtime, &[])
        .err()
        .expect("cancelled work cannot publish");
    assert_eq!(error.identifier(), Some("PortfolioFixture:Cancelled"));
    assert_eq!(ledger.snapshot().free_bytes(), before);
}

#[test]
fn minimum_frontier_solves_the_exact_budgets_and_checks_psd_and_feasibility() {
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let original = run(
        &runtime,
        &[
            Value::string("mean"),
            tensor([2, 1], &[0.125, 0.25]),
            Value::string("covar"),
            tensor([2, 1], &[1.0, 4.0]),
            Value::string("lb"),
            Value::Num(0.0),
            Value::string("budget"),
            Value::Num(1.0),
            Value::string("InitPort"),
            Value::Num(0.5),
        ],
    )
    .unwrap();
    fn check(result: Option<RootedValue>, expected: [f64; 2]) {
        let result = result.expect("requested output");
        let Value::Tensor(tensor) = result.value() else {
            panic!("portfolio column");
        };
        assert_eq!(tensor.shape(), [2, 1]);
        for (actual, expected) in tensor.as_f64_slice().unwrap().iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
        }
    }
    let [weights, purchases, sales] =
        block_on(frontier::minimum(&runtime, original.value(), 3)).unwrap();
    check(weights, [0.8, 0.2]);
    check(purchases, [0.3, 0.0]);
    check(sales, [0.0, 0.3]);
    // Sum >= .5 and per-asset upper bound .3: both must bind.
    let adjusted = run(
        &runtime,
        &[
            original.value().clone(),
            Value::string("LowerBudget"),
            Value::Num(0.5),
            Value::string("ub"),
            Value::Num(0.3),
        ],
    )
    .unwrap();
    let [weights, purchases, sales] =
        block_on(frontier::minimum(&runtime, adjusted.value(), 1)).unwrap();
    check(weights, [0.3, 0.2]);
    assert!(purchases.is_none() && sales.is_none());

    for (key, value, expected) in [
        (
            "covar",
            tensor([2, 2], &[1.0, 2.0, 2.0, 1.0]),
            "RunMat:Portfolio:Nonconvex",
        ),
        ("lb", Value::Num(0.8), "RunMat:Portfolio:Infeasible"),
        ("lb", tensor([0, 0], &[]), "RunMat:Portfolio:UnboundedSet"),
    ] {
        let model = run(
            &runtime,
            &[original.value().clone(), Value::string(key), value],
        )
        .unwrap();
        let error = block_on(frontier::minimum(&runtime, model.value(), 1))
            .err()
            .expect("invalid original model cannot publish weights");
        assert_eq!(error.identifier(), Some(expected));
    }
}
