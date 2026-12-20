use super::*;
use runmat_execution::value::InlineValue;
use std::cell::Cell;
use std::rc::Rc;

struct CollectingRetirement {
    handle: runmat_gc::GcHandle,
    observed_live: Rc<Cell<bool>>,
}

impl Drop for CollectingRetirement {
    fn drop(&mut self) {
        runmat_gc::gc_collect_major().expect("collect while retiring replaced generation");
        self.observed_live
            .set(runmat_gc::gc_clone_value(&self.handle).is_ok());
    }
}

fn scalar() -> ValuePayload {
    ValuePayload::Inline(Box::new(InlineValue::Logical(true)))
}

#[test]
fn bundle_checks_value_count_before_value_validation() {
    let error = RuntimeCallableArtifactBundle::new(
        vec![scalar(), scalar()],
        Vec::new(),
        RuntimeCallableArtifactLimits {
            max_values: 1,
            ..RuntimeCallableArtifactLimits::default()
        },
    )
    .expect_err("value count must be bounded");
    assert!(matches!(
        error,
        RuntimeCallableArtifactError::Limit {
            field: "callable_artifact.values",
            limit: 1
        }
    ));
}

#[test]
fn bundle_checks_aggregate_unit_bytes_before_envelope_decode() {
    let error = RuntimeCallableArtifactBundle::new(
        vec![scalar()],
        vec![vec![0; 5], vec![0; 5]],
        RuntimeCallableArtifactLimits {
            max_unit_bytes: 9,
            ..RuntimeCallableArtifactLimits::default()
        },
    )
    .expect_err("aggregate unit bytes must be bounded");
    assert!(matches!(
        error,
        RuntimeCallableArtifactError::Limit {
            field: "callable_artifact.unit_bytes",
            limit: 9
        }
    ));
}

#[test]
fn bundle_checks_one_shared_value_budget() {
    let error = RuntimeCallableArtifactBundle::new(
        vec![scalar(), scalar()],
        Vec::new(),
        RuntimeCallableArtifactLimits {
            value_limits: ValueLimits {
                max_nodes: 1,
                ..ValueLimits::default()
            },
            ..RuntimeCallableArtifactLimits::default()
        },
    )
    .expect_err("members must share one aggregate value budget");
    assert!(matches!(
        error,
        RuntimeCallableArtifactError::InvalidValues { .. }
    ));
}

#[test]
fn commit_retires_replaced_owner_before_releasing_returned_value_roots() {
    runmat_gc::gc_test_context(|| {
        let target = runmat_gc::gc_allocate_rooted(Value::String("retained".into()))
            .expect("allocate managed target");
        let handle = target.handle();
        let values = RootedValues::new(vec![Value::HandleObject(runmat_value::HandleRef {
            class_name: "RetainedCallableValue".into(),
            target: handle,
            valid: true,
        })])
        .expect("root returned callable value");
        target.unroot().expect("transfer root to commit receipt");
        let observed_live = Rc::new(Cell::new(false));
        let committed = RuntimeCallableArtifactCommit::new(
            values,
            Box::new(CollectingRetirement {
                handle,
                observed_live: Rc::clone(&observed_live),
            }),
        );

        let returned = committed.into_rooted_values();
        assert!(
            observed_live.get(),
            "retirement must run while returned values remain explicitly rooted"
        );
        assert_eq!(
            runmat_gc::gc_clone_value(&handle).expect("returned target remains readable"),
            Value::String("retained".into())
        );
        assert!(matches!(returned.values(), [Value::HandleObject(_)]));
    });
}

struct StubService;

impl RuntimeCallableArtifactService for StubService {
    fn export(
        &self,
        _runtime: RuntimeContext,
        _values: Vec<Value>,
        _limits: RuntimeCallableArtifactLimits,
    ) -> RuntimeServiceFuture<Result<RuntimeCallableArtifactBundle, RuntimeError>> {
        unreachable!("port ownership test never invokes the service")
    }

    fn prepare_admit(
        &self,
        _runtime: RuntimeContext,
        _bundle: RuntimeCallableArtifactBundle,
        _limits: RuntimeCallableArtifactLimits,
    ) -> RuntimeServiceFuture<Result<Box<dyn RuntimePreparedCallableAdmission>, RuntimeError>> {
        unreachable!("port ownership test never invokes the service")
    }
}

#[test]
fn parallel_port_projection_strips_parent_publication_authority() {
    let ports =
        super::super::RuntimeServicePorts::default().with_callable_artifacts(Rc::new(StubService));
    assert!(ports.callable_artifacts().is_some());
    let isolated = ports.without_callable_artifacts();
    let error = match isolated.require_callable_artifacts("admit a worker callable") {
        Ok(_) => panic!("isolated worker must install its own artifact authority"),
        Err(error) => error,
    };
    assert_eq!(
        error.capability,
        super::super::RuntimeCapability::CallableArtifacts
    );
}
