use super::*;
#[test]
fn modern_legacy_value_domains_and_inactive_roles_are_not_conflated() {
    assert_eq!(
        update("fminunc", Field::HessUpdate, &Value::from("dfp")).unwrap(),
        Update::Dfp
    );
    assert!(update("fminunc", Field::HessianApproximation, &Value::from("dfp")).is_err());
    for history in [0., -1., 1.5, f64::INFINITY] {
        let value = Value::Cell(
            runmat_value::CellArray::new(vec![Value::from("lbfgs"), Value::Num(history)], 1, 2)
                .unwrap(),
        );
        assert!(update("fminunc", Field::HessianApproximation, &value).is_err());
    }
    assert!(parallel("fminunc", &Value::Bool(false)).is_ok());
    assert_eq!(
        parallel_mode("fminunc", &Value::from("auto")).unwrap(),
        crate::execution::CallbackParallelMode::Auto
    );
    assert_eq!(
        parallel_mode("fminunc", &Value::from("on")).unwrap(),
        crate::execution::CallbackParallelMode::On
    );
    assert_eq!(
        parallel_mode("fminunc", &Value::Bool(true)).unwrap(),
        crate::execution::CallbackParallelMode::Auto
    );
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    runtime.set_error_namespace("OriginalBatch");
    let foreign = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    foreign.set_error_namespace("ForeignBatch");
    let _foreign = foreign.enter();
    assert!(crate::execution::CallbackBatch::select(
        Some(&runtime),
        &Value::FunctionHandle("abs".into()),
        crate::execution::CallbackParallelMode::Auto
    )
    .unwrap()
    .is_none());
    let refused = crate::execution::CallbackBatch::select(
        Some(&runtime),
        &Value::FunctionHandle("abs".into()),
        crate::execution::CallbackParallelMode::On,
    )
    .err()
    .expect("serial adapter is not parallel");
    assert_eq!(refused.gpu_gather_retry, crate::GpuGatherRetry::Never);
    assert_eq!(
        refused.identifier(),
        Some("OriginalBatch:Execution:ParallelCallbackUnavailable")
    );
    assert_eq!(
        crate::context::legacy::active().unwrap().error_namespace(),
        "ForeignBatch"
    );
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert("SpecifyObjectiveGradient", Value::Bool(true));
    fields.insert("Algorithm", Value::from("trust-region"));
    fields.insert("UseParallel", Value::from("not a switch"));
    fields.insert("HessianApproximation", Value::from("not an update"));
    let mut cooperation = ScalarCooperation::new(OptimSolver::Fminunc, None);
    let prepared = futures::executor::block_on(prepare_solver_options(
        OptimSolver::Fminunc,
        Some(fields.finish()),
        None,
        None,
        None,
        &mut cooperation,
    ))
    .unwrap()
    .unwrap();
    assert!(prepared.structure().fields.contains_key("UseParallel"));
    assert!(prepared
        .structure()
        .fields
        .contains_key("HessianApproximation"));
    assert!(Field::parse_for_constructor("HessUpdate", OptimSolver::Fminunc).is_none());
    assert_eq!(
        Field::parse_for_solver("HessUpdate", OptimSolver::Fminunc),
        Some(Field::HessUpdate)
    );
}
