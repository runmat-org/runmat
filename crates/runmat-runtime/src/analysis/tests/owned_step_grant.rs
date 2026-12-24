//! Owned browser study steps: a parent-supervised child that starts with no grant, grows it
//! only through its asynchronous capacity port, and solves each family as one synchronous
//! block. The parent grants ahead exactly as the browser parent (runmat-wasm `acquire_worker`)
//! does. The child's ledger has no synchronous renewal, so without the reservation ahead a
//! family's first metered reserve fails with `MoreGrantRequired`. The in-process acoustic step
//! solves a small graph-domain proxy that meters no work, so its test checks only that the step
//! completes and returns the whole reservation.
use super::*;
use fea_run_admission::{
    acquire_grant_ahead, ensure_available_capacity, local_fea_run_budget, AsyncFeaRunAdmission,
    AsyncFeaRunLease, FeaRunBudget, FeaRunDenied, FeaRunKind, FeaRunOutcome, FeaRunRequest,
    FeaRunScope, FeaRunUsage,
};
use runmat_analysis_core::IndependentDomain;
use runmat_simulation_usage::{
    AsyncCapacityOwner, DelegatedReservation, LedgerError, OperationCount, UsageContext,
    UsageLedger,
};
use std::{cell::RefCell, rc::Rc, sync::Arc};

struct ParentHost {
    reservation: Rc<RefCell<DelegatedReservation>>,
    budget: FeaRunBudget,
}
impl AsyncFeaRunAdmission for ParentHost {
    fn request_grant(
        &self,
        _: FeaRunRequest,
        _: FeaRunUsage,
        required: OperationCount,
    ) -> crate::context::RuntimeServiceFuture<Result<FeaRunBudget, FeaRunDenied>> {
        let mut reservation = self.reservation.borrow_mut();
        let grown = reservation
            .grant_ahead(required)
            .map(|()| FeaRunBudget {
                granted_ops: reservation.capacity(),
                ..self.budget
            })
            .map_err(FeaRunDenied::Accounting);
        Box::pin(async move { grown })
    }
    fn admit(
        &self,
        _: FeaRunRequest,
    ) -> crate::context::RuntimeServiceFuture<Result<Box<dyn AsyncFeaRunLease>, FeaRunDenied>> {
        Box::pin(async { Err(FeaRunDenied::LicenseInvalid) })
    }
}

/// Mirrors runmat-wasm `BrowserNumericalCapacity`.
struct WorkerCapacity<'a>(&'a crate::context::RuntimeContext);
fn accounting(denied: FeaRunDenied) -> LedgerError {
    match denied {
        FeaRunDenied::Accounting(cause) => cause,
        _ => LedgerError::GrantUnavailable,
    }
}
impl AsyncCapacityOwner for WorkerCapacity<'_> {
    fn ensure_capacity(
        &self,
        additional: OperationCount,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), LedgerError>> + '_>> {
        Box::pin(async move {
            let usage = UsageContext::capture().ok_or(LedgerError::GrantUnavailable)?;
            ensure_available_capacity(&usage, additional, Some(self.0))
                .await
                .map_err(accounting)
        })
    }
    fn reserve_ahead(
        &self,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), LedgerError>> + '_>> {
        Box::pin(async move {
            let usage = UsageContext::capture().ok_or(LedgerError::GrantUnavailable)?;
            acquire_grant_ahead(&usage, Some(self.0))
                .await
                .map_err(accounting)
        })
    }
}

/// Runs one study step in a fresh owned worker under an unmetered browser root, retires the
/// worker as the browser parent does, checks what the parent keeps, and returns the charged work.
fn run_owned_step(model: AnalysisModel, solver_options: AnalysisSolverOptions) -> OperationCount {
    let procedure_step = model.sequence.steps[0].clone();
    let request = AnalysisStudyStepRequest {
        execution: AnalysisExecutionStep {
            step_id: procedure_step.step_id.clone(),
            backend: ComputeBackend::Cpu,
            accelerator_admission: Default::default(),
            solver_options,
        },
        model,
        procedure_step,
        solver_mesh_artifact_path: None,
        solver_mesh: None,
        require_accelerator: false,
        context: OperationContext::new(Some("owned-step-grant".into()), None),
    };
    let parent_budget = local_fea_run_budget();
    let parent =
        Arc::new(UsageLedger::new(parent_budget.budget_ops, parent_budget.granted_ops).unwrap());
    let reservation = Rc::new(RefCell::new(parent.delegate(OperationCount::ZERO).unwrap()));
    let child_budget = FeaRunBudget {
        granted_ops: OperationCount::ZERO,
        ..parent_budget
    };
    let runtime = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(
        crate::context::RuntimeServicePorts::default().with_fea_run_admission(Rc::new(
            ParentHost {
                reservation: Rc::clone(&reservation),
                budget: child_budget,
            },
        )),
    );
    let child = FeaRunScope::from_parent_supervised_delegation(
        FeaRunRequest::local(
            FeaRunKind::Solve,
            1000,
            runmat_execution::Digest::sha256(b"owned-step-grant"),
        )
        .unwrap(),
        child_budget,
        0,
    )
    .unwrap();
    let capacity = WorkerCapacity(&runtime);
    let result = futures::executor::block_on(child.run_future(
        analysis_execute_study_step_with_capacity(request, Some(&capacity)),
    ));
    let control = child.control();
    child
        .settle(if result.is_ok() {
            FeaRunOutcome::Completed
        } else {
            FeaRunOutcome::Failed
        })
        .unwrap();
    let usage = control.settled_usage().unwrap().completed_ops;
    let capacity = reservation.borrow().capacity();
    reservation.borrow_mut().finish(usage).unwrap();
    let result = match result {
        Ok(result) => result,
        Err(error) => panic!(
            "owned step failed: {} {}: {:?}",
            error.error_code, error.message, error.context
        ),
    };
    assert!(result.run.data.numerically_acceptable);
    let charged = usage.total().unwrap();
    assert!(charged <= capacity);
    let parent = parent.snapshot().unwrap();
    assert_eq!(parent.reserved, OperationCount::ZERO);
    assert_eq!(parent.completed, usage);
    charged
}

/// The family counted its work against the reservation ahead, which started from zero.
fn assert_metered_step(model: AnalysisModel, solver_options: AnalysisSolverOptions) {
    assert!(run_owned_step(model, solver_options) > OperationCount::ZERO);
}

fn geometry_model(kind: TestModelKind, id: &str) -> AnalysisModel {
    test_model_for_geometry(
        &sample_geometry_asset(),
        TestModelSpec {
            model_id: id.to_string(),
            kind,
        },
        OperationContext::new(None, None),
    )
    .unwrap()
    .data
}

#[test]
fn an_owned_modal_study_step_reserves_ahead_of_its_solve() {
    let _guard = analysis_test_guard();
    let model = geometry_model(TestModelKind::ModalStructural, "owned_modal_step");
    assert_metered_step(
        model,
        AnalysisSolverOptions::StructuralModes(Default::default()),
    );
}

#[test]
fn an_owned_acoustic_study_step_completes_and_returns_its_reservation() {
    let _guard = analysis_test_guard();
    let model = geometry_model(TestModelKind::AcousticHarmonic, "owned_acoustic_step");
    let charged = run_owned_step(
        model,
        AnalysisSolverOptions::AcousticHelmholtz(Default::default()),
    );
    assert_eq!(charged, OperationCount::ZERO);
}

#[test]
fn an_owned_thermal_study_step_reserves_ahead_of_its_solve() {
    let _guard = analysis_test_guard();
    let (mesh_root, mesh_path) = write_ready_minimal_analysis_mesh_artifact("owned-thermal-step");
    let mut model = sample_solid_model();
    model.sequence.steps = vec![ProcedureStep::thermal_transient("thermal_1".to_string())];
    model.thermal = Some(runmat_analysis_core::ThermalDomain {
        reference_temperature: Temperature::new(293.15),
    });
    assert_metered_step(
        model,
        AnalysisSolverOptions::ThermalDiffusion(AnalysisThermalRunOptions {
            snapshot_count: 6,
            solver_mesh_artifact_path: Some(mesh_path.display().to_string()),
            ..AnalysisThermalRunOptions::default()
        }),
    );
    let _ = fs::remove_dir_all(&mesh_root);
}

#[test]
fn an_owned_transient_study_step_reserves_ahead_of_its_solve() {
    let _guard = analysis_test_guard();
    let (mesh_root, mesh_path) = write_ready_minimal_analysis_mesh_artifact("owned-transient-step");
    let mut model = sample_solid_model();
    let mut step = ProcedureStep::structural_transient("response");
    step.independent_domain = IndependentDomain::TimeSeconds {
        origin: 0.0,
        start: 0.0,
        end: 0.1,
        interval_count: 10,
    };
    model.sequence = AnalysisSequence::from_steps("owned-transient", vec![step]);
    assert_metered_step(
        model,
        AnalysisSolverOptions::StructuralTransient(AnalysisTransientRunOptions {
            deterministic_mode: true,
            solver_mesh_artifact_path: Some(mesh_path.display().to_string()),
            residual_target: 1e-10,
            ..Default::default()
        }),
    );
    let _ = fs::remove_dir_all(&mesh_root);
}

#[test]
fn an_owned_nonlinear_study_step_reserves_ahead_of_its_solve() {
    let _guard = analysis_test_guard();
    let root = temp_artifact_root("owned_nonlinear_step");
    fs::create_dir_all(&root).unwrap();
    let (model, mesh) =
        super::nonlinear_physical::fixture(runmat_meshing_core::ElementOrder::Tet4, &root);
    let (mesh_root, path) = write_ready_analysis_mesh_artifact("owned_nonlinear_step_run", &mesh);
    let _config = scoped_fea_artifact_roots(&mesh_root);
    storage::configure_artifact_store(storage::AnalysisArtifactStoreConfig::Filesystem {
        root: mesh_root.clone(),
    })
    .unwrap();
    assert_metered_step(
        model,
        AnalysisSolverOptions::StructuralNonlinear(AnalysisNonlinearRunOptions {
            solver_mesh_artifact_path: Some(path.to_string_lossy().into_owned()),
            increment_count: 4,
            tolerance: 1e-9,
            linear_tolerance: 1e-12,
            ..AnalysisNonlinearRunOptions::default()
        }),
    );
    storage::reset_artifact_store_for_tests();
    let _ = fs::remove_dir_all(&root);
    let _ = fs::remove_dir_all(&mesh_root);
}
