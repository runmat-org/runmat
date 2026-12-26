//! A beam solves on its own nodes and elements, so its resource plan carries their digest and not
//! the digest of the mesh the study brings along.
use super::*;
use runmat_analysis_fea::{
    execution::{StructuralTransientSolverPlan, StructuralTransientWorkload},
    fixtures::{fixture_model, realized_on_surface_mesh, FixtureId},
    solve::transient::StructuralTimeStepPolicy,
    ComputeBackend,
};

#[test]
fn a_beam_prepares_its_transient_scope_task() {
    let (mut model, mesh) = realized_on_surface_mesh(fixture_model(
        FixtureId::StructuralBeamCantileverEndMomentReference,
    ));
    let mut step = fixture_model(FixtureId::StructuralTransientTet4Reference)
        .sequence
        .steps
        .remove(0);
    step.excitation_case_selection = model.sequence.steps[0].excitation_case_selection.clone();
    let step_id = step.step_id.clone();
    model.sequence.steps = vec![step];
    prepare_structural_transient_scope_task(StructuralTransientScopeTaskPreparation {
        local_execution: runmat_analysis_fea::planning::resource::LocalExecutionPlan::serial(),
        workload: StructuralTransientWorkload {
            schema_version: 2,
            initial_fields: Vec::new(),
            model,
            step_id,
            backend: ComputeBackend::Cpu,
            solver: StructuralTransientSolverPlan::Direct,
            time_step_policy: StructuralTimeStepPolicy::Fixed { interval_count: 2 },
            residual_target: 1.0e-8,
        },
        mesh,
        modal_state: None,
        artifact_access: access(),
        program_revision: revision(),
        chunk_bytes: 1024,
        inventory_limits: ObjectInventoryLimits::default(),
    })
    .unwrap();
}
