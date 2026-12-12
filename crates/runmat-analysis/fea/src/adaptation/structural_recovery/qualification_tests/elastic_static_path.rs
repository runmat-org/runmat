//! The large static path (elastic rigidity proof + AMG-PCG, no global factor) agrees with the
//! proving factorization on a cantilever both can solve.
use super::*;
use crate::{contracts::StaticOperatorProof, solve::preconditioner::SpdPreconditionerKind};

fn solve(
    model: &runmat_analysis_core::AnalysisModel,
    mesh: &SolverMeshArtifact,
    preconditioner: SpdPreconditionerKind,
) -> crate::FeaRunResult {
    crate::run_linear_static_with_options(
        model,
        ComputeBackend::Cpu,
        LinearStaticSolveOptions {
            solver_mesh: Some(mesh.clone()),
            require_solver_mesh_for_solid: true,
            preconditioner_kind: preconditioner,
            ..LinearStaticSolveOptions::default()
        },
    )
    .expect("the cantilever must solve")
}

pub(super) fn qualify() {
    let model = fixture_model(FixtureId::CantileverLinearStatic);
    for order in [ElementOrder::Tet4, ElementOrder::Tet10] {
        let mesh = structured_cantilever(3, order);
        let direct = solve(&model, &mesh, SpdPreconditionerKind::Direct);
        let elastic = solve(&model, &mesh, SpdPreconditionerKind::Amg);
        let direct_convergence = direct.structural_static_convergence.as_ref().unwrap();
        let elastic_convergence = elastic.structural_static_convergence.as_ref().unwrap();
        assert_eq!(
            direct_convergence.operator_proof,
            StaticOperatorProof::SparseCholesky
        );
        assert_eq!(
            elastic_convergence.operator_proof,
            StaticOperatorProof::ElasticRigidity
        );
        assert_eq!(elastic.solver_method, crate::SolverMethod::AssembledPcg);
        assert_eq!(elastic.preconditioner, crate::SolverPreconditioner::Amg);
        let relative = elastic_convergence.relative_residual.unwrap();
        assert!(
            elastic_convergence.converged && relative <= 1.0e-8,
            "{relative}"
        );
        // The Lanczos estimate is recorded as an estimate only; the factor path has none.
        assert!(direct_convergence.spectral_estimate.is_none());
        let estimate = elastic_convergence
            .spectral_estimate
            .expect("the PCG path records its Lanczos estimate");
        assert!(
            estimate.lambda_min_estimate > 0.0 && estimate.lanczos_steps > 0,
            "{estimate:?}"
        );
        eprintln!("elastic static path {order:?}: spectral estimate {estimate:?}");
        let field = |run: &crate::FeaRunResult| {
            run.field(FEA_FIELD_STRUCTURAL_DISPLACEMENT)
                .unwrap()
                .as_host_f64()
                .unwrap()
                .to_vec()
        };
        let (a, b) = (field(&direct), field(&elastic));
        let scale = a.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        let difference = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "elastic static path {order:?}: nodes {} iterations {} relative residual {relative:.3e} max |u| {scale:.6e} max |du| {difference:.3e}",
            mesh.topology.nodes.len(),
            elastic_convergence.iterations
        );
        assert!(difference <= 1.0e-6 * scale, "{difference} vs {scale}");
    }
}

/// For a model the elastic rigidity proof admits, the automatic request plans the elastic
/// rigidity multigrid whenever its plan fits the effective ceiling, min(authored ceiling,
/// machine memory), even when the factorization would fit too. Explicit direct requests keep
/// the factorization, an admitted path is reproduced as recorded, and the diagnostic override
/// forces one path.
pub(super) fn ceiling_selects_the_static_path() {
    use crate::planning::resource::{
        build_static_resource_plan_selecting, recorded_static_solve_path, FeaResourcePlan,
        LocalExecutionPlan, ResourcePlanningError, StaticResourcePreflight, StaticSolvePath,
        StaticSolveSelection,
    };
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.sequence.steps[0]
        .accuracy
        .resources
        .maximum_resident_bytes = Some(1 << 40);
    let mesh = structured_cantilever(8, ElementOrder::Tet10);
    let constraints =
        crate::constraints::CanonicalStructuralConstraintPlan::compile(&model, &mesh).unwrap();
    let fields = crate::post::fields::structural_static_observable_field_definitions().unwrap();
    let observations = crate::results::observation::resolve_structural_observation_plan(
        &model.sequence.steps[0],
        &model,
        Some(&mesh),
        &constraints,
        &fields,
        crate::results::observation::ObservationLimits::default(),
    )
    .unwrap();
    let plan_requesting = |model: &runmat_analysis_core::AnalysisModel,
                           preconditioner: SpdPreconditionerKind,
                           selection: StaticSolveSelection|
     -> Result<FeaResourcePlan, ResourcePlanningError> {
        build_static_resource_plan_selecting(
            StaticResourcePreflight {
                compilation: None,
                prepared_inputs: None,
                model,
                step: &model.sequence.steps[0],
                backend: ComputeBackend::Cpu,
                preconditioner,
                observation_execution:
                    crate::results::observation::ObservationExecutionPolicy::serial(),
                mesh: Some(&mesh),
                constraints: &constraints,
                observations: &observations,
                accelerator_requests: &[],
                local_execution: LocalExecutionPlan::serial(),
            },
            selection,
        )
    };
    let plan = |model: &runmat_analysis_core::AnalysisModel, selection: StaticSolveSelection| {
        plan_requesting(model, SpdPreconditionerKind::Auto, selection)
    };
    let path = |plan: Result<FeaResourcePlan, ResourcePlanningError>| {
        recorded_static_solve_path(&plan.expect("the plan must be admitted"))
    };
    let direct = plan(
        &model,
        StaticSolveSelection::Recorded(StaticSolvePath::ProvingFactorization),
    )
    .unwrap()
    .request;
    let elastic = plan(
        &model,
        StaticSolveSelection::Recorded(StaticSolvePath::ElasticRigidityMultigrid),
    )
    .unwrap()
    .request;
    eprintln!(
        "ceiling selection: direct plan {} B, elastic plan {} B (scratch {} B)",
        direct.memory_bytes, elastic.memory_bytes, elastic.scratch_bytes
    );
    let elastic_need = elastic.memory_bytes.max(elastic.scratch_bytes);
    assert!(
        elastic_need < direct.memory_bytes,
        "elastic {elastic_need} B must plan below direct {} B",
        direct.memory_bytes
    );
    let between = elastic_need + (direct.memory_bytes - elastic_need) / 2;
    let unbounded = StaticSolveSelection::WithinCeiling {
        machine_memory_bytes: None,
    };
    let within = |machine: u64| StaticSolveSelection::WithinCeiling {
        machine_memory_bytes: Some(machine),
    };
    // Admitted and fits: the elastic path, whether or not the factor would also fit.
    assert_eq!(
        path(plan(&model, unbounded)),
        Some(StaticSolvePath::ElasticRigidityMultigrid)
    );
    for machine in [direct.memory_bytes, between, elastic_need] {
        assert_eq!(
            path(plan(&model, within(machine))),
            Some(StaticSolvePath::ElasticRigidityMultigrid),
            "machine ceiling {machine} B"
        );
    }
    let mut authored = model.clone();
    authored.sequence.steps[0]
        .accuracy
        .resources
        .maximum_resident_bytes = Some(between);
    assert_eq!(
        path(plan(&authored, unbounded)),
        Some(StaticSolvePath::ElasticRigidityMultigrid)
    );
    // A recorded path is reproduced either way.
    for recorded in [
        StaticSolvePath::ProvingFactorization,
        StaticSolvePath::ElasticRigidityMultigrid,
    ] {
        assert_eq!(
            path(plan(&model, StaticSolveSelection::Recorded(recorded))),
            Some(recorded)
        );
    }
    // Explicit direct, Jacobi and ILU requests keep the factorization, whatever the ceiling;
    // an explicit AMG request takes the elastic path.
    for preconditioner in [
        SpdPreconditionerKind::Direct,
        SpdPreconditionerKind::Jacobi,
        SpdPreconditionerKind::Ilu0,
    ] {
        assert_eq!(
            path(plan_requesting(&model, preconditioner, unbounded)),
            Some(StaticSolvePath::ProvingFactorization),
            "{preconditioner:?}"
        );
    }
    assert_eq!(
        path(plan_requesting(
            &model,
            SpdPreconditionerKind::Amg,
            unbounded
        )),
        Some(StaticSolvePath::ElasticRigidityMultigrid)
    );
    // The diagnostic override forces one path in place of the automatic choice.
    assert_eq!(
        path(plan(
            &model,
            unbounded.forced(StaticSolvePath::ProvingFactorization)
        )),
        Some(StaticSolvePath::ProvingFactorization)
    );
    assert_eq!(
        path(plan(
            &model,
            within(between).forced(StaticSolvePath::ElasticRigidityMultigrid)
        )),
        Some(StaticSolvePath::ElasticRigidityMultigrid)
    );
    // A forced path that does not fit is refused; the other path is not tried.
    assert!(matches!(
        plan(
            &model,
            within(between).forced(StaticSolvePath::ProvingFactorization)
        ),
        Err(ResourcePlanningError::MemoryBudget {
            available_memory_bytes,
            ..
        }) if available_memory_bytes == between
    ));
    // The override never changes an explicit request or a recorded path.
    assert_eq!(
        path(plan_requesting(
            &model,
            SpdPreconditionerKind::Direct,
            unbounded.forced(StaticSolvePath::ElasticRigidityMultigrid)
        )),
        Some(StaticSolvePath::ProvingFactorization)
    );
    assert_eq!(
        StaticSolveSelection::Recorded(StaticSolvePath::ProvingFactorization)
            .forced(StaticSolvePath::ElasticRigidityMultigrid),
        StaticSolveSelection::Recorded(StaticSolvePath::ProvingFactorization)
    );
    use crate::planning::resource::parse_static_solve_path_override as parse;
    assert_eq!(
        parse("factorization"),
        Some(StaticSolvePath::ProvingFactorization)
    );
    assert_eq!(
        parse(" iterative\n"),
        Some(StaticSolvePath::ElasticRigidityMultigrid)
    );
    assert_eq!(parse("direct"), None);
    assert_eq!(parse(""), None);
}

/// A model the elastic rigidity proof does not admit (here a beam frame with no solid mesh)
/// plans the proving factorization under the automatic request, and the diagnostic override
/// to the iterative path does not change that.
pub(super) fn unadmitted_model_keeps_the_factorization() {
    use crate::planning::resource::{
        build_static_resource_plan_selecting, recorded_static_solve_path, LocalExecutionPlan,
        StaticResourcePreflight, StaticSolvePath, StaticSolveSelection,
    };
    let model = fixture_model(FixtureId::StructuralBeamCantileverEndMomentReference);
    let constraints =
        crate::constraints::CanonicalStructuralConstraintPlan::compile_for_model(&model, None)
            .unwrap();
    let observations = crate::results::observation::resolve_structural_observation_plan(
        &model.sequence.steps[0],
        &model,
        None,
        &constraints,
        &[],
        crate::results::observation::ObservationLimits::default(),
    )
    .unwrap();
    let unbounded = StaticSolveSelection::WithinCeiling {
        machine_memory_bytes: None,
    };
    for selection in [
        unbounded,
        unbounded.forced(StaticSolvePath::ElasticRigidityMultigrid),
    ] {
        let plan = build_static_resource_plan_selecting(
            StaticResourcePreflight {
                compilation: None,
                prepared_inputs: None,
                model: &model,
                step: &model.sequence.steps[0],
                backend: ComputeBackend::Cpu,
                preconditioner: SpdPreconditionerKind::Auto,
                observation_execution:
                    crate::results::observation::ObservationExecutionPolicy::serial(),
                mesh: None,
                constraints: &constraints,
                observations: &observations,
                accelerator_requests: &[],
                local_execution: LocalExecutionPlan::serial(),
            },
            selection,
        )
        .expect("the beam frame must plan");
        assert_eq!(
            recorded_static_solve_path(&plan),
            Some(StaticSolvePath::ProvingFactorization),
            "{selection:?}"
        );
    }
}

/// Both static paths answer to the same effective ceiling: below both plans the planner
/// refuses with a resource error naming both requirements and the ceiling, instead of
/// returning a plan the worker pool cannot admit.
pub(super) fn fallback_is_admitted_against_the_ceiling() {
    use crate::planning::resource::{
        build_static_resource_plan_selecting, FeaResourcePlan, LocalExecutionPlan,
        ResourcePlanningError, StaticResourcePreflight, StaticSolvePath, StaticSolveSelection,
    };
    let mut model = fixture_model(FixtureId::CantileverLinearStatic);
    model.sequence.steps[0]
        .accuracy
        .resources
        .maximum_resident_bytes = Some(1 << 40);
    let mesh = structured_cantilever(8, ElementOrder::Tet10);
    let constraints =
        crate::constraints::CanonicalStructuralConstraintPlan::compile(&model, &mesh).unwrap();
    let fields = crate::post::fields::structural_static_observable_field_definitions().unwrap();
    let observations = crate::results::observation::resolve_structural_observation_plan(
        &model.sequence.steps[0],
        &model,
        Some(&mesh),
        &constraints,
        &fields,
        crate::results::observation::ObservationLimits::default(),
    )
    .unwrap();
    let plan = |model: &runmat_analysis_core::AnalysisModel,
                selection: StaticSolveSelection|
     -> Result<FeaResourcePlan, ResourcePlanningError> {
        build_static_resource_plan_selecting(
            StaticResourcePreflight {
                compilation: None,
                prepared_inputs: None,
                model,
                step: &model.sequence.steps[0],
                backend: ComputeBackend::Cpu,
                preconditioner: SpdPreconditionerKind::Auto,
                observation_execution:
                    crate::results::observation::ObservationExecutionPolicy::serial(),
                mesh: Some(&mesh),
                constraints: &constraints,
                observations: &observations,
                accelerator_requests: &[],
                local_execution: LocalExecutionPlan::serial(),
            },
            selection,
        )
    };
    let direct = plan(
        &model,
        StaticSolveSelection::Recorded(StaticSolvePath::ProvingFactorization),
    )
    .unwrap()
    .request;
    let elastic = plan(
        &model,
        StaticSolveSelection::Recorded(StaticSolvePath::ElasticRigidityMultigrid),
    )
    .unwrap()
    .request;
    let elastic_need = elastic.memory_bytes.max(elastic.scratch_bytes);
    assert!(elastic_need < direct.memory_bytes);
    // Exactly at the elastic plan's need the fallback is admitted.
    let admitted = plan(
        &model,
        StaticSolveSelection::WithinCeiling {
            machine_memory_bytes: Some(elastic_need),
        },
    )
    .expect("the elastic plan fits its own requirement");
    assert!(admitted.request.memory_bytes <= elastic_need);
    assert!(admitted.request.scratch_bytes <= elastic_need);
    // One byte below, the machine ceiling refuses both paths and names both requirements.
    let ceiling = elastic_need - 1;
    let error = plan(
        &model,
        StaticSolveSelection::WithinCeiling {
            machine_memory_bytes: Some(ceiling),
        },
    )
    .expect_err("no path fits below the elastic plan");
    assert_eq!(
        error,
        ResourcePlanningError::StaticSolveCeiling {
            factorization_resident_bytes: Some(direct.memory_bytes),
            multigrid_resident_bytes: elastic.memory_bytes,
            multigrid_scratch_bytes: Some(elastic.scratch_bytes),
            maximum: ceiling,
        }
    );
    let message = error.to_string();
    for figure in [
        direct.memory_bytes,
        elastic.memory_bytes,
        elastic.scratch_bytes,
        ceiling,
    ] {
        assert!(message.contains(&figure.to_string()), "{message}");
    }
    // The authored ceiling binds the same way: the elastic plan is refused inside planning and
    // its resident requirement is still named.
    let mut authored = model.clone();
    authored.sequence.steps[0]
        .accuracy
        .resources
        .maximum_resident_bytes = Some(elastic.memory_bytes - 1);
    match plan(
        &authored,
        StaticSolveSelection::WithinCeiling {
            machine_memory_bytes: None,
        },
    ) {
        Err(ResourcePlanningError::StaticSolveCeiling {
            factorization_resident_bytes: Some(factor),
            multigrid_resident_bytes,
            maximum,
            ..
        }) => {
            assert!(factor > maximum && multigrid_resident_bytes > maximum);
            assert_eq!(maximum, elastic.memory_bytes - 1);
        }
        other => panic!("expected a static solve ceiling error, got {other:?}"),
    }
}

/// The count-based estimate a check makes before meshing reproduces the mesh-based multigrid
/// plan: the same node count, stiffness pattern and scratch from Euler counts alone, and the
/// plan's memory within a tenth, or within the model's fixed reservations the count model
/// leaves out (constraints, observations, excitation and the state-profile catalog: about
/// 6 MB on this model, which do not grow with the mesh).
pub(super) fn counted_estimate_matches_the_mesh_plan() {
    use crate::planning::resource::{
        build_static_resource_plan_selecting, estimate_static_solid_from_counts, FeaResourceDemand,
        LocalExecutionPlan, StaticResourcePreflight, StaticSolvePath, StaticSolveSelection,
    };
    let model = fixture_model(FixtureId::CantileverLinearStatic);
    for order in [ElementOrder::Tet4, ElementOrder::Tet10] {
        let divisions = 8_u64;
        let mesh = structured_cantilever(divisions as usize, order);
        let constraints =
            crate::constraints::CanonicalStructuralConstraintPlan::compile(&model, &mesh).unwrap();
        let fields = crate::post::fields::structural_static_observable_field_definitions().unwrap();
        let observations = crate::results::observation::resolve_structural_observation_plan(
            &model.sequence.steps[0],
            &model,
            Some(&mesh),
            &constraints,
            &fields,
            crate::results::observation::ObservationLimits::default(),
        )
        .unwrap();
        let plan = build_static_resource_plan_selecting(
            StaticResourcePreflight {
                compilation: None,
                prepared_inputs: None,
                model: &model,
                step: &model.sequence.steps[0],
                backend: ComputeBackend::Cpu,
                preconditioner: SpdPreconditionerKind::Auto,
                observation_execution:
                    crate::results::observation::ObservationExecutionPolicy::serial(),
                mesh: Some(&mesh),
                constraints: &constraints,
                observations: &observations,
                accelerator_requests: &[],
                local_execution: LocalExecutionPlan::serial(),
            },
            StaticSolveSelection::Recorded(StaticSolvePath::ElasticRigidityMultigrid),
        )
        .unwrap();
        let FeaResourceDemand::StructuralLinearPipeline(demand) = &plan.input.demand else {
            panic!("a static solid plans the structural linear pipeline");
        };
        let counts = runmat_meshing_core::SolidMeshCounts {
            vertices: (divisions + 1).pow(3),
            tetrahedra: mesh.topology.volume_elements.len() as u64,
            boundary_facets: mesh.topology.boundary_faces.len() as u64,
            order,
        };
        let counted = estimate_static_solid_from_counts(counts).unwrap();
        assert_eq!(counted.nodes, mesh.topology.nodes.len() as u64, "{order:?}");
        assert_eq!(
            counted.stiffness_nonzeros, demand.operator.sparse.operator_nonzeros[0].0,
            "{order:?}"
        );
        let planned = plan.request.memory_bytes;
        let modelled = counted.memory_bytes - counted.mesh_bytes;
        eprintln!(
            "counted {order:?}: plan memory {planned} B scratch {} B; counted {modelled} B (+ mesh {} B) scratch {} B",
            plan.request.scratch_bytes, counted.mesh_bytes, counted.scratch_bytes
        );
        assert!(
            modelled.abs_diff(planned) <= (planned / 10).max(8 << 20),
            "{order:?}: counted {modelled} B vs plan {planned} B"
        );
        assert_eq!(
            counted.scratch_bytes, plan.request.scratch_bytes,
            "{order:?}"
        );
    }
}

/// The multigrid plan's resident memory covers the measured peak heap of the elastic rigidity
/// solve. The allocation counter is per thread; the default static options solve serially.
pub(super) fn multigrid_plan_covers_the_measured_solve() {
    use crate::planning::resource::{
        build_static_resource_plan_selecting, LocalExecutionPlan, StaticResourcePreflight,
        StaticSolvePath, StaticSolveSelection,
    };
    use crate::topology::measure_test_allocations as measured;
    let model = fixture_model(FixtureId::CantileverLinearStatic);
    for (order, divisions) in [(ElementOrder::Tet4, 12), (ElementOrder::Tet10, 8)] {
        let mesh = structured_cantilever(divisions, order);
        let constraints =
            crate::constraints::CanonicalStructuralConstraintPlan::compile(&model, &mesh).unwrap();
        let fields = crate::post::fields::structural_static_observable_field_definitions().unwrap();
        let observations = crate::results::observation::resolve_structural_observation_plan(
            &model.sequence.steps[0],
            &model,
            Some(&mesh),
            &constraints,
            &fields,
            crate::results::observation::ObservationLimits::default(),
        )
        .unwrap();
        let plan = build_static_resource_plan_selecting(
            StaticResourcePreflight {
                compilation: None,
                prepared_inputs: None,
                model: &model,
                step: &model.sequence.steps[0],
                backend: ComputeBackend::Cpu,
                preconditioner: SpdPreconditionerKind::Amg,
                observation_execution:
                    crate::results::observation::ObservationExecutionPolicy::serial(),
                mesh: Some(&mesh),
                constraints: &constraints,
                observations: &observations,
                accelerator_requests: &[],
                local_execution: LocalExecutionPlan::serial(),
            },
            StaticSolveSelection::Recorded(StaticSolvePath::ElasticRigidityMultigrid),
        )
        .unwrap();
        let (_, _, peak) = measured(|| solve(&model, &mesh, SpdPreconditionerKind::Amg));
        let planned = plan.request.memory_bytes;
        eprintln!(
            "multigrid static {order:?} {divisions}: nodes {} measured peak {peak} B, planned {planned} B, ratio {:.2}; breakdown {:?}",
            mesh.topology.nodes.len(),
            planned as f64 / peak as f64,
            plan.breakdown
        );
        assert!(
            peak as u64 <= planned,
            "{order:?}: peak {peak} above {planned}"
        );
        // Measured 2026-11-19: 1.45x (Tet4) and 1.29x (Tet10). Every charged store (stiffness,
        // consistent mass and damping patterns, contribution stream, hierarchy, proof
        // inventory, recovery) is held; the plan has no slack to remove at this size. The
        // coarse grid's dense factor allocates only its own n² values: a BLAS packing buffer
        // sized from the host cache (132 MiB on a 33 MiB-L3 host) once tripled the peak.
        assert!(
            planned <= 2 * peak as u64,
            "{order:?}: plan {planned} exceeds twice the measured peak {peak}"
        );
    }
}

/// The proving factorization's plan covers the measured peak heap of the factor solve: the
/// assembled stiffness, the solver's identity-constrained copy, the ordering graph and the
/// Cholesky factor with its scratch. The allocation counter is per thread; the default static
/// options solve serially.
pub(super) fn factor_plan_covers_the_measured_solve() {
    use crate::planning::resource::{
        build_static_resource_plan_selecting, LocalExecutionPlan, StaticResourcePreflight,
        StaticSolvePath, StaticSolveSelection,
    };
    use crate::topology::measure_test_allocations as measured;
    let model = fixture_model(FixtureId::CantileverLinearStatic);
    // Tet4 cantilevers of 8 to 12 divisions are left out: their exact Cholesky fill exceeds
    // the envelope planned on the superset pattern, so the solve refuses before numeric
    // factorization (fail closed) and there is no factor peak to measure.
    for divisions in [7, 8] {
        let order = ElementOrder::Tet10;
        let mesh = structured_cantilever(divisions, order);
        let constraints =
            crate::constraints::CanonicalStructuralConstraintPlan::compile(&model, &mesh).unwrap();
        let fields = crate::post::fields::structural_static_observable_field_definitions().unwrap();
        let observations = crate::results::observation::resolve_structural_observation_plan(
            &model.sequence.steps[0],
            &model,
            Some(&mesh),
            &constraints,
            &fields,
            crate::results::observation::ObservationLimits::default(),
        )
        .unwrap();
        let plan = build_static_resource_plan_selecting(
            StaticResourcePreflight {
                compilation: None,
                prepared_inputs: None,
                model: &model,
                step: &model.sequence.steps[0],
                backend: ComputeBackend::Cpu,
                preconditioner: SpdPreconditionerKind::Auto,
                observation_execution:
                    crate::results::observation::ObservationExecutionPolicy::serial(),
                mesh: Some(&mesh),
                constraints: &constraints,
                observations: &observations,
                accelerator_requests: &[],
                local_execution: LocalExecutionPlan::serial(),
            },
            StaticSolveSelection::Recorded(StaticSolvePath::ProvingFactorization),
        )
        .unwrap();
        let (run, _, peak) = measured(|| solve(&model, &mesh, SpdPreconditionerKind::Direct));
        assert_eq!(
            run.structural_static_convergence
                .as_ref()
                .unwrap()
                .operator_proof,
            StaticOperatorProof::SparseCholesky
        );
        let planned = plan.request.memory_bytes;
        eprintln!(
            "factor static {order:?} {divisions}: nodes {} measured peak {peak} B, planned {planned} B, ratio {:.2}; breakdown {:?}",
            mesh.topology.nodes.len(),
            planned as f64 / peak as f64,
            plan.breakdown
        );
        assert!(
            peak as u64 <= planned,
            "{order:?}: peak {peak} above {planned}"
        );
        // Measured 2026-11-15: 1.75x (7 divisions) and 1.65x (8). The plan also holds the
        // factor envelope's 25% headroom, the mass and damping patterns a static solve does not
        // assemble, and fixed reservations that dominate at this size.
        assert!(
            planned <= 2 * peak as u64,
            "{order:?}: plan {planned} exceeds twice the measured peak {peak}"
        );
    }
}
