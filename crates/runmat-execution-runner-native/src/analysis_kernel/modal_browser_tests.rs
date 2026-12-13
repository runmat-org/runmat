//! The browser's modal path against the native one, on one cantilever mesh.
//!
//! Native: the task the CLI's local placement prepares (four threads, the plan chooses its path
//! within the authored ceiling) solved by the native worker kernel. Browser: the same workload
//! prepared for one thread within a wasm32 instance's budget and solved on the serial host the
//! owned browser worker runs, by `execute_serial_structural_modal_with_capacity`, the function
//! `PreparedSerialFeaStudy` calls in the worker. The browser also solves with the LOBPCG path
//! forced, the path its planner falls back to when the factorization does not fit.
use super::NativeAnalysisKernel;
use runmat_analysis_core::{
    AnalysisConstraint, CoordinateFrame, IndependentDomain, ProcedureStep, ProcedureStepId,
    PropertyRegionTarget, RegionTarget, StructuralConstraint, StructuralConstraintKind,
};
use runmat_analysis_execution::{
    analysis_worker_capabilities, execute_reserved_serial_analysis,
    execute_serial_structural_modal_with_capacity, import_structural_modal_result,
    prepare_structural_modal_task, AnalysisHostResponse, ImportedStructuralModalResult,
    SerialAnalysisHost, StructuralModalTaskPreparation,
};
use runmat_analysis_fea::{
    execution::{StructuralModalWorkload, StructuralModalWorkloadInput},
    planning::resource::{
        recorded_modal_solve_path, LocalExecutionPlan, ModalSolveSelection, SubspaceSolvePath,
    },
    results::observation::ObservationExecutionPolicy,
    ComputeBackend, ModalConvergencePolicy, ModalTruncationPolicy,
};
use runmat_execution::{
    host::{ExecutionHostInventory, ExecutionHostTarget, EXECUTION_HOST_SCHEMA_VERSION},
    resource::{Capability, ResourceInventory},
    security::ExecutionTrustTier,
    Digest, LanguageCompatibilityMode, ProgramEnvironment, ProgramRevision,
};
use runmat_execution_artifact::{
    cache::MemoryObjectStore, object::ObjectInventoryLimits, ArtifactAccess,
};
use runmat_meshing_core::{
    fixtures::{fixture_boundary_selection, fixture_solid, layered_box_mesh},
    SolverMeshArtifact,
};
use std::collections::BTreeSet;

const LENGTH_M: f64 = 1.0;
const SECTION_M: f64 = 0.05;
const MODES: usize = 4;
/// One wasm32 instance's address space less a module baseline: the budget the browser plans
/// within (`BrowserMemoryPlatform::instance_budget_bytes` with a 64 MiB heap base).
const BROWSER_BUDGET_BYTES: u64 = (1 << 32) - (64 << 20);

fn environment() -> ProgramEnvironment {
    ProgramEnvironment::new(
        1,
        1,
        Digest::sha256(b"runtime"),
        Digest::sha256(b"catalog"),
        "matlab",
    )
    .unwrap()
}

fn fixed_end(mesh: &SolverMeshArtifact) -> RegionTarget {
    let mut target = RegionTarget::boundary(fixture_boundary_selection("beam_x_min"));
    let entities = mesh
        .topology
        .boundary_faces
        .iter()
        .flat_map(|face| face.provenance.iter())
        .filter(|entity| target.matches_persistent_entity(entity))
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    target.bind_resolved_entities(entities).unwrap();
    target
}

fn cantilever() -> (StructuralModalWorkload, SolverMeshArtifact) {
    let mesh = layered_box_mesh(
        [20, 3, 3],
        [LENGTH_M, SECTION_M, SECTION_M],
        &[(SECTION_M + 1.0, "beam")],
    );
    let mut model = runmat_analysis_fea::fixtures::fixture_model(
        runmat_analysis_fea::fixtures::FixtureId::CantileverLinearStatic,
    );
    model.thermal = None;
    model.thermo_mechanical = None;
    model.electro_thermal = None;
    model.electromagnetic = None;
    model.boundaries.clear();
    model.initial_conditions.clear();
    model.connectors.clear();
    model.response_spectra.clear();
    model.random_excitations.clear();
    model.excitations.clear();
    model.excitation_cases.clear();
    model.signals.clear();
    model.frame = CoordinateFrame::Global;
    let mut steel = model.materials[0].clone();
    steel.mass_density_kg_per_m3 = Some(runmat_types::physical::Quantity::new(7850.0));
    let material_id = steel.material_id.clone();
    model.materials = vec![steel];
    let mut assignment = model.material_assignments[0].clone();
    assignment.target = PropertyRegionTarget::solid(fixture_solid("beam"));
    assignment.expected_material_id = material_id.clone();
    assignment.assigned_material_id = material_id;
    model.material_assignments = vec![assignment];
    model.constraints = vec![AnalysisConstraint::Structural(StructuralConstraint {
        constraint_id: "fixed_end".into(),
        frame: CoordinateFrame::Global,
        kind: StructuralConstraintKind::Fixed {
            target: fixed_end(&mesh),
        },
    })];
    let mut step = ProcedureStep::structural_modal("modes");
    step.independent_domain = IndependentDomain::Eigenvalue {
        requested_count: MODES,
    };
    model.sequence.steps = vec![step];
    let workload = StructuralModalWorkload::new(StructuralModalWorkloadInput {
        model,
        step_id: ProcedureStepId("modes".into()),
        backend: ComputeBackend::Cpu,
        observation_execution: ObservationExecutionPolicy::scalable(),
        truncation: ModalTruncationPolicy::requested(MODES),
        convergence: ModalConvergencePolicy::exploratory(),
        residual_vector_directions: Vec::new(),
        prestress_transition: None,
    })
    .unwrap();
    (workload, mesh)
}

fn preparation(
    workload: &StructuralModalWorkload,
    mesh: &SolverMeshArtifact,
    local_execution: LocalExecutionPlan,
    solve_selection: ModalSolveSelection,
) -> StructuralModalTaskPreparation {
    StructuralModalTaskPreparation {
        local_execution,
        authored_study_digest: Digest::sha256(b"browser-modal-study"),
        frozen_project_digest: None,
        program_revision: ProgramRevision::new(
            Digest::sha256(b"graph"),
            Digest::sha256(b"source"),
            environment(),
        )
        .unwrap(),
        artifact_access: ArtifactAccess {
            authorization_scope: "browser-modal-test".into(),
            encryption_context: Digest::sha256(b"encryption"),
        },
        workload: workload.clone(),
        mesh: mesh.clone(),
        prestress_state: None,
        chunk_bytes: runmat_analysis_fea::execution::DEFAULT_ANALYSIS_CHUNK_BYTES,
        inventory_limits: ObjectInventoryLimits::default(),
        required_capabilities: BTreeSet::new(),
        accelerator_requests: Vec::new(),
        solve_selection,
    }
}

/// The CLI's local placement: the native worker kernel on a four-thread plan.
fn solve_natively(
    workload: &StructuralModalWorkload,
    mesh: &SolverMeshArtifact,
) -> (ImportedStructuralModalResult, SubspaceSolvePath) {
    let prepared = prepare_structural_modal_task(preparation(
        workload,
        mesh,
        LocalExecutionPlan::from_cpu_millicores(4_000).unwrap(),
        ModalSolveSelection::WithinCeiling {
            machine_memory_bytes: None,
        },
    ))
    .unwrap();
    let path = recorded_modal_solve_path(&prepared.resource_plan).unwrap();
    let limits = ObjectInventoryLimits::default();
    let mut store = MemoryObjectStore::new(limits).unwrap();
    prepared.program.write_to(&mut store).unwrap();
    let completed = execute_reserved_serial_analysis(
        &prepared.program.request,
        &mut store,
        &NativeAnalysisKernel,
        prepared.host.output_policy.chunk_bytes(),
        limits,
        &prepared.resource_plan.request,
    )
    .unwrap();
    let response = AnalysisHostResponse::completed(&prepared.host, &completed)
        .unwrap()
        .program_response();
    (
        import_structural_modal_result(&store, response, &prepared, limits).unwrap(),
        path,
    )
}

/// The owned browser worker's serial host and store, sized from the same budget.
fn solve_in_browser_host(
    workload: &StructuralModalWorkload,
    mesh: &SolverMeshArtifact,
    solve_selection: ModalSolveSelection,
) -> ImportedStructuralModalResult {
    let environment = environment();
    let host = ExecutionHostInventory {
        schema_version: EXECUTION_HOST_SCHEMA_VERSION,
        semantic_schema: environment.semantic_schema,
        compiler_schema: environment.compiler_schema,
        runtime_fingerprint: environment.runtime_fingerprint,
        catalog_fingerprint: environment.catalog_fingerprint,
        compatibility_modes: BTreeSet::from([
            LanguageCompatibilityMode::Matlab,
            LanguageCompatibilityMode::RunMat,
        ]),
        target: ExecutionHostTarget::BrowserWasm,
        capabilities: runmat_types::CapabilitySet(BTreeSet::from([
            runmat_types::CapabilityRequirement::HostRuntime,
            runmat_types::CapabilityRequirement::ParallelRuntime,
        ])),
        adapters: Vec::new(),
        process_stack_available: false,
        host_bridge_available: false,
        trust_tier: ExecutionTrustTier::CustomerTrusted,
    };
    let mut capabilities =
        analysis_worker_capabilities(std::iter::empty(), std::iter::empty(), false);
    capabilities.insert(Capability::BrowserWorker);
    let mut serial = SerialAnalysisHost::new(
        host,
        ResourceInventory {
            cpu_millicores: 1000,
            memory_bytes: BROWSER_BUDGET_BYTES,
            scratch_bytes: BROWSER_BUDGET_BYTES,
            accelerators: Vec::new(),
            capabilities,
        },
        Digest::sha256(b"owned-browser-fea"),
    )
    .unwrap();
    let mut store =
        MemoryObjectStore::new(ObjectInventoryLimits::admitted(BROWSER_BUDGET_BYTES)).unwrap();
    futures::executor::block_on(execute_serial_structural_modal_with_capacity(
        preparation(
            workload,
            mesh,
            LocalExecutionPlan::serial(),
            solve_selection,
        ),
        &mut store,
        &mut serial,
        &|| 1,
        &|| false,
        None,
    ))
    .unwrap()
}

fn frequencies(result: &ImportedStructuralModalResult) -> Vec<f64> {
    result
        .result
        .basis()
        .modes()
        .iter()
        .map(|mode| mode.frequency_hz())
        .collect()
}

fn assert_close(label: &str, native: &[f64], browser: &[f64], relative: f64) {
    assert_eq!(native.len(), browser.len(), "{label}: mode counts differ");
    for (index, (native, browser)) in native.iter().zip(browser).enumerate() {
        let difference = (native - browser).abs() / native.abs();
        assert!(
            difference <= relative,
            "{label}: mode {} native {native} Hz, browser {browser} Hz, relative {difference:e} > {relative:e}",
            index + 1
        );
    }
}

#[test]
fn browser_modal_frequencies_match_the_native_solve_of_the_same_mesh() {
    let (workload, mesh) = cantilever();
    let (native, native_path) = solve_natively(&workload, &mesh);
    let browser = solve_in_browser_host(
        &workload,
        &mesh,
        ModalSolveSelection::WithinCeiling {
            machine_memory_bytes: Some(BROWSER_BUDGET_BYTES),
        },
    );
    let lobpcg = solve_in_browser_host(
        &workload,
        &mesh,
        ModalSolveSelection::Forced {
            path: SubspaceSolvePath::PreconditionedLobpcg,
            machine_memory_bytes: Some(BROWSER_BUDGET_BYTES),
        },
    );
    let native_hz = frequencies(&native);
    let browser_hz = frequencies(&browser);
    let lobpcg_hz = frequencies(&lobpcg);
    println!(
        "cantilever {} nodes, {} tetrahedra; native path {native_path:?}",
        mesh.topology.nodes.len(),
        mesh.topology.volume_elements.len()
    );
    for (index, ((native, browser), lobpcg)) in native_hz
        .iter()
        .zip(&browser_hz)
        .zip(&lobpcg_hz)
        .enumerate()
    {
        println!(
            "mode {}: native {native:.6} Hz, browser {browser:.6} Hz, browser LOBPCG {lobpcg:.6} Hz",
            index + 1
        );
    }
    // The check-time estimate from counts alone against the browser's LOBPCG plan for the
    // same mesh.
    let lobpcg_plan = prepare_structural_modal_task(preparation(
        &workload,
        &mesh,
        LocalExecutionPlan::serial(),
        ModalSolveSelection::Forced {
            path: SubspaceSolvePath::PreconditionedLobpcg,
            machine_memory_bytes: Some(BROWSER_BUDGET_BYTES),
        },
    ))
    .unwrap()
    .resource_plan;
    let estimate = runmat_analysis_fea::planning::resource::estimate_modal_solid_from_counts(
        runmat_meshing_core::SolidMeshCounts {
            vertices: mesh.topology.nodes.len() as u64,
            tetrahedra: mesh.topology.volume_elements.len() as u64,
            boundary_facets: mesh.topology.boundary_faces.len() as u64,
            order: runmat_meshing_core::ElementOrder::Tet4,
        },
        workload.procedure_step().unwrap(),
        runmat_analysis_fea::study::StructuralStudyPlanningPolicy {
            backend: ComputeBackend::Cpu,
            numerics: runmat_analysis_fea::study::StructuralNumericalPlanningPolicy::production(),
        },
    )
    .unwrap();
    println!(
        "LOBPCG plan memory {} B, scratch {} B; count estimate memory {} B, scratch {} B",
        lobpcg_plan.request.memory_bytes,
        lobpcg_plan.request.scratch_bytes,
        estimate.memory_bytes,
        estimate.scratch_bytes
    );
    assert_eq!(native_hz.len(), MODES);
    assert!(native_hz.windows(2).all(|pair| pair[0] <= pair[1]));
    // Same path, one thread against four: equal to rounding.
    assert_close("browser", &native_hz, &browser_hz, 1.0e-9);
    // The fallback path converges to the same eigenvalues within the solver's tolerance.
    assert_close("browser LOBPCG", &native_hz, &lobpcg_hz, 1.0e-6);
}
