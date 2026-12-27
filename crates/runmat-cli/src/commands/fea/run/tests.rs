use runmat_analysis_core::{
    AcceleratorPreference, AuthoredExecutionPolicy, BackendPreference, CooperativePolicy,
    ExecutionResourceLimits, FanoutPolicy, PlacementPreference, ResiliencePolicy,
};
use runmat_config::project::{ProjectAcceleratorProfile, ProjectExecutionProfile};

use super::super::preparation::{portable_root, prepare_study};
use super::packing::{prepare_sweep_root, worker_cpu_millicores};
use super::*;

fn remote_target() -> ExecutionTarget {
    ExecutionTarget::Remote(RemoteExecutionTarget {
        cluster: "gpu-cluster".into(),
        project: None,
        queue: "gpu".into(),
        trust_identity: "sha256:worker".into(),
        idempotency_key: None,
        workers: 2,
        detach: false,
    })
}

fn policy(accelerators: AcceleratorPreference) -> AuthoredExecutionPolicy {
    AuthoredExecutionPolicy {
        module_path: "project/main.fea".into(),
        policy_id: "scale".into(),
        placement: PlacementPreference::Cluster {
            profile: Some("gpu".into()),
        },
        backend: BackendPreference::Accelerator,
        resources: ExecutionResourceLimits {
            workers: None,
            cpu_threads_per_worker: Some(1),
            maximum_memory_bytes_per_worker: None,
            accelerators,
        },
        fanout: FanoutPolicy::default(),
        cooperative: CooperativePolicy::default(),
        resilience: ResiliencePolicy::default(),
    }
}

#[test]
fn remote_accelerator_planning_requires_and_retains_exact_profile_allocation() {
    let profile = ProjectExecutionProfile {
        cluster: "gpu-cluster".into(),
        queue: Some("gpu".into()),
        trust_identity: Some("sha256:worker".into()),
        accelerator: Some(ProjectAcceleratorProfile {
            class: "metal".into(),
            memory_bytes: 16 << 30,
        }),
    };
    let allocation = resolve_compute_allocation(
        Some(&policy(AcceleratorPreference::Required)),
        &thermal_steps(),
        &remote_target(),
        Some(&profile),
    )
    .unwrap();
    assert_eq!(allocation.backend, runmat_analysis_fea::ComputeBackend::Gpu);
    assert_eq!(allocation.accelerators.len(), 1);
    assert_eq!(
        allocation.accelerators[0].class,
        runmat_execution::resource::AcceleratorClass::new("metal").unwrap()
    );
    assert_eq!(
        allocation.accelerators[0].minimum_allocation_bytes,
        16 << 30
    );

    let error = resolve_compute_allocation(
        Some(&policy(AcceleratorPreference::Required)),
        &thermal_steps(),
        &remote_target(),
        None,
    )
    .unwrap_err();
    assert!(format!("{error:#}").contains("FEA_ACCELERATOR_REQUIRED"));
    // Without the strict option a missing device falls back to the CPU reference.
    let fallback = resolve_compute_allocation(
        Some(&policy(AcceleratorPreference::Preferred)),
        &thermal_steps(),
        &remote_target(),
        None,
    )
    .unwrap();
    assert_eq!(fallback.backend, runmat_analysis_fea::ComputeBackend::Cpu);
    assert!(fallback.accelerators.is_empty());
}

fn thermal_steps() -> Vec<runmat_analysis_core::ProcedureStep> {
    vec![runmat_analysis_core::ProcedureStep::thermal_transient(
        "thermal_1",
    )]
}

#[test]
fn families_without_a_device_path_fall_back_unless_the_accelerator_is_required() {
    let profile = ProjectExecutionProfile {
        cluster: "gpu-cluster".into(),
        queue: Some("gpu".into()),
        trust_identity: Some("sha256:worker".into()),
        accelerator: Some(ProjectAcceleratorProfile {
            class: "metal".into(),
            memory_bytes: 16 << 30,
        }),
    };
    let steps = vec![runmat_analysis_core::ProcedureStep::structural_static(
        "static_1",
    )];
    let fallback = resolve_compute_allocation(
        Some(&policy(AcceleratorPreference::Preferred)),
        &steps,
        &remote_target(),
        Some(&profile),
    )
    .unwrap();
    assert_eq!(fallback.backend, runmat_analysis_fea::ComputeBackend::Cpu);
    assert!(fallback.accelerators.is_empty());
    let error = resolve_compute_allocation(
        Some(&policy(AcceleratorPreference::Required)),
        &steps,
        &remote_target(),
        Some(&profile),
    )
    .unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains("FEA_ACCELERATOR_REQUIRED"), "{message}");
    assert!(message.contains("structural static"), "{message}");
}

/// A study and a sweep over it, with `resources` in their execution policy.
fn cluster_source(resources: &str) -> String {
    format!(
        r#"
geometry part {{
    construct {{ feature body = box(width = 1 m, depth = 1 m, height = 1 m); result = feature.body }}
}}
mesh volume on geometry.part {{
    tetrahedra {{ order = linear; target_size = 1 m; maximum_deviation = 0.02 m }}
}}
model structure {{}}
execution scale {{
    resources {{ {resources} }}
}}
study static {{
    geometry = geometry.part
    mesh = mesh.volume
    model = model.structure
    execution = execution.scale
    input load : force {{ default = 1 kN }}
    analysis solve {{ structural static {{}} }}
    output displacement = analysis.solve.field.node.displacement
}}
sweep loads over study.static {{
    axis load {{
        low = 0.5 kN
        high = 1.5 kN
    }}
}}
"#
    )
}

/// The cores requested for each worker of the study and of the sweep, after checking that every
/// saved expectation plans with the same number.
async fn requested_cores(resources: &str) -> [i64; 2] {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("study.fea");
    std::fs::write(&path, cluster_source(resources)).unwrap();
    let cli = <Cli as clap::Parser>::try_parse_from(["runmat", "study.fea"]).unwrap();
    let config = RunMatRuntimeConfig::default();
    let source = super::super::source::check_source(&path, &cli, &config)
        .await
        .unwrap();
    assert!(
        source.check_result().status.is_valid(),
        "{:#?}",
        source.check_result()
    );
    let compute = FeaComputeAllocation {
        backend: runmat_analysis_fea::ComputeBackend::Cpu,
        accelerators: Vec::new(),
        placement: Default::default(),
    };
    let requested =
        |studies: &[runmat_execution_runner_native::StructuralStudyResultExpectation]| {
            let cpu = worker_cpu_millicores(studies).unwrap();
            for study in studies {
                assert_eq!(study.local_execution.checked_cpu_millicores().unwrap(), cpu);
            }
            crate::commands::job::submit::worker_resources(cpu, Vec::new(), None).cpu_millicores
        };

    let selector = runmat_runtime::analysis::FeaRootSelector::Study {
        id: "static".into(),
    };
    let ResolvedFeaRoot::Study(study) = source.resolve_root(Some(&selector)).unwrap() else {
        panic!("expected the study")
    };
    let prepared = prepare_study(&source, study, &[], "cores", &compute, &config)
        .await
        .unwrap();
    let study = portable_root(prepared.root).unwrap().result_expectation();

    let selector = runmat_runtime::analysis::FeaRootSelector::Sweep { id: "loads".into() };
    let ResolvedFeaRoot::Sweep(sweep) = source.resolve_root(Some(&selector)).unwrap() else {
        panic!("expected the sweep")
    };
    let cases = sweep.sweep.expand_cases(&sweep.study.study).unwrap();
    let prepared = prepare_sweep_root(&source, &sweep, &cases, "cores", &compute, &config)
        .await
        .unwrap();
    let sweep = prepared.root.result_expectation();
    assert_eq!(sweep.studies.len(), 2);

    [requested(&[study]), requested(&sweep.studies)]
}

#[tokio::test]
async fn a_cluster_worker_is_requested_with_the_cores_the_study_plans_with() {
    assert_eq!(requested_cores("").await, [1_000, 1_000]);
    assert_eq!(
        requested_cores("cpu_threads_per_worker = 4").await,
        [4_000, 4_000]
    );
}
