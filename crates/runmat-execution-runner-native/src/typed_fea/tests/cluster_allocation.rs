//! A study sent to a cluster plans with the cores its workers are requested with, never with the
//! cores of the machine that sends it.
use super::*;

fn source(resources: &str) -> String {
    format!(
        r#"
geometry part {{
 construct {{ feature body = box(width = 1 m, depth = 1 m, height = 1 m); result = feature.body }}
}}
mesh volume on geometry.part {{ tetrahedra {{ order = linear; target_size = 1 m; maximum_deviation = 0.02 m }} }}
model structure {{}}
execution scale {{
 resources {{ {resources} }}
}}
study static {{
 geometry = geometry.part; mesh = mesh.volume; model = model.structure
 execution = execution.scale
 analysis solve {{ structural static {{}} }}
 output displacement = analysis.solve.field.node.displacement
}}
"#
    )
}

/// Prepares the study on a machine with `cores` cores, for a cluster or for this machine.
async fn prepared(resources: &str, cores: u32, cluster: bool) -> Result<PreparedFeaStudy, String> {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("study.fea");
    std::fs::write(&path, source(resources)).unwrap();
    let mut session = runmat_core::RunMatSession::with_options(false, false).unwrap();
    let checked = session.load_and_check_fea_source_path(&path).await.unwrap();
    let selector = FeaRootSelector::Study {
        id: "static".into(),
    };
    let ResolvedFeaRoot::Study(study) = checked.resolve_root(Some(&selector)).unwrap() else {
        panic!("expected the authored study")
    };
    let options = LocalFeaExecutionOptions::default();
    crate::machine_capacity::TEST_CORES.set(Some(cores));
    let result = if cluster {
        prepare_checked_fea_study_for_cluster(&checked, study, &[], "cluster-cores", &options).await
    } else {
        prepare_checked_fea_study(&checked, study, &[], "cluster-cores", &options).await
    };
    crate::machine_capacity::TEST_CORES.set(None);
    result
}

/// The main program accepts a worker with exactly `threads` cores, and the result is expected
/// from the same number.
fn assert_plans_with(prepared: PreparedFeaStudy, threads: u16) {
    let plan = prepared.root.local_execution;
    assert_eq!(plan.thread_count().get(), threads);
    let root = crate::prepare_structural_study_root(prepared.root).unwrap();
    assert_eq!(root.result_expectation().local_execution, plan);
    let worker = |cores: u64| runmat_execution_transport_native::control::ResourceRequest {
        cpu_millicores: cores * 1_000,
        memory_bytes: 1 << 30,
        scratch_bytes: 1 << 30,
        accelerators: Vec::new(),
        maximum_wall_millis: 60_000,
    };
    let admit = |cores| {
        crate::remote::exact_structural_study::admit_analysis_task_resources(
            &worker(cores),
            &[],
            plan,
            None,
        )
    };
    let task = admit(u64::from(threads)).unwrap();
    assert_eq!(task.cpu_millicores, u32::from(threads) * 1_000);
    assert!(admit(u64::from(threads) + 1).is_err());
}

#[tokio::test]
async fn a_study_without_a_setting_plans_with_one_core_on_a_cluster() {
    assert_plans_with(prepared("", 8, true).await.unwrap(), 1);
}

#[tokio::test]
async fn the_setting_is_the_plan_on_a_cluster_whatever_machine_sends_it() {
    for cores in [2, 8, 32] {
        let study = prepared("cpu_threads_per_worker = 4", cores, true).await;
        assert_plans_with(study.unwrap(), 4);
    }
}

#[tokio::test]
async fn a_small_machine_can_ask_for_more_workers_than_it_has_cores() {
    let study = prepared("workers = 3", 2, true).await.unwrap();
    assert_eq!(study.workers, 3);
    assert_plans_with(study, 1);
}

#[tokio::test]
async fn a_study_on_this_machine_still_plans_with_its_cores() {
    let threads = |study: PreparedFeaStudy| study.root.local_execution.thread_count().get();
    assert_eq!(threads(prepared("", 8, false).await.unwrap()), 8);
    assert_eq!(threads(prepared("workers = 2", 8, false).await.unwrap()), 4);
    let set = prepared("cpu_threads_per_worker = 4", 8, false).await;
    assert_eq!(threads(set.unwrap()), 4);
    for resources in ["workers = 3", "cpu_threads_per_worker = 4"] {
        let refusal = prepared(resources, 2, false).await.err().unwrap();
        assert!(refusal.contains("available CPU capacity"), "{refusal}");
    }
}
