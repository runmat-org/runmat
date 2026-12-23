use super::*;

#[test]
fn unadmitted_selected_clock_cannot_be_restored_by_generic_injection() {
    let ports = RuntimeServicePorts::default();
    let clock = Rc::clone(ports.timing().unwrap());
    let weak = Rc::downgrade(&clock);
    let ports = ports.without_timing();
    assert_eq!(
        ports.timing().err().unwrap().identifier(),
        Some("RunMat:Clock:ServiceUnavailable")
    );
    assert!(ports.with_timing(clock).timing().is_err());
    assert!(
        weak.upgrade().is_none(),
        "an unavailable port retains no ambient implementation"
    );
}

#[test]
fn physical_observation_selection_preserves_mode_and_removed_port_authority() {
    use crate::context::RuntimeObservationClockMode::{Cpu, Performance, Processor, Real};
    let ports = RuntimeServicePorts::default();
    // Each documented timer mode has its own repeatable domain.
    #[cfg(not(target_arch = "wasm32"))]
    for mode in [Processor, Real, Cpu] {
        let first = ports.physical_observation_clock(mode).unwrap().unwrap();
        let again = ports.physical_observation_clock(mode).unwrap().unwrap();
        assert_eq!(first.domain(), again.domain());
        assert_eq!(first.mode(), mode);
        assert!(first.observe().is_some());
    }
    #[cfg(target_arch = "wasm32")]
    assert!(ports.physical_observation_clock(Cpu).unwrap().is_none());
    let clock = ports.physical_observation_clock(Performance).unwrap();
    #[cfg(not(target_arch = "wasm32"))]
    {
        let clock = clock.as_ref().unwrap();
        let repeated = ports
            .clone()
            .physical_observation_clock(Performance)
            .unwrap()
            .unwrap();
        assert_eq!(clock.domain(), repeated.domain());
        let independent = RuntimeServicePorts::default()
            .physical_observation_clock(Performance)
            .unwrap()
            .unwrap();
        assert_ne!(clock.domain(), independent.domain());
        let before = clock.observe().unwrap();
        let after = repeated.observe().unwrap();
        assert!(after.checked_elapsed_since(&before).is_ok());

        use crate::context::{measure_selected_benchmark, BenchmarkTask};
        let runtime = crate::context::RuntimeContext::new(Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ))
        .with_service_ports(ports.clone());
        let count = std::num::NonZeroUsize::new(2).unwrap();
        let mut observed = Vec::new();
        let completed = futures::executor::block_on(measure_selected_benchmark(
            &runtime,
            count,
            async |task| -> crate::BuiltinResult<()> {
                observed.push(task);
                Ok(())
            },
        ))
        .unwrap();
        assert_eq!(observed, BenchmarkTask::ORDER.repeat(2));
        let runmat_value::Value::Tensor(samples) = completed.value() else {
            panic!("one exact six-column timing matrix");
        };
        assert_eq!(samples.shape(), &[2, 6]);
        assert!(samples
            .as_f64_slice()
            .unwrap()
            .iter()
            .all(|seconds| seconds.is_finite() && *seconds >= 0.));

        observed.clear();
        let incomplete = futures::executor::block_on(measure_selected_benchmark(
            &runtime,
            count,
            async |task| -> crate::BuiltinResult<()> {
                observed.push(task);
                if task == BenchmarkTask::Graphics3d {
                    return Err(
                        crate::build_runtime_error("fixture: no graphics completion")
                            .with_identifier("RunMat:bench:FixtureGraphicsUnavailable")
                            .build(),
                    );
                }
                Ok(())
            },
        ));
        assert_eq!(observed, BenchmarkTask::ORDER);
        assert_eq!(
            incomplete.unwrap_err().identifier(),
            Some("RunMat:bench:FixtureGraphicsUnavailable")
        );
    }
    #[cfg(target_arch = "wasm32")]
    assert!(clock.is_some());
    let removed = ports.without_timing();
    assert_eq!(
        removed
            .physical_observation_clock(Performance)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Clock:ServiceUnavailable")
    );
    let runtime = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(removed.clone());
    let no_bench = futures::executor::block_on(crate::context::measure_selected_workload_column(
        &runtime,
        std::num::NonZeroUsize::new(1).unwrap(),
        async || -> crate::BuiltinResult<()> {
            panic!("missing physical clock must refuse before any workload")
        },
    ));
    assert_eq!(
        no_bench.unwrap_err().identifier(),
        Some("RunMat:Clock:ServiceUnavailable")
    );
    assert_eq!(
        removed
            .with_timing(crate::context::timing::platform_service())
            .physical_observation_clock(Performance)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Clock:ServiceUnavailable")
    );
}
