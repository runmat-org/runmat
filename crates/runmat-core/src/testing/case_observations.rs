//! Both local and selected-worker runs observe the same lifecycle intervals.
use std::collections::BTreeMap;
use std::time::Duration;

use runmat_runtime::context::{
    RuntimeContext, RuntimeObservationClockMode, RuntimePhysicalClockObservation,
    RuntimePhysicalObservationClock,
};
use runmat_runtime::runtime_error::RuntimeErrorOwner;
use runmat_test::context::TestExecutionContext;
use runmat_test::discovery::FrozenTestRunSnapshot;
use runmat_test::identity::TestId;
use runmat_test::result::{ObservedTestDuration, PortableTestException, TestExceptionSource};

pub(super) struct CaseTiming {
    clock: Option<RuntimePhysicalObservationClock>,
    started: Option<RuntimePhysicalClockObservation>,
    durations: BTreeMap<TestId, Duration>,
}

impl CaseTiming {
    pub(super) fn new(runtime: &RuntimeContext) -> Self {
        Self {
            clock: runtime
                .service_ports()
                .physical_observation_clock(RuntimeObservationClockMode::Performance)
                .ok()
                .flatten(),
            started: None,
            durations: BTreeMap::new(),
        }
    }

    pub(super) fn observe(&mut self, context: &TestExecutionContext, entering: bool) {
        if entering {
            self.started = self.clock.as_ref().and_then(|clock| clock.observe());
        } else if let Some(duration) = self
            .clock
            .as_ref()
            .zip(self.started.take())
            .and_then(|(clock, start)| clock.observe()?.checked_elapsed_since(&start).ok())
        {
            let elapsed = self.durations.entry(context.test_id.clone()).or_default();
            *elapsed = elapsed.saturating_add(duration);
        }
    }

    pub(super) fn into_durations(self) -> BTreeMap<TestId, Duration> {
        self.durations
    }

    pub(super) fn into_wire(self) -> Vec<ObservedTestDuration> {
        self.durations
            .into_iter()
            .map(|(id, duration)| ObservedTestDuration::new(id, duration))
            .collect()
    }
}

pub(super) fn capture_exception(
    sequence: u64,
    original: RuntimeErrorOwner,
    snapshot: &FrozenTestRunSnapshot,
) -> Result<PortableTestException, String> {
    use runmat_runtime::CallFrameDiagnosticSource;
    let sources = original
        .context
        .call_frames
        .iter()
        .map(|frame| match &frame.diagnostic_source {
            Some(CallFrameDiagnosticSource::Local { display_name, text }) => {
                let mut matching = snapshot.sources.iter().filter(|source| {
                    source.relative_path.as_str() == &**display_name
                        && source.content.as_str() == &**text
                });
                let source = matching
                    .next()
                    .filter(|_| matching.next().is_none())
                    .ok_or("exception frame has no unique frozen source")?;
                Ok(Some(TestExceptionSource {
                    owner_identity: source.owner_identity.clone(),
                    relative_path: source.relative_path.clone(),
                    content_revision: runmat_execution::Digest::sha256(source.content.as_bytes()),
                }))
            }
            None if frame.source_id.is_none() => Ok(None),
            _ => Err("exception frame lacks its original frozen diagnostic source"),
        })
        .collect::<Result<Vec<_>, &str>>()?;
    let exception = runmat_runtime::testing::encode_observed_test_exception(original)?;
    Ok(PortableTestException {
        event_sequence: sequence,
        exception,
        sources,
    })
}
