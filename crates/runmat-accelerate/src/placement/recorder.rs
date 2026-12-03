use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use once_cell::sync::Lazy;
use runmat_time::{duration_ns_saturating, Instant};
use runmat_types::RegionId;

use super::{
    PlacementAttribute, PlacementCorrelationId, PlacementEvent, PlacementEventKind,
    PlacementReport, PlacementTrace, PlacementVariant, PLACEMENT_REPORT_SCHEMA_VERSION,
};

const TRACE_CAPACITY: usize = 256;
const EVENT_CAPACITY: usize = 64;
const OPERATION_MAX_BYTES: usize = 128;
const REASON_MAX_BYTES: usize = 128;
const ATTRIBUTE_CAPACITY: usize = 16;
/// Event buffers kept from retired traces for the next traces to reuse, so a
/// loop that opens one trace per iteration stops allocating once warm.
const SPARE_EVENT_BUFFERS: usize = 8;

struct ActiveTrace {
    started: Instant,
    trace: PlacementTrace,
}

struct RecorderState {
    next_correlation: u64,
    active: HashMap<PlacementCorrelationId, ActiveTrace>,
    completed: VecDeque<PlacementTrace>,
    dropped_traces: u64,
    spare_events: Vec<Vec<PlacementEvent>>,
}

impl RecorderState {
    fn retire(&mut self, trace: PlacementTrace) {
        if self.spare_events.len() < SPARE_EVENT_BUFFERS {
            let mut events = trace.events;
            events.clear();
            self.spare_events.push(events);
        }
    }

    fn event_buffer(&mut self) -> Vec<PlacementEvent> {
        self.spare_events.pop().unwrap_or_default()
    }
}

impl Default for RecorderState {
    fn default() -> Self {
        Self {
            next_correlation: 1,
            active: HashMap::new(),
            completed: VecDeque::new(),
            dropped_traces: 0,
            spare_events: Vec::new(),
        }
    }
}

static RECORDER: Lazy<Mutex<RecorderState>> = Lazy::new(|| Mutex::new(RecorderState::default()));

#[cfg(test)]
mod test_scope;
#[cfg(test)]
pub(crate) use test_scope::ScopedRecorder;

fn with_recorder<R>(action: impl FnOnce(&mut RecorderState) -> R) -> R {
    #[cfg(test)]
    if let Some(recorder) = test_scope::current() {
        return action(&mut recorder.lock().unwrap_or_else(|error| error.into_inner()));
    }
    action(&mut RECORDER.lock().unwrap_or_else(|error| error.into_inner()))
}

#[derive(Debug)]
pub struct PlacementTraceContext {
    correlation: PlacementCorrelationId,
    enabled: bool,
    finished: bool,
}

impl PlacementTraceContext {
    pub fn correlation(&self) -> PlacementCorrelationId {
        self.correlation
    }

    pub fn event(
        &self,
        kind: PlacementEventKind,
        variant: Option<PlacementVariant>,
        reason: Option<&'static str>,
        duration_ns: Option<u64>,
        bytes: Option<u64>,
        attributes: &[PlacementAttribute],
    ) {
        if !self.enabled {
            return;
        }
        record_event(
            self.correlation,
            kind,
            variant,
            reason,
            duration_ns,
            bytes,
            attributes,
        );
    }

    /// Close a provider-dispatch scope without asserting device completion.
    pub fn submitted(mut self, variant: PlacementVariant, duration_ns: Option<u64>) {
        if self.enabled {
            record_event(
                self.correlation,
                PlacementEventKind::Queue,
                Some(variant),
                Some("provider_submission"),
                duration_ns,
                None,
                &[],
            );
            complete_trace(self.correlation);
        }
        self.finished = true;
    }

    pub fn complete(mut self, variant: Option<PlacementVariant>, duration_ns: Option<u64>) {
        if !self.enabled {
            self.finished = true;
            return;
        }
        record_event(
            self.correlation,
            PlacementEventKind::Complete,
            variant,
            None,
            duration_ns,
            None,
            &[],
        );
        complete_trace(self.correlation);
        self.finished = true;
    }

    pub fn fallback(
        mut self,
        variant: Option<PlacementVariant>,
        reason: &'static str,
        duration_ns: Option<u64>,
    ) {
        if !self.enabled {
            self.finished = true;
            return;
        }
        record_event(
            self.correlation,
            PlacementEventKind::Fallback,
            variant,
            Some(reason),
            duration_ns,
            None,
            &[],
        );
        complete_trace(self.correlation);
        self.finished = true;
    }
}

impl Drop for PlacementTraceContext {
    fn drop(&mut self) {
        if self.enabled && !self.finished {
            record_event(
                self.correlation,
                PlacementEventKind::Fallback,
                None,
                Some("trace_scope_dropped"),
                None,
                None,
                &[],
            );
            complete_trace(self.correlation);
        }
    }
}

pub fn begin_trace(
    operation: impl Into<Cow<'static, str>>,
    region: Option<RegionId>,
) -> PlacementTraceContext {
    let operation = bounded_token(operation.into(), OPERATION_MAX_BYTES, "unknown");
    with_recorder(|state| {
        while state.active.len().saturating_add(state.completed.len()) >= TRACE_CAPACITY {
            if let Some(evicted) = state.completed.pop_front() {
                state.dropped_traces = state.dropped_traces.saturating_add(1);
                state.retire(evicted);
            } else {
                break;
            }
        }
        if state.active.len() >= TRACE_CAPACITY {
            state.dropped_traces = state.dropped_traces.saturating_add(1);
            return PlacementTraceContext {
                correlation: PlacementCorrelationId(0),
                enabled: false,
                finished: false,
            };
        }
        let correlation = PlacementCorrelationId(state.next_correlation.max(1));
        state.next_correlation = state.next_correlation.saturating_add(1).max(1);
        let events = state.event_buffer();
        state.active.insert(
            correlation,
            ActiveTrace {
                started: Instant::now(),
                trace: PlacementTrace {
                    correlation,
                    region,
                    operation,
                    events,
                    dropped_events: 0,
                    complete: false,
                },
            },
        );
        PlacementTraceContext {
            correlation,
            enabled: true,
            finished: false,
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub fn record_event(
    correlation: PlacementCorrelationId,
    kind: PlacementEventKind,
    variant: Option<PlacementVariant>,
    reason: Option<&'static str>,
    duration_ns: Option<u64>,
    bytes: Option<u64>,
    attributes: &[PlacementAttribute],
) {
    with_recorder(|state| {
        let Some(active) = state.active.get_mut(&correlation) else {
            return;
        };
        if active.trace.events.len() >= EVENT_CAPACITY {
            active.trace.dropped_events = active.trace.dropped_events.saturating_add(1);
            return;
        }
        let sequence = u32::try_from(active.trace.events.len()).unwrap_or(u32::MAX);
        active.trace.events.push(PlacementEvent {
            sequence,
            elapsed_ns: duration_ns_saturating(active.started.elapsed()),
            kind,
            variant,
            reason: reason
                .map(|reason| bounded_token(Cow::Borrowed(reason), REASON_MAX_BYTES, "unknown")),
            duration_ns,
            bytes,
            attributes: attributes
                .iter()
                .take(ATTRIBUTE_CAPACITY)
                .cloned()
                .collect(),
        });
    });
}

pub fn complete_trace(correlation: PlacementCorrelationId) {
    with_recorder(|state| {
        let Some(mut active) = state.active.remove(&correlation) else {
            return;
        };
        active.trace.complete = true;
        while state.completed.len() >= TRACE_CAPACITY {
            if let Some(evicted) = state.completed.pop_front() {
                state.retire(evicted);
            }
            state.dropped_traces = state.dropped_traces.saturating_add(1);
        }
        state.completed.push_back(active.trace);
    });
}

pub fn report() -> PlacementReport {
    with_recorder(|state| {
        let mut traces = state.completed.iter().cloned().collect::<Vec<_>>();
        traces.extend(state.active.values().map(|active| active.trace.clone()));
        traces.sort_by_key(|trace| trace.correlation);
        PlacementReport {
            schema_version: PLACEMENT_REPORT_SCHEMA_VERSION,
            trace_capacity: TRACE_CAPACITY,
            event_capacity: EVENT_CAPACITY,
            traces,
            dropped_traces: state.dropped_traces,
        }
    })
}

pub fn reset() {
    with_recorder(|state| *state = RecorderState::default());
}

/// Trim and bound a token. Static tokens (every reason and most operations)
/// stay borrowed, so recording them does not allocate.
fn bounded_token(
    value: Cow<'static, str>,
    max_bytes: usize,
    fallback: &'static str,
) -> Cow<'static, str> {
    fn bound(value: &str, max_bytes: usize) -> Option<std::ops::Range<usize>> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return None;
        }
        let start = value.len() - value.trim_start().len();
        let mut end = trimmed.len().min(max_bytes);
        while !trimmed.is_char_boundary(end) {
            end -= 1;
        }
        Some(start..start + end)
    }
    match value {
        Cow::Borrowed(value) => {
            Cow::Borrowed(bound(value, max_bytes).map_or(fallback, |range| &value[range]))
        }
        Cow::Owned(value) => match bound(&value, max_bytes) {
            None => Cow::Borrowed(fallback),
            Some(range) if range == (0..value.len()) => Cow::Owned(value),
            Some(range) => Cow::Owned(value[range].to_owned()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn submitted_trace_closes_without_a_device_completion_event() {
        let _recorder = ScopedRecorder::new();
        let trace = begin_trace("submitted", None);
        let correlation = trace.correlation();
        trace.submitted(PlacementVariant::ProviderFusion, Some(7));
        let report = report();
        let trace = report
            .traces
            .iter()
            .find(|trace| trace.correlation == correlation)
            .unwrap();
        assert!(trace.complete);
        assert_eq!(trace.events.len(), 1);
        assert_eq!(trace.events[0].kind, PlacementEventKind::Queue);
        assert_eq!(
            trace.events[0].reason.as_deref(),
            Some("provider_submission")
        );
        assert_eq!(trace.events[0].duration_ns, Some(7));
        assert!(!trace
            .events
            .iter()
            .any(|event| event.kind == PlacementEventKind::Complete));
    }

    #[test]
    fn correlated_reports_are_bounded_ordered_and_redacted_by_contract() {
        let _recorder = ScopedRecorder::new();
        let trace = begin_trace("elementwise", None);
        trace.event(
            PlacementEventKind::Candidate,
            Some(PlacementVariant::SharedRuntime),
            Some("legacy_threshold"),
            Some(7),
            None,
            &[PlacementAttribute {
                key: "elements".into(),
                value: 42,
            }],
        );
        trace.complete(Some(PlacementVariant::SharedRuntime), Some(9));

        let report = report();
        assert_eq!(report.schema_version, PLACEMENT_REPORT_SCHEMA_VERSION);
        assert_eq!(report.traces.len(), 1);
        assert_eq!(report.traces[0].events.len(), 2);
        assert_eq!(report.traces[0].events[0].sequence, 0);
        assert_eq!(report.traces[0].events[1].sequence, 1);
        assert!(report.traces[0].complete);
        let json = serde_json::to_string(&report).unwrap();
        assert!(!json.contains("tensor_contents"));
        assert!(report.render_text().contains("elementwise"));
    }

    #[test]
    fn event_overflow_is_counted_without_growing_the_trace() {
        let _recorder = ScopedRecorder::new();
        let trace = begin_trace("bounded", None);
        for _ in 0..EVENT_CAPACITY + 5 {
            trace.event(PlacementEventKind::Queue, None, None, None, None, &[]);
        }
        let correlation = trace.correlation();
        drop(trace);
        let report = report();
        let trace = report
            .traces
            .iter()
            .find(|trace| trace.correlation == correlation)
            .unwrap();
        assert_eq!(trace.events.len(), EVENT_CAPACITY);
        assert_eq!(trace.dropped_events, 6);
    }

    #[test]
    fn active_trace_overflow_is_counted_without_growing_the_report() {
        let _recorder = ScopedRecorder::new();
        let traces = (0..TRACE_CAPACITY + 3)
            .map(|_| begin_trace("bounded-active", None))
            .collect::<Vec<_>>();

        let report = report();
        assert_eq!(report.traces.len(), TRACE_CAPACITY);
        assert_eq!(report.dropped_traces, 3);
        drop(traces);
    }

    #[test]
    fn completed_and_active_traces_share_one_capacity() {
        let _recorder = ScopedRecorder::new();
        for _ in 0..TRACE_CAPACITY {
            begin_trace("complete", None).complete(None, None);
        }

        let active = begin_trace("active", None);
        let report = report();
        assert_eq!(report.traces.len(), TRACE_CAPACITY);
        assert_eq!(report.dropped_traces, 1);
        assert!(report
            .traces
            .iter()
            .any(|trace| trace.correlation == active.correlation()));
        drop(active);
    }
}
