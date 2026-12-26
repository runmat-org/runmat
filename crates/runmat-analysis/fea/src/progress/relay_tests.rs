use super::*;
use crate::progress::FeaProgressPhase;
use std::time::Duration;

fn recording() -> (Arc<ProgressRelay>, Arc<Mutex<Vec<FeaProgressEvent>>>) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    let relay = ProgressRelay::new(Arc::new(move |event| sink.lock().unwrap().push(event)));
    (relay, events)
}

fn event(status: FeaProgressStatus, current: Option<u64>) -> FeaProgressEvent {
    FeaProgressEvent {
        operation: "test".into(),
        phase: FeaProgressPhase::MeshPrep,
        status,
        message: "Meshing faces".into(),
        current,
        total: current.map(|_| 100),
        fraction: current.map(|current| current as f64 / 100.0),
        metadata: BTreeMap::new(),
        solver: None,
    }
}

#[test]
fn heartbeats_repeat_the_last_count_every_two_seconds_while_a_phase_is_open() {
    let (relay, events) = recording();
    let origin = Instant::now();
    let after = |millis| origin + Duration::from_millis(millis);
    assert!(!relay.heartbeat_at(after(5_000)), "no phase is open yet");
    relay.emit_at(event(FeaProgressStatus::Started, None), after(0));
    relay.emit_at(event(FeaProgressStatus::Advanced, Some(40)), after(500));
    assert!(!relay.heartbeat_at(after(2_000)));
    assert!(relay.heartbeat_at(after(2_500)));
    assert!(!relay.heartbeat_at(after(3_000)));
    assert!(relay.heartbeat_at(after(4_500)));
    relay.emit_at(event(FeaProgressStatus::Completed, None), after(4_600));
    assert!(
        !relay.heartbeat_at(after(9_000)),
        "a closed phase sends no heartbeats"
    );

    let events = events.lock().unwrap();
    let heartbeats = events
        .iter()
        .filter(|event| event.metadata.contains_key(HEARTBEAT_METADATA))
        .collect::<Vec<_>>();
    assert_eq!(heartbeats.len(), 2);
    for (heartbeat, elapsed) in heartbeats.iter().zip(["2500", "4500"]) {
        assert_eq!(heartbeat.status, FeaProgressStatus::Advanced);
        assert_eq!(heartbeat.current, Some(40));
        assert_eq!(heartbeat.message, "Meshing faces");
        assert_eq!(heartbeat.metadata[ELAPSED_METADATA], elapsed);
    }
    assert_eq!(events.len(), 5);
}

#[test]
fn heartbeats_after_a_solve_repeat_the_result_step_with_its_own_time() {
    let (relay, events) = recording();
    let origin = Instant::now();
    let after = |seconds| origin + Duration::from_secs(seconds);
    let step = |phase, status, message: &str| FeaProgressEvent {
        phase,
        message: message.into(),
        ..event(status, None)
    };
    use FeaProgressPhase::{ArtifactPersistence, Postprocess, Solve};
    use FeaProgressStatus::{Advanced, Completed, Started};
    relay.emit_at(step(Solve, Started, "Solving"), after(0));
    relay.emit_at(
        step(Solve, Advanced, "Factorization finished in 67.3 s"),
        after(100),
    );
    // Each later step: when it is reported, and how long its phase has been open at the heartbeat.
    for (phase, status, message, at, open_ms) in [
        (Postprocess, Advanced, "Computing", 103, "10000"),
        (Postprocess, Started, "Checking the results", 400, "10000"),
        (ArtifactPersistence, Started, "Preparing", 900, "10000"),
        (ArtifactPersistence, Advanced, "Saving", 1000, "110000"),
    ] {
        relay.emit_at(step(phase, status, message), after(at));
        assert!(relay.heartbeat_at(after(at + 10)));
        let events = events.lock().unwrap();
        let heartbeat = events.last().unwrap();
        assert!(heartbeat.metadata.contains_key(HEARTBEAT_METADATA));
        assert_eq!(
            (heartbeat.phase, heartbeat.message.as_str()),
            (phase, message)
        );
        assert_eq!(heartbeat.metadata[ELAPSED_METADATA], open_ms);
    }
    // The solve is announced as finished while its results are still being computed.
    relay.emit_at(step(Solve, Completed, "Solved"), after(1_020));
    assert!(relay.heartbeat_at(after(1_030)));
    assert_eq!(events.lock().unwrap().last().unwrap().message, "Saving");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn the_heartbeat_thread_stops_with_its_guard() {
    let (relay, events) = recording();
    relay.emit(event(FeaProgressStatus::Started, None));
    let guard = relay.spawn_heartbeat();
    drop(guard);
    assert_eq!(events.lock().unwrap().len(), 1);
}
