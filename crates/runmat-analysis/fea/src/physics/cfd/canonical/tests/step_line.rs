//! The progress line of each flow step against the solve it reports.
use super::*;
use crate::progress::{
    replace_fea_progress_context, FeaProgressContext, FeaProgressEvent, DETAIL_METADATA,
    HOST_LOG_METADATA,
};
use std::sync::{Arc, Mutex};

/// Every flow step reports one line; its error is above the target until the step that is
/// accepted, and that step meets it.
#[test]
fn the_flow_line_reaches_its_target_exactly_at_the_accepted_step() {
    let events = Arc::new(Mutex::new(Vec::<FeaProgressEvent>::new()));
    let sink = events.clone();
    let _context = replace_fea_progress_context(FeaProgressContext {
        handler: Some(Arc::new(move |event| sink.lock().unwrap().push(event))),
        ..Default::default()
    });
    let mut fixture = fixture::case(3, ReferenceCase::Convective, false);
    fixture.policy.physical_relative_tolerance = 1e-8;
    let result = CanonicalFluidProblem::prepare(fixture.input())
        .unwrap()
        .solve()
        .unwrap();
    let steps = events
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.metadata.contains_key(HOST_LOG_METADATA))
        .cloned()
        .collect::<Vec<_>>();
    assert_eq!(steps.len(), result.outer_iterations);
    assert!(steps.len() > 1, "the case must take several flow steps");
    for (index, event) in steps.iter().enumerate() {
        let step = index + 1;
        assert_eq!((event.current, event.total), (Some(step as u64), None));
        assert!(event.metadata[DETAIL_METADATA].starts_with(&format!("flow step {step}: ")));
        let error = event
            .message
            .strip_prefix(&format!("Flow step {step}: remaining error "))
            .and_then(|rest| rest.strip_suffix(", target 1e-8"))
            .unwrap_or_else(|| panic!("unexpected line: {}", event.message));
        let error: f64 = error.parse().unwrap();
        assert_eq!(error <= 1e-8, step == steps.len(), "{}", event.message);
    }
}
