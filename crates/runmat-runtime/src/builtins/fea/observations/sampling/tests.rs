use futures::executor::block_on;

use super::*;

fn event_payload(value: &Value) -> ObservationEvent {
    object_payload::<TypedStudyValue<ObservationEvent>>("test", value, EVENT_CLASS)
        .unwrap()
        .value
}

#[test]
fn event_constructors_preserve_their_domain_owner() {
    assert_eq!(
        event_payload(&block_on(event_first_yield()).unwrap()),
        ObservationEvent::Solver(SolverObservationEvent::FirstYield)
    );
    assert_eq!(
        event_payload(&block_on(event_peak()).unwrap()),
        ObservationEvent::Series(SeriesObservationEvent::PeakResponse)
    );
    assert_eq!(
        event_payload(&block_on(event_accuracy()).unwrap()),
        ObservationEvent::Accuracy(AccuracyObservationEvent::CriterionCrossing)
    );
}

#[test]
fn sampling_event_keeps_the_typed_event() {
    let event = block_on(event_contact()).unwrap();
    let policy = block_on(sampling_event(event)).unwrap();
    let payload =
        object_payload::<TypedStudyValue<SamplingPolicy>>("test", &policy, SAMPLING_CLASS).unwrap();
    assert_eq!(
        payload.value,
        SamplingPolicy::Event(ObservationEvent::Solver(
            SolverObservationEvent::ContactStatusChange,
        ))
    );
}
