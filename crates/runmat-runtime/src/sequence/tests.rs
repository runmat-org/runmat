use super::*;

#[test]
fn selection_rejects_plain_nonsingleton_and_selects_requested_prefix() {
    let error = ValueSequence::comma_separated(vec![Value::Num(1.0), Value::Num(2.0)])
        .unwrap()
        .resolve(
            SequenceUse::RequireSingle,
            SequenceResolutionContext::default(),
        )
        .unwrap_err();
    assert!(error.to_string().contains("requires one value"));

    assert_eq!(
        ValueSequence::comma_separated(vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0),])
            .unwrap()
            .resolve(
                SequenceUse::SelectPrefix { count: 2 },
                SequenceResolutionContext::default(),
            )
            .unwrap()
            .as_slice(),
        &[Value::Num(1.0), Value::Num(2.0)]
    );
}

#[test]
fn empty_and_zero_output_contexts_are_deterministic() {
    assert!(ValueSequence::empty()
        .resolve(SequenceUse::Discard, SequenceResolutionContext::default())
        .unwrap()
        .is_empty());
    assert!(ValueSequence::empty()
        .resolve(
            SequenceUse::SelectPrefix { count: 0 },
            SequenceResolutionContext::default(),
        )
        .unwrap()
        .is_empty());
    assert!(ValueSequence::empty()
        .resolve(
            SequenceUse::RequireSingle,
            SequenceResolutionContext::default()
        )
        .is_err());
}

#[test]
fn selection_rejects_output_counts_outside_the_artifact_domain() {
    let error = ValueSequence::empty()
        .resolve(
            SequenceUse::SelectPrefix {
                count: runmat_value::MAX_VALUE_SEQUENCE_OUTPUTS + 1,
            },
            SequenceResolutionContext::default(),
        )
        .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:OutputSequenceLimitExceeded")
    );
}
