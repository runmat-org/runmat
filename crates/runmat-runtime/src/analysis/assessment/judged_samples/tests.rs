use runmat_analysis_core::{AssessmentQuantity, AssessmentStatus, ObservationId};

use super::*;
use runmat_types::PhysicalDimension;

fn judged(values: &[f64]) -> Extremes {
    let evidence = |index: usize| ScalarObservationEvidence {
        observation_id: ObservationId("peak".into()),
        value: values[index],
        source_identity: Digest::sha256(index.to_string()),
        sample: Some(RecoveredFieldSample::TimeSeconds(index as f64)),
        entity: None,
        source_field_id: None,
        recovery_difference: None,
        joint_point: None,
    };
    let mut extremes = Extremes::at(0.0, evidence(0));
    for index in 1..values.len() {
        extremes.include(index as f64, evidence(index));
    }
    extremes
}

/// The status, the time that decided and the words for it.
fn verdict(
    values: &[f64],
    rule: impl Fn(AssessmentQuantity) -> AssessmentRule,
) -> (AssessmentStatus, f64, String) {
    let (_, _, mut definition) = super::super::tests::fixture();
    let dimension = runmat_types::physical::DynamicDimension::from(PhysicalDimension::LENGTH);
    definition.rule = rule(AssessmentQuantity::try_from_descriptor(dimension, 10.0).unwrap());
    let (result, evidence, judged) = judged(values)
        .assess(&definition, dimension, true)
        .unwrap()
        .unwrap();
    assert_eq!(judged.count as usize, values.len());
    let Some(RecoveredFieldSample::TimeSeconds(time)) = evidence.sample else {
        panic!("a judged value names its time");
    };
    (result.status, time, judged.message)
}

fn range(lower: f64) -> impl Fn(AssessmentQuantity) -> AssessmentRule {
    move |maximum| AssessmentRule::Range {
        minimum: AssessmentQuantity::try_from_descriptor(PhysicalDimension::LENGTH.into(), lower)
            .unwrap(),
        maximum,
    }
}

#[test]
fn a_maximum_holds_the_largest_value_and_a_minimum_the_smallest() {
    let maximum = |bound| AssessmentRule::Maximum { bound };
    let minimum = |bound| AssessmentRule::Minimum { bound };
    let hidden = [0.0, 12.0, 11.0, 5.0];
    let (status, time, message) = verdict(&hidden, maximum);
    assert_eq!((status, time), (AssessmentStatus::Failed, 1.0));
    assert_eq!(
        message,
        "Judged at all 4 computed times; the largest value is at 1 s."
    );
    let (status, time, _) = verdict(&[20.0, 12.0, 4.0, 15.0], minimum);
    assert_eq!((status, time), (AssessmentStatus::Failed, 2.0));
    let (status, time, _) = verdict(&[0.0, 9.0, 1.0], maximum);
    assert_eq!((status, time), (AssessmentStatus::Passed, 1.0));
}

#[test]
fn the_first_of_equal_values_decides() {
    let maximum = |bound| AssessmentRule::Maximum { bound };
    let minimum = |bound| AssessmentRule::Minimum { bound };
    assert_eq!(verdict(&[0.0, 7.0, 3.0, 7.0], maximum).1, 1.0);
    assert_eq!(verdict(&[30.0, 17.0, 23.0, 17.0], minimum).1, 1.0);
}

/// The value furthest outside decides a broken range, the one closest to a bound a kept one.
#[test]
fn a_range_judges_the_largest_and_the_smallest_value() {
    let both_broken = [5.0, 12.0, -30.0, 5.0];
    let (status, time, message) = verdict(&both_broken, range(0.0));
    assert_eq!((status, time), (AssessmentStatus::Failed, 2.0));
    assert!(
        message.contains("the smallest value is at 2 s"),
        "{message}"
    );
    let (status, time, _) = verdict(&[5.0, 12.0, 4.0, 5.0], range(0.0));
    assert_eq!((status, time), (AssessmentStatus::Failed, 1.0));
    let (status, time, _) = verdict(&[5.0, 9.0, 4.0, 5.0], range(0.0));
    assert_eq!((status, time), (AssessmentStatus::Passed, 1.0));
}

/// The start counts like every later time, and the message says how to leave it out.
#[test]
fn a_value_at_the_start_says_how_to_judge_the_end() {
    let (status, time, message) = verdict(&[0.0, 12.0, 11.0], |bound| AssessmentRule::Minimum {
        bound,
    });
    assert_eq!((status, time), (AssessmentStatus::Failed, 0.0));
    assert!(
        message.contains("the smallest value is at the start, 0 s.")
            && message.contains("over = time, at = [2 s])`"),
        "{message}"
    );
}
