use super::*;
use futures::executor::block_on;

#[test]
fn policies_are_closed_typed_and_portable() {
    let interpolation = block_on(interpolation_linear()).unwrap();
    let extrapolation = block_on(extrapolation_reject()).unwrap();
    let approach = block_on(sample_approach_left_limit()).unwrap();
    let continuity = block_on(point_continuity_right()).unwrap();
    assert_eq!(
        interpolation_from_value("test", &interpolation).unwrap(),
        SignalInterpolation::Linear
    );
    assert_eq!(
        extrapolation_from_value("test", &extrapolation).unwrap(),
        SignalExtrapolation::Reject
    );
    assert_eq!(
        sample_approach_from_value("test", &approach).unwrap(),
        SignalSampleApproach::LeftLimit
    );
    assert_eq!(
        point_continuity_from_value("test", &continuity).unwrap(),
        SignalPointContinuity::Right
    );
    for value in [interpolation, extrapolation, approach, continuity] {
        let encoded = crate::execution::value_codec::encode_inline_value(&value).unwrap();
        assert_eq!(
            crate::execution::value_codec::decode_inline_value(&encoded).unwrap(),
            value
        );
    }
}
