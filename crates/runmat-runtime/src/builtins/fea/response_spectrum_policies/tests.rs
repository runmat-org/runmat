use super::*;
use crate::builtins::fea::constraints::support::frame::coordinate_frame_global_builtin;
use crate::execution::value_codec::{decode_inline_value, encode_inline_value};

#[tokio::test]
async fn direction_is_normalized_and_portable() {
    let value = parameters::spectrum_direction(
        coordinate_frame_global_builtin(None)
            .await
            .expect("global frame"),
        Tensor::new(vec![3.0, 4.0, 0.0], vec![1, 3])
            .expect("direction tensor")
            .into(),
    )
    .await
    .expect("direction");
    let decoded =
        decode_inline_value(&encode_inline_value(&value).expect("encode")).expect("decode");
    assert_eq!(decoded, value);
    let direction = direction("test", &decoded).expect("typed direction");
    assert_eq!(direction.vector, [0.6, 0.8, 0.0]);
}

#[tokio::test]
async fn construction_and_evidence_reject_invalid_sources_and_ranges() {
    let constant = super::super::signals::acceleration_constant(
        "constant".into(),
        Tensor::new(vec![0.0, 0.0, 0.0], vec![1, 3])
            .expect("acceleration tensor")
            .into(),
    )
    .await
    .expect("constant acceleration");
    let error = parameters::derived_exact(constant)
        .await
        .expect_err("constant acceleration is not a history");
    assert!(error.to_string().contains("time-domain acceleration"));

    let error = parameters::spectrum_evidence(1.01.into(), 0.0.into())
        .await
        .expect_err("sampling adequacy above one must fail");
    assert!(error.to_string().contains("[0, 1]"));
}
