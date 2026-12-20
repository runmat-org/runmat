use super::*;
use crate::builtins::fea::constraints::support::frame::coordinate_frame_global_builtin;
use crate::execution::value_codec::{decode_inline_value, encode_inline_value};

async fn valid_spectrum() -> BuiltinResult<Value> {
    let axis = super::super::response_spectrum_policies::parameters::frequency_axis(
        Tensor::new(vec![5.0, 10.0, 20.0], vec![1, 3])?.into(),
    )
    .await?;
    let damping =
        super::super::response_spectrum_policies::parameters::damping_ratio(0.05.into()).await?;
    let response =
        super::super::response_spectrum_policies::choices::response_absolute_acceleration().await?;
    let envelope = super::super::response_spectrum_policies::choices::envelope_maximax().await?;
    let interpolation =
        super::super::response_spectrum_policies::choices::interpolation_frequency().await?;
    let extrapolation =
        super::super::response_spectrum_policies::choices::extrapolation_reject().await?;
    let direction = super::super::response_spectrum_policies::parameters::spectrum_direction(
        coordinate_frame_global_builtin(None).await?,
        Tensor::new(vec![1.0, 0.0, 0.0], vec![1, 3])?.into(),
    )
    .await?;
    let modal = super::super::response_spectrum_policies::choices::modal_cqc().await?;
    let directional = super::super::response_spectrum_policies::choices::directional_srss().await?;
    let correction =
        super::super::response_spectrum_policies::parameters::truncation_missing_mass(9.0.into())
            .await?;
    let truncation = super::super::response_spectrum_policies::parameters::modal_truncation(
        0.9.into(),
        correction,
    )
    .await?;
    let rigid_response =
        super::super::response_spectrum_policies::parameters::rigid_response_lindley_yow(
            9.0.into(),
        )
        .await?;
    let construction =
        super::super::response_spectrum_policies::parameters::authored_design().await?;
    let evidence = super::super::response_spectrum_policies::parameters::spectrum_evidence(
        0.95.into(),
        0.01.into(),
    )
    .await?;
    response_spectrum(crate::builtins::common::test_support::builtin_arguments(
        vec![
            Value::String("launch".into()),
            axis,
            Tensor::new(vec![12.0, 18.0, 9.0], vec![1, 3])?.into(),
            damping,
            response,
            envelope,
            interpolation,
            extrapolation,
            direction,
            modal,
            directional,
            truncation,
            rigid_response,
            construction,
            evidence,
            Value::String("sha256:launch-spectrum".into()),
        ],
    ))
    .await
}

#[tokio::test]
async fn typed_spectrum_round_trips_portably() {
    let value = valid_spectrum().await.expect("typed spectrum");
    let decoded =
        decode_inline_value(&encode_inline_value(&value).expect("encode")).expect("decode");
    let spectra = response_spectrum_vec_from_value(BUILTIN, &decoded).expect("decode class");
    assert_eq!(spectra.len(), 1);
    assert_eq!(spectra[0].spectrum_id.0, "launch");
    assert_eq!(
        spectra[0].resolved_ordinates().expect("authored ordinates"),
        [12.0, 18.0, 9.0]
    );
}
