use super::*;
use crate::builtins::fea::{activations, observations};
use crate::execution::value_codec::{decode_inline_value, encode_inline_value};
use runmat_value::CellArray;

fn cell(values: Vec<Value>) -> Value {
    let columns = values.len();
    Value::Cell(CellArray::new(values, 1, columns).expect("valid row cell"))
}

#[test]
fn independent_domain_class_exposes_every_static_constructor() {
    super::super::ensure_value_classes_registered();
    let class = crate::class_registry::get_class(
        &runmat_types::ClassIdentity::new(INDEPENDENT_DOMAIN_CLASS).expect("class identity"),
    )
    .expect("registered fea.IndependentDomain");
    for builtin in [
        "fea.IndependentDomain.staticDomain",
        "fea.IndependentDomain.responseSpectra",
    ] {
        assert!(
            class
                .methods
                .values()
                .any(|method| method.function_name == builtin),
            "{builtin} is a static method of fea.IndependentDomain"
        );
    }
}

#[tokio::test]
async fn time_domain_requires_and_retains_a_positive_interval_count() {
    let domain = domain_time(
        Value::Num(0.0),
        Value::Num(0.0),
        Value::Num(2.0),
        Value::Num(20.0),
    )
    .await
    .unwrap();
    let decoded: IndependentDomain =
        from_typed_value("test", INDEPENDENT_DOMAIN_CLASS, &domain).unwrap();
    assert_eq!(
        decoded,
        IndependentDomain::TimeSeconds {
            origin: 0.0,
            start: 0.0,
            end: 2.0,
            interval_count: 20,
        }
    );
    assert!(domain_time(
        Value::Num(0.0),
        Value::Num(0.0),
        Value::Num(2.0),
        Value::Num(0.0),
    )
    .await
    .is_err());
}

#[tokio::test]
async fn response_spectrum_domain_retains_typed_spectrum_id() {
    let spectrum = runmat_analysis_core::ResponseSpectrum {
        spectrum_id: runmat_analysis_core::ResponseSpectrumId("launch".into()),
        abscissa: runmat_analysis_core::SpectrumAbscissa::FrequencyHertz(
            runmat_types::physical::Quantity::<runmat_types::physical::kind::Frequency, _>::new(
                vec![10.0, 20.0],
            ),
        ),
        ordinates: runmat_analysis_core::NumericalDataSource::authored(
            vec![1.0, 2.0],
            "sha256:launch",
        ),
        damping: runmat_analysis_core::SpectrumDamping::Ratio(0.05),
        response: runmat_analysis_core::SpectrumResponse::AbsoluteAcceleration,
        envelope: runmat_analysis_core::SpectrumEnvelope::Maximax,
        interpolation: runmat_analysis_core::SpectrumInterpolation::LinearFrequency,
        extrapolation: runmat_analysis_core::SpectrumExtrapolation::Reject,
        direction: runmat_analysis_core::SpectrumDirection {
            frame: runmat_analysis_core::CoordinateFrame::Global,
            vector: [0.0, 0.0, 1.0],
        },
        modal_combination: runmat_analysis_core::ModalCombination::CompleteQuadraticCombination,
        directional_combination: runmat_analysis_core::DirectionalCombination::Srss,
        truncation: runmat_analysis_core::ModalTruncationPolicy {
            minimum_cumulative_mass_ratio: 0.9,
            correction: runmat_analysis_core::ModalTruncationCorrection::MissingMass {
                zero_period_acceleration: 9.0,
            },
        },
        rigid_response: runmat_analysis_core::RigidResponsePolicy::Disabled,
        construction: runmat_analysis_core::SpectrumConstruction::AuthoredDesign,
        evidence: runmat_analysis_core::SpectrumEvidence {
            sampling_adequacy_ratio: 1.0,
            max_interpolation_error: None,
        },
    };
    let typed = super::super::serializable_to_object(
        "test",
        &ERROR_INTERNAL,
        super::super::response_spectra::RESPONSE_SPECTRUM_CLASS,
        &spectrum,
    )
    .unwrap();
    let domain = domain_response_spectra(typed).await.unwrap();
    let decoded: IndependentDomain =
        from_typed_value("test", INDEPENDENT_DOMAIN_CLASS, &domain).unwrap();
    assert_eq!(
        decoded,
        IndependentDomain::ResponseSpectra {
            spectrum_ids: vec![runmat_analysis_core::ResponseSpectrumId("launch".into())],
        }
    );
}

#[tokio::test]
async fn configured_sequence_round_trips_with_typed_study_contracts() {
    let _filesystem = runmat_filesystem::provider_override_lock();
    super::super::ensure_value_classes_registered();

    let object = activations::boundary("fixed".into())
        .await
        .expect("boundary reference");
    let lifecycle = activations::activate().await.expect("activation lifecycle");
    let activation = activations::activation(object, lifecycle)
        .await
        .expect("activation");

    let state = state_output(
        "equilibrium".into(),
        policy::state_structural_primary()
            .await
            .expect("state kind"),
        policy::completeness_complete()
            .await
            .expect("state completeness"),
        policy::persistence_canonical()
            .await
            .expect("state persistence"),
    )
    .await
    .expect("state output");

    let target = observations::target_whole().await.expect("target");
    let storage = observations::storage(
        observations::precision_real64().await.expect("precision"),
        observations::compression_none().await.expect("compression"),
        observations::retention_canonical()
            .await
            .expect("retention"),
        super::super::study_policies::observation::partial_chunks()
            .await
            .expect("partial access"),
    )
    .await
    .expect("storage");
    let observation = observations::field(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("displacement".into()),
            super::super::study_policies::observation::quantity_displacement()
                .await
                .expect("quantity"),
            target,
            super::super::study_policies::observation::location_node()
                .await
                .expect("source location"),
            super::super::study_policies::observation::location_node()
                .await
                .expect("output location"),
            super::super::study_policies::observation::recovery_native()
                .await
                .expect("recovery"),
            super::super::study_policies::observation::component_all()
                .await
                .expect("component"),
            super::super::constraints::support::frame::coordinate_frame_global_builtin(None)
                .await
                .expect("frame"),
            super::super::study_policies::observation::sign_native()
                .await
                .expect("sign"),
            super::super::study_policies::observation::complex_real()
                .await
                .expect("complex representation"),
            observations::sampling_final().await.expect("sampling"),
            observations::reduction_none().await.expect("reduction"),
            storage,
            super::super::study_policies::observation::purpose_visualization()
                .await
                .expect("purpose"),
            observations::cost(crate::builtins::common::test_support::builtin_arguments(
                vec![0.into(), 0.into(), 0.into(), 0.into(), 0.into()],
            ))
            .await
            .expect("cost"),
        ]),
    )
    .await
    .expect("observation");

    let step = super::super::steps::structural_static_builtin(Value::String("static".into()))
        .await
        .expect("structural step");
    let configured = configure_step(crate::builtins::common::test_support::builtin_arguments(
        vec![
            step,
            domain_static().await.expect("domain"),
            cell(vec![activation]),
            cell(Vec::new()),
            cell(vec![state]),
            cell(vec![observation]),
            super::super::accuracy::baseline_plan("acceptance".into())
                .await
                .expect("accuracy"),
            restart_fresh().await.expect("restart"),
        ],
    ))
    .await
    .expect("configured step");
    let configured_for_conflict = configured.clone();
    let value = sequence(crate::builtins::common::test_support::builtin_arguments(
        vec![
            Value::String("production".into()),
            cell(vec![configured]),
            cell(Vec::new()),
            cell(Vec::new()),
            cell(Vec::new()),
        ],
    ))
    .await
    .expect("sequence");

    let decoded =
        decode_inline_value(&encode_inline_value(&value).expect("encode")).expect("decode");
    let sequence = sequence_from_value("test", &decoded).expect("typed sequence");
    assert_eq!(sequence.sequence_id, "production");
    assert_eq!(sequence.steps[0].activations.len(), 1);
    assert_eq!(sequence.steps[0].state_outputs.len(), 1);
    assert_eq!(sequence.steps[0].observations.len(), 1);
    assert!(sequence.steps[0].observations[0]
        .spec()
        .expect("field observation")
        .reduction
        .is_none());

    let directory = tempfile::tempdir().expect("temporary geometry directory");
    let path = directory.path().join("triangle.stl");
    std::fs::write(
            &path,
            "solid triangle\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 1 0\nendloop\nendfacet\nendsolid triangle\n",
        )
        .expect("write geometry fixture");
    let geometry = crate::builtins::geometry::geometry_load_builtin(
        Value::String(path.to_string_lossy().into_owned().into()),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    )
    .await
    .expect("load geometry fixture");
    let model_value = super::super::modeling::create_model_object_from_args(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("model".into()),
            geometry.clone(),
            Value::String("Sequence".into()),
            value.clone(),
        ]),
    )
    .expect("compose model with explicit sequence");
    let model: AnalysisModel =
        object_payload("test", &model_value, FEA_MODEL_CLASS).expect("decode typed model");
    assert_eq!(model.sequence.sequence_id, "production");

    let conflict = super::super::modeling::create_model_object_from_args(
        crate::builtins::common::test_support::builtin_arguments(vec![
            Value::String("model".into()),
            geometry,
            Value::String("Sequence".into()),
            value,
            Value::String("Steps".into()),
            cell(vec![configured_for_conflict]),
        ]),
    )
    .expect_err("sequence and steps must remain mutually exclusive");
    assert!(conflict.message.contains("mutually exclusive"));
}
