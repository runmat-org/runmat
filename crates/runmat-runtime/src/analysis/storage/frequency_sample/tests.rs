use super::*;

use crate::analysis::storage::{
    AnalysisArtifactStore, FilesystemAnalysisArtifactStore, InMemoryAnalysisArtifactStore,
};

#[test]
fn rehashed_native_fields_cannot_substitute_original_accepted_values() {
    use runmat_analysis_core::{
        AnalysisField, FieldLocation, ObservationQuantity, ObservationValueShape,
    };
    use runmat_analysis_fea::results::field::{
        RecoveredField, RecoveredFieldDefinition, RecoveredFieldEntityDomain,
        RecoveredFieldNumericRepresentation, RecoveredFieldSample,
    };
    for (quantity, location, domain, value_shape, shape, accepted) in [
        (
            ObservationQuantity::AcousticPressure,
            FieldLocation::Node,
            RecoveredFieldEntityDomain::Nodes,
            ObservationValueShape::Scalar,
            vec![2, 2],
            vec![1.0, -2.0, 3.0, -4.0],
        ),
        (
            ObservationQuantity::AcousticParticleVelocity,
            FieldLocation::Element,
            RecoveredFieldEntityDomain::VolumeElements,
            ObservationValueShape::Vector3,
            vec![1, 3, 2],
            vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
        ),
    ] {
        let definition = RecoveredFieldDefinition::new(
            "native",
            quantity,
            location,
            domain,
            value_shape,
            RecoveredFieldNumericRepresentation::ComplexInterleaved,
        )
        .unwrap();
        let sample = RecoveredFieldSample::FrequencyHertz(2.0);
        let original = RecoveredField::new(
            definition.clone(),
            sample,
            AnalysisField::host_f64(
                "native",
                definition.layout(),
                shape.clone(),
                accepted.clone(),
            ),
        )
        .unwrap();
        assert!(native_values_match(
            original.storage(),
            accepted.iter().copied()
        ));
        for index in 0..accepted.len() {
            let mut altered = accepted.clone();
            altered[index] += 0.25;
            // Rebuild a valid content identity, preserving all semantic field metadata.
            let tampered = RecoveredField::new(
                definition.clone(),
                sample,
                AnalysisField::host_f64("native", definition.layout(), shape.clone(), altered),
            )
            .unwrap();
            tampered.validate().unwrap();
            assert_ne!(tampered.identity(), original.identity());
            assert!(!native_values_match(
                tampered.storage(),
                accepted.iter().copied()
            ));
        }
        let mut reordered = accepted.clone();
        reordered.swap(0, 1);
        assert!(!native_values_match(
            &AnalysisField::host_f64(
                "native",
                original.storage().layout.clone(),
                shape.clone(),
                reordered
            ),
            accepted.iter().copied()
        ));
        assert!(!native_values_match(
            original.storage(),
            accepted.iter().copied().take(1)
        ));
        assert!(!native_values_match(
            original.storage(),
            accepted.iter().copied().chain([0.0])
        ));
    }
}

#[test]
fn native_value_comparison_preserves_signed_zero_bits() {
    let field = runmat_analysis_core::AnalysisField::host_f64(
        "native",
        runmat_analysis_core::AnalysisFieldLayout::scalar(
            runmat_analysis_core::ObservationQuantity::Residual,
            runmat_analysis_core::FieldLocation::Global,
        ),
        vec![1],
        vec![0.0],
    );
    assert!(native_values_match(&field, [0.0].into_iter()));
    assert!(!native_values_match(&field, [-0.0].into_iter()));
}

#[test]
fn acoustic_schema_is_dispatched_strictly_without_structural_reinterpretation() {
    let bytes = serde_json::to_vec(&serde_json::json!({
        "schema_version": ACOUSTIC_FREQUENCY_ARTIFACT_SCHEMA_VERSION
    }))
    .unwrap();
    let error = match super::super::decode_persisted_artifact(&bytes, "frequency-run") {
        Ok(_) => panic!("incomplete acoustic artifact was accepted"),
        Err(error) => error,
    };
    assert!(
        error.contains("failed to parse acoustic frequency artifact"),
        "{error}"
    );
    let unknown = serde_json::to_vec(&serde_json::json!({
        "schema_version": "analysis_acoustic_frequency_artifact/retired"
    }))
    .unwrap();
    assert!(
        matches!(super::super::decode_persisted_artifact(&unknown, "frequency-run"),
            Err(error) if error.contains("saved in a format that this version doesn't know"))
    );
}

#[test]
fn acoustic_lookup_rejects_invalid_keys_before_backend_access() {
    let memory = InMemoryAnalysisArtifactStore::new();
    let filesystem = FilesystemAnalysisArtifactStore::new(std::path::PathBuf::from(
        "unused-acoustic-key-test-store",
    ));
    for key in ["", "../escape", "parent/child", "."] {
        assert!(memory.load_acoustic_frequency(key).is_err(), "{key}");
        assert!(filesystem.load_acoustic_frequency(key).is_err(), "{key}");
    }
    assert!(memory
        .load_acoustic_frequency("absent-frequency-run")
        .unwrap()
        .is_none());
}
