//! One value picked from a solid von Mises field against the recovered stress around it.
use super::*;
use crate::contracts::{FEA_FIELD_STRUCTURAL_NODAL_VON_MISES, FEA_FIELD_STRUCTURAL_VON_MISES};
use crate::results::observation::ObservationEntity;

/// Integration-point stress with uniaxial `sigma_xx` samples and the von Mises field whose
/// values are `peaks`.
fn fields(sigma_xx: &[f64], field_id: &str, peaks: &[f64]) -> Vec<AnalysisField> {
    vec![
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_INTEGRATION_POINT_STRESS,
            AnalysisFieldLayout::symmetric_tensor3(
                ObservationQuantity::Stress,
                FieldLocation::IntegrationPoint,
            ),
            vec![sigma_xx.len(), 6],
            sigma_xx
                .iter()
                .flat_map(|value| [*value, 0.0, 0.0, 0.0, 0.0, 0.0])
                .collect(),
        ),
        AnalysisField::host_f64(
            field_id,
            AnalysisFieldLayout::scalar(
                ObservationQuantity::VonMisesStress,
                if field_id == FEA_FIELD_STRUCTURAL_VON_MISES {
                    FieldLocation::Element
                } else {
                    FieldLocation::Node
                },
            ),
            vec![peaks.len()],
            peaks.to_vec(),
        ),
    ]
}

/// Two tetrahedra, of volume 1/6 and 1/3, with stress 0 and `peak`.
fn jump(artifact: &SolverMeshArtifact, peak: f64) -> Option<f64> {
    let samples = [0.0, 0.0, 0.0, 0.0, peak, peak, peak, peak];
    stress_recovery_difference(
        artifact,
        &fields(&samples, FEA_FIELD_STRUCTURAL_VON_MISES, &[0.0, peak]),
        FEA_FIELD_STRUCTURAL_VON_MISES,
        &ObservationEntity::Element(artifact.topology.volume_elements[1].stable_identity),
        peak,
    )
}

#[test]
fn a_stress_jump_at_the_peak_is_measured_as_a_fraction_of_the_peak() {
    let artifact = two_tetrahedron_artifact();
    // The three shared corners recover 2/3 of the peak and the private corner all of it, so at
    // a point with weight w on the private corner the difference is (1 - w)/3.
    let expected = (QUADRATURE
        .iter()
        .map(|barycentric| ((1.0 - barycentric[3]) / 3.0).powi(2))
        .sum::<f64>()
        / 4.0)
        .sqrt();
    let difference = jump(&artifact, 2.0).unwrap();
    assert!((difference - expected).abs() < 1.0e-12, "{difference}");
    // The ratio does not depend on the size of the peak, so it does not fall when a singular
    // peak rises under refinement.
    assert!((jump(&artifact, 2.0e9).unwrap() - expected).abs() < 1.0e-12);
}

#[test]
fn a_steep_linear_stress_agrees_with_its_recovered_stress() {
    let artifact = artifact(ElementOrder::Tet10);
    // Bending: the stress runs from 0 at one corner to four times the mean at another.
    let samples = QUADRATURE.map(|barycentric| 4.0 * barycentric[0]);
    let mean = samples.iter().sum::<f64>() / 4.0;
    let difference = stress_recovery_difference(
        &artifact,
        &fields(&samples, FEA_FIELD_STRUCTURAL_VON_MISES, &[mean]),
        FEA_FIELD_STRUCTURAL_VON_MISES,
        &ObservationEntity::Element(artifact.topology.volume_elements[0].stable_identity),
        mean,
    )
    .unwrap();
    assert!(difference < 1.0e-12, "{difference}");
}

#[test]
fn a_stress_jump_between_materials_is_no_difference() {
    let mut artifact = two_tetrahedron_artifact();
    let second = PersistentEntityId::new(
        PersistentEntityKind::Region,
        "region_b".to_owned(),
        vec!["root".to_owned()],
    );
    artifact.topology.volume_elements[1].region_id = second;
    assert_eq!(jump(&artifact, 2.0), Some(0.0));
}

#[test]
fn a_nodal_peak_takes_the_largest_difference_among_its_elements() {
    let artifact = two_tetrahedron_artifact();
    let samples = [0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0];
    // Node 2 is shared by both elements and recovers 4/3; element 1 differs by more.
    let peak = 4.0 / 3.0;
    let at_node = |index: usize| {
        stress_recovery_difference(
            &artifact,
            &fields(
                &samples,
                FEA_FIELD_STRUCTURAL_NODAL_VON_MISES,
                &[0.0, peak, peak, peak, 2.0],
            ),
            FEA_FIELD_STRUCTURAL_NODAL_VON_MISES,
            &ObservationEntity::Node(artifact.topology.nodes[index].stable_identity),
            if index == 1 { peak } else { 2.0 },
        )
    };
    let private = jump(&artifact, 2.0).unwrap();
    // Element 1 holds one corner of its own at zero: the difference there is 2 w-weighted 4/3.
    let first = (QUADRATURE
        .iter()
        .map(|barycentric| ((1.0 - barycentric[0]) * peak).powi(2))
        .sum::<f64>()
        / 4.0)
        .sqrt()
        / peak;
    assert!((at_node(1).unwrap() - first).abs() < 1.0e-12);
    assert!((at_node(4).unwrap() - private).abs() < 1.0e-12);
}

#[test]
fn values_the_check_does_not_cover_have_no_difference() {
    let artifact = two_tetrahedron_artifact();
    let samples = [0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0];
    let recorded = fields(&samples, FEA_FIELD_STRUCTURAL_VON_MISES, &[0.0, 2.0]);
    let element = ObservationEntity::Element(artifact.topology.volume_elements[1].stable_identity);
    let read = |fields: &[AnalysisField], source: &str, value: f64| {
        stress_recovery_difference(&artifact, fields, source, &element, value)
    };
    assert!(read(&recorded, FEA_FIELD_STRUCTURAL_VON_MISES, 2.0).is_some());
    // A mean over the region is no element's own value.
    assert_eq!(read(&recorded, FEA_FIELD_STRUCTURAL_VON_MISES, 1.0), None);
    // A shell or beam stress field, and a run that kept no integration-point stress.
    assert_eq!(read(&recorded, "structural.shell.von_mises", 2.0), None);
    assert_eq!(
        read(&recorded[1..], FEA_FIELD_STRUCTURAL_VON_MISES, 2.0),
        None
    );
}
