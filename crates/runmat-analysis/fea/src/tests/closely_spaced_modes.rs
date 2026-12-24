//! Closely spaced modes of a nearly square steel cantilever under a response spectrum.
//!
//! Reference: U.S. NRC Regulatory Guide 1.92, Revision 1 (February 1976), regulatory position
//! 1.2.2, Eq. 5 to 7. The two first bending modes lie within ten percent of each other, so each
//! response component combines as `sqrt(R1² + R2² + 2 |R1 R2|) = |R1| + |R2|`. Shaken along the
//! diagonal of the section, the modes stress half of the section with opposite signs.
use runmat_analysis_core::{
    CoordinateFrame, DirectionalCombination, IndependentDomain, ModalCombination, ProcedureStep,
    ResponseSpectrum, ResponseSpectrumId, SpectrumAbscissa, SpectrumConstruction, SpectrumDamping,
    SpectrumDirection, SpectrumEnvelope, SpectrumEvidence, SpectrumExtrapolation,
    SpectrumInterpolation, SpectrumResponse,
};
use runmat_meshing_core::fixtures::{elevate_planar_tet4_fixture, layered_box_mesh};

use super::column_buckling::loaded_column_model;
use crate::{
    assembly::{assemble_structural_system, AssemblySummary, StructuralFormulationRequirement},
    contracts::{ComputeBackend, ModalSolveOptions},
    excitation::RealizedExcitations,
    pipeline::{
        modal::run_modal_with_options,
        modal_basis::ModalBasisArtifact,
        modal_governance::{ModalConvergencePolicy, ModalTruncationPolicy},
    },
    solve::dynamics::{
        recover_modal_response_spectrum_fields, solve_modal_response_spectrum_with_operator,
        StructuralLinearFieldQuantity,
    },
};

const DAMPING_RATIO: f64 = 0.05;
const PSEUDO_ACCELERATION: f64 = 98.0665;

/// First `modes` modes of a 0.5 m steel cantilever with a `0.05 m x depth` section.
pub(super) fn cantilever_basis(depth: f64, modes: usize) -> (AssemblySummary, ModalBasisArtifact) {
    let mesh = elevate_planar_tet4_fixture(layered_box_mesh(
        [8, 2, 2],
        [0.5, 0.05, depth],
        &[(1.0, "column")],
    ));
    let mut model = loaded_column_model(&mesh, &[]);
    let mut step = ProcedureStep::structural_modal("modes");
    step.independent_domain = IndependentDomain::Eigenvalue {
        requested_count: modes,
    };
    model.sequence.steps = vec![step];
    let modal = run_modal_with_options(
        &model,
        ComputeBackend::Cpu,
        ModalSolveOptions {
            truncation: ModalTruncationPolicy::requested(modes),
            convergence: ModalConvergencePolicy::exploratory(),
            residual_vector_directions: Vec::new(),
            solver_mesh: Some(mesh.clone()),
        },
    )
    .unwrap();
    let summary = assemble_structural_system(
        &model,
        &RealizedExcitations::default(),
        Some(mesh),
        StructuralFormulationRequirement::PhysicalDiscretization,
    )
    .unwrap();
    modal.basis.validate_for(&summary).unwrap();
    assert_eq!(modal.basis.modes().len(), modes);
    (summary, modal.basis)
}

/// A constant pseudo-acceleration spectrum over all frequencies of the cantilever.
pub(super) fn constant_spectrum(
    direction: [f64; 3],
    modal_combination: ModalCombination,
) -> ResponseSpectrum {
    ResponseSpectrum {
        spectrum_id: ResponseSpectrumId("base".into()),
        abscissa: SpectrumAbscissa::FrequencyHertz(runmat_types::physical::Quantity::<
            runmat_types::physical::kind::Frequency,
            _,
        >::new(vec![1.0, 1.0e6])),
        ordinates: runmat_analysis_core::NumericalDataSource::authored(
            vec![PSEUDO_ACCELERATION; 2],
            "sha256:constant-pseudo-acceleration",
        ),
        damping: SpectrumDamping::Ratio(DAMPING_RATIO),
        response: SpectrumResponse::PseudoAcceleration,
        envelope: SpectrumEnvelope::Maximax,
        interpolation: SpectrumInterpolation::LinearFrequency,
        extrapolation: SpectrumExtrapolation::Reject,
        direction: SpectrumDirection {
            frame: CoordinateFrame::Global,
            vector: direction,
        },
        modal_combination,
        directional_combination: DirectionalCombination::Srss,
        truncation: runmat_analysis_core::ModalTruncationPolicy {
            minimum_cumulative_mass_ratio: 0.0,
            correction: runmat_analysis_core::ModalTruncationCorrection::None,
        },
        rigid_response: runmat_analysis_core::RigidResponsePolicy::Disabled,
        construction: SpectrumConstruction::AuthoredDesign,
        evidence: SpectrumEvidence {
            sampling_adequacy_ratio: 1.0,
            max_interpolation_error: None,
        },
    }
}

/// Signed peak stress of every element in each mode, `[element][xx, yy, zz, xy, yz, xz]`:
/// the mode shape scaled by `Γ Sa / ω²`, recovered as an ordinary static displacement.
pub(super) fn signed_modal_stress(
    summary: &AssemblySummary,
    basis: &ModalBasisArtifact,
    direction: [f64; 3],
) -> Vec<Vec<[f64; 6]>> {
    let norm = direction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    basis
        .modes()
        .iter()
        .map(|mode| {
            let participation = (0..3)
                .map(|axis| {
                    direction[axis] / norm * mode.directional()[axis].participation_factor()
                })
                .sum::<f64>();
            let omega = std::f64::consts::TAU * mode.frequency_hz();
            let scale = participation * PSEUDO_ACCELERATION / (omega * omega);
            let displacement = mode
                .dof_shape()
                .iter()
                .map(|value| value * scale)
                .collect::<Vec<_>>();
            crate::post::fields::recover_deformation_result_fields(summary, &displacement)
                .unwrap()
                .iter()
                .find(|field| field.field_id == crate::FEA_FIELD_STRUCTURAL_STRESS)
                .unwrap()
                .as_host_f64()
                .unwrap()
                .chunks_exact(6)
                .map(|tensor| tensor.try_into().unwrap())
                .collect()
        })
        .collect()
}

#[test]
fn ten_percent_method_adds_opposed_responses_of_a_close_mode_pair() {
    let (summary, basis) = cantilever_basis(0.053, 2);
    let [first, second] = [0, 1].map(|mode| basis.modes()[mode].frequency_hz());
    assert!(
        second > 1.02 * first && second < 1.1 * first,
        "{first} Hz and {second} Hz must form a distinct close pair"
    );
    let direction = [0.0, 1.0, 1.0];
    let combined = |policy| {
        // Requiring the mass of both modes keeps the selection from stopping after the first.
        let mut spectrum = constant_spectrum(direction, policy);
        let captured = basis
            .modes()
            .iter()
            .map(|mode| {
                let factor = (mode.directional()[1].participation_factor()
                    + mode.directional()[2].participation_factor())
                    / 2.0_f64.sqrt();
                factor * factor * mode.modal_mass()
            })
            .sum::<f64>();
        let half = 0.5_f64.sqrt();
        spectrum.truncation.minimum_cumulative_mass_ratio =
            captured / basis.total_free_mass_in_direction([0.0, half, half]) * (1.0 - 1.0e-9);
        let result =
            solve_modal_response_spectrum_with_operator(&summary, &basis, &[spectrum]).unwrap();
        assert_eq!(result.contributions()[0].modes.len(), 2);
        recover_modal_response_spectrum_fields(&summary, &basis, &result)
            .unwrap()
            .field(StructuralLinearFieldQuantity::Stress)
            .unwrap()
            .values()
            .to_vec()
    };
    let ten_percent = combined(ModalCombination::TenPercent);
    let cqc = combined(ModalCombination::CompleteQuadraticCombination);
    let absolute = combined(ModalCombination::AbsoluteSum);

    let modal = signed_modal_stress(&summary, &basis, direction);
    let element = (0..modal[0].len())
        .filter(|element| modal[0][*element][0] * modal[1][*element][0] < 0.0)
        .max_by(|left, right| {
            let opposed =
                |element: &usize| modal[0][*element][0].abs().min(modal[1][*element][0].abs());
            opposed(left).total_cmp(&opposed(right))
        })
        .expect("the diagonal shake must stress part of the section with opposite signs");
    let [left, right] = [modal[0][element][0], modal[1][element][0]];
    println!("modes at {first:.3} Hz and {second:.3} Hz, element {element}, axial stress in Pa");
    println!("mode 1 {left:.6e}, mode 2 {right:.6e}");
    println!("signed cross product      {:.6e}", (left + right).abs());
    println!("ten percent, this solver  {:.6e}", ten_percent[element * 6]);
    println!("ten percent, Eq. 5        {:.6e}", left.abs() + right.abs());
    println!("CQC, this solver          {:.6e}", cqc[element * 6]);
    println!("absolute sum, this solver {:.6e}", absolute[element * 6]);

    let scale = ten_percent.iter().copied().fold(0.0_f64, f64::max);
    for (index, value) in ten_percent.iter().enumerate() {
        let expected = modal[0][index / 6][index % 6].abs() + modal[1][index / 6][index % 6].abs();
        assert!(
            (value - expected).abs() <= 1.0e-9 * scale,
            "component {index}: {value:e} differs from {expected:e}"
        );
    }
}
