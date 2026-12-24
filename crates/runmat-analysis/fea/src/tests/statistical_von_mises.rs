//! Von Mises stress of random-response and response-spectrum steps against independent values.
//!
//! The references work from the signed stress tensor of each mode. They evaluate von Mises stress
//! as `sqrt(3/2 dev(s) : dev(s))` and use their own transfer and correlation formulas.
use runmat_analysis_core::{
    CrossPowerSpectralDensity, DirectionalCombination, ModalCombination, ResponseSpectrumId,
};

use super::{
    closely_spaced_modes::{cantilever_basis, constant_spectrum, signed_modal_stress},
    random_response_qualification::{base_channel, constant_random_spectrum},
};
use crate::{
    assembly::AssemblySummary,
    pipeline::modal_basis::ModalBasisArtifact,
    post::StatisticalFieldQuantity,
    solve::dynamics::{
        recover_modal_response_spectrum_fields, solve_modal_random_response,
        solve_modal_response_spectrum_with_operator, RandomResponseIntegrationPolicy,
        StructuralLinearFieldQuantity,
    },
};

const DAMPING_RATIO: f64 = 0.05;

/// `3/2 dev(left) : dev(right)`.
fn deviatoric_product(left: &[f64], right: &[f64]) -> f64 {
    let mean = |stress: &[f64]| (stress[0] + stress[1] + stress[2]) / 3.0;
    let (left_mean, right_mean) = (mean(left), mean(right));
    1.5 * (0..3)
        .map(|axis| (left[axis] - left_mean) * (right[axis] - right_mean))
        .sum::<f64>()
        + 3.0 * (3..6).map(|axis| left[axis] * right[axis]).sum::<f64>()
}

fn von_mises(stress: &[f64]) -> f64 {
    deviatoric_product(stress, stress).sqrt()
}

fn assert_field_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    let scale = expected.iter().copied().fold(0.0_f64, f64::max);
    assert!(scale > 0.0);
    for (element, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance * scale,
            "element {element}: {actual:e} differs from {expected:e}"
        );
    }
}

fn random_policy() -> RandomResponseIntegrationPolicy {
    RandomResponseIntegrationPolicy {
        modal_damping_ratio: DAMPING_RATIO,
        minimum_cumulative_mass_ratio: 0.0,
        relative_variance_tolerance: 1.0e-9,
        maximum_refinement_levels: 24,
    }
}

/// A mass threshold only the complete `basis` reaches, so the selection does not stop early.
fn every_mode_mass_ratio(basis: &ModalBasisArtifact, direction: [f64; 3]) -> f64 {
    let norm = direction
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let unit = direction.map(|value| value / norm);
    let captured = basis
        .modes()
        .iter()
        .map(|mode| {
            let factor = (0..3)
                .map(|axis| unit[axis] * mode.directional()[axis].participation_factor())
                .sum::<f64>();
            factor * factor * mode.modal_mass()
        })
        .sum::<f64>();
    captured / basis.total_free_mass_in_direction(unit) * (1.0 - 1.0e-9)
}

/// Combined von Mises and component stress of one spectrum step.
fn spectrum_fields(
    summary: &AssemblySummary,
    basis: &ModalBasisArtifact,
    directions: &[[f64; 3]],
    modal: ModalCombination,
    directional: DirectionalCombination,
    adjust: impl Fn(&mut runmat_analysis_core::ResponseSpectrum),
) -> (Vec<f64>, Vec<f64>) {
    let spectra = directions
        .iter()
        .enumerate()
        .map(|(index, direction)| {
            let mut spectrum = constant_spectrum(*direction, modal);
            spectrum.spectrum_id = ResponseSpectrumId(format!("base-{index}"));
            spectrum.directional_combination = directional;
            spectrum.truncation.minimum_cumulative_mass_ratio =
                every_mode_mass_ratio(basis, *direction);
            adjust(&mut spectrum);
            spectrum
        })
        .collect::<Vec<_>>();
    let result = solve_modal_response_spectrum_with_operator(summary, basis, &spectra).unwrap();
    for contribution in result.contributions() {
        assert_eq!(contribution.modes.len(), basis.modes().len());
    }
    let fields = recover_modal_response_spectrum_fields(summary, basis, &result).unwrap();
    let field = |quantity: StatisticalFieldQuantity| fields.field(quantity).unwrap();
    let equivalent = field(StatisticalFieldQuantity::VonMisesStress);
    let stress = field(StatisticalFieldQuantity::Stress);
    assert_eq!(equivalent.shape(), [stress.shape()[0]]);
    (equivalent.values().to_vec(), stress.values().to_vec())
}

/// One mode under white noise: `E[q²] = G Γ² / (8 ζ ω³)` for a one-sided density `G` per hertz
/// (Crandall & Mark, *Random Vibration in Mechanical Systems*, 1963), which is Miles' equation
/// `ω² sqrt(E[q²]) = Γ sqrt(π/2 f Q G)`.
#[test]
fn one_mode_random_von_mises_matches_miles_equation() {
    let (summary, basis) = cantilever_basis(0.06, 1);
    let mode = &basis.modes()[0];
    let direction = [0.0, 1.0, 0.0];
    let density = 2.5e-3;
    let excitation = constant_random_spectrum(
        [mode.frequency_hz() * 1.0e-3, mode.frequency_hz() * 400.0],
        vec![base_channel("y", direction)],
        CrossPowerSpectralDensity::diagonal(&runmat_types::physical::Quantity::new([density])),
    );
    let result =
        solve_modal_random_response(&summary, &basis, &excitation, random_policy()).unwrap();
    let field = result
        .field(StatisticalFieldQuantity::VonMisesStress)
        .unwrap();
    // The signed modal stress is the static response to one peak pseudo-acceleration.
    let omega = std::f64::consts::TAU * mode.frequency_hz();
    let quality = 1.0 / (2.0 * DAMPING_RATIO);
    let miles =
        (std::f64::consts::FRAC_PI_2 * mode.frequency_hz() * quality * density).sqrt() / 98.0665;
    assert!(
        (miles * 98.0665 / (omega * omega)
            - (density / (8.0 * DAMPING_RATIO * omega.powi(3))).sqrt())
        .abs()
            <= 1.0e-12 * miles * 98.0665 / (omega * omega)
    );
    let expected = signed_modal_stress(&summary, &basis, direction)[0]
        .iter()
        .map(|stress| miles * von_mises(stress))
        .collect::<Vec<_>>();
    // The finite band leaves out less than 1e-3 of the white-noise response.
    assert_field_close(field.rms(), &expected, 1.0e-3);
    for (rms, mean_square) in field.rms().iter().zip(field.variance()) {
        assert!((rms * rms - mean_square).abs() <= 1.0e-14 * mean_square.abs());
    }
}

/// The random history is written out as a sum of sine waves with random phases, and the von
/// Mises stress of the instantaneous tensor is squared and averaged over time. Every wave is a
/// harmonic of the line spacing and one full period is sampled above twice the highest harmonic,
/// so the products of different waves average to zero exactly.
#[test]
fn random_von_mises_matches_the_mean_square_of_a_time_history() {
    let (summary, basis) = cantilever_basis(0.053, 2);
    let direction = [0.73, -0.41, 0.29];
    let density = 2.5e-4;
    let highest_harmonic = 5_000_usize;
    let spacing = basis.modes().last().unwrap().frequency_hz() * 2.0 / highest_harmonic as f64;
    let lowest_harmonic = (basis.modes()[0].frequency_hz() * 0.3 / spacing) as usize;
    let excitation = constant_random_spectrum(
        [
            (lowest_harmonic as f64 - 0.5) * spacing,
            (highest_harmonic as f64 + 0.5) * spacing,
        ],
        vec![base_channel("oblique", direction)],
        CrossPowerSpectralDensity::diagonal(&runmat_types::physical::Quantity::new([density])),
    );
    let policy = RandomResponseIntegrationPolicy {
        minimum_cumulative_mass_ratio: every_mode_mass_ratio(&basis, direction),
        ..random_policy()
    };
    let result = solve_modal_random_response(&summary, &basis, &excitation, policy).unwrap();
    // The history below sums every mode, so the solver must select every mode too.
    assert_eq!(result.selected_mode_count(), basis.modes().len());
    let field = result
        .field(StatisticalFieldQuantity::VonMisesStress)
        .unwrap();
    // Check the element where von Mises of the component RMS values is furthest from the result.
    let of_components = result
        .field(StatisticalFieldQuantity::Stress)
        .unwrap()
        .rms()
        .chunks_exact(6)
        .map(von_mises)
        .collect::<Vec<_>>();
    let deviation = |element: usize| (of_components[element] / field.rms()[element] - 1.0).abs();
    let element = (0..of_components.len())
        .max_by(|left, right| deviation(*left).total_cmp(&deviation(*right)))
        .unwrap();
    assert!(deviation(element) > 0.01, "{:e}", deviation(element));

    // Stress of each mode for a unit modal coordinate times its participation factor.
    let modal = signed_modal_stress(&summary, &basis, direction)
        .into_iter()
        .zip(basis.modes())
        .map(|(stress, mode)| {
            let omega = std::f64::consts::TAU * mode.frequency_hz();
            stress[element].map(|value| value * omega * omega / 98.0665)
        })
        .collect::<Vec<_>>();
    let amplitude = (2.0 * density * spacing).sqrt();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let lines = (lowest_harmonic..=highest_harmonic)
        .map(|harmonic| {
            // SplitMix64 phases.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut bits = state;
            bits = (bits ^ (bits >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            bits = (bits ^ (bits >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            let phase =
                std::f64::consts::TAU * ((bits ^ (bits >> 31)) >> 11) as f64 / (1_u64 << 53) as f64;
            let omega = std::f64::consts::TAU * harmonic as f64 * spacing;
            // Stress amplitude and lag of this sine wave, by superposition of the modes.
            let (mut cosine, mut sine) = ([0.0; 6], [0.0; 6]);
            for (stress, mode) in modal.iter().zip(basis.modes()) {
                let natural = std::f64::consts::TAU * mode.frequency_hz();
                let stiffness = natural * natural - omega * omega;
                let damping = 2.0 * DAMPING_RATIO * natural * omega;
                let magnitude = stiffness * stiffness + damping * damping;
                for component in 0..6 {
                    cosine[component] -= amplitude * stress[component] * stiffness / magnitude;
                    sine[component] -= amplitude * stress[component] * damping / magnitude;
                }
            }
            (omega, phase, cosine, sine)
        })
        .collect::<Vec<_>>();
    let instant_count = 2 * highest_harmonic + 1;
    let (mut mean_square, mut beyond_three_rms) = (0.0, 0_usize);
    let rms = field.rms()[element];
    for instant in 0..instant_count {
        let time = instant as f64 / instant_count as f64 / spacing;
        let mut stress = [0.0; 6];
        for (omega, phase, cosine, sine) in &lines {
            let (sin, cos) = (omega * time + phase).sin_cos();
            for component in 0..6 {
                stress[component] += cosine[component] * cos + sine[component] * sin;
            }
        }
        let value = von_mises(&stress);
        mean_square += value * value / instant_count as f64;
        beyond_three_rms += usize::from(value > 3.0 * rms);
    }
    let relative = mean_square.sqrt() / rms - 1.0;
    println!(
        "time history RMS {:.6e}, solver RMS {rms:.6e}, difference {relative:.3e}, share above 3 RMS {:.4e}",
        mean_square.sqrt(),
        beyond_three_rms as f64 / instant_count as f64
    );
    assert!(relative.abs() <= 1.0e-4);
}

/// A single mode peaks as one signed stress state, so its von Mises stress is that of the state.
/// Values formed from the combined component magnitudes differ, because the signs are lost.
#[test]
fn one_mode_spectrum_von_mises_is_that_of_the_signed_mode() {
    let (summary, basis) = cantilever_basis(0.06, 1);
    let direction = [0.0, 1.0, 0.0];
    let expected = signed_modal_stress(&summary, &basis, direction)[0]
        .iter()
        .map(|stress| von_mises(stress))
        .collect::<Vec<_>>();
    for policy in [
        ModalCombination::Srss,
        ModalCombination::TenPercent,
        ModalCombination::CompleteQuadraticCombination,
        ModalCombination::AbsoluteSum,
    ] {
        let (actual, components) = spectrum_fields(
            &summary,
            &basis,
            &[direction],
            policy,
            DirectionalCombination::Srss,
            |_| {},
        );
        assert_field_close(&actual, &expected, 1.0e-10);
        let largest_difference = components
            .chunks_exact(6)
            .zip(&actual)
            .map(|(magnitudes, actual)| (von_mises(magnitudes) - actual).abs() / actual)
            .fold(0.0_f64, f64::max);
        assert!(largest_difference > 0.01, "{largest_difference:e}");
    }
}

#[test]
fn close_mode_pair_von_mises_follows_each_modal_rule() {
    let (summary, basis) = cantilever_basis(0.053, 2);
    let direction = [0.0, 1.0, 1.0];
    let modal = signed_modal_stress(&summary, &basis, direction);
    let ratio = basis.modes()[1].frequency_hz() / basis.modes()[0].frequency_hz();
    assert!(ratio > 1.02 && ratio < 1.1);
    let zeta_squared = DAMPING_RATIO * DAMPING_RATIO;
    let correlation = 8.0 * zeta_squared * (1.0 + ratio) * ratio.powf(1.5)
        / ((1.0 - ratio * ratio).powi(2) + 4.0 * zeta_squared * ratio * (1.0 + ratio).powi(2));
    assert!(correlation > 0.2 && correlation < 0.95, "{correlation}");
    let mut opposed = 0;
    let mut expected = [const { Vec::new() }; 3];
    for (first, second) in modal[0].iter().zip(&modal[1]) {
        let squares = deviatoric_product(first, first) + deviatoric_product(second, second);
        let cross = deviatoric_product(first, second);
        opposed += usize::from(cross < 0.0);
        expected[0].push((squares + 2.0 * correlation * cross).sqrt());
        expected[1].push((squares + 2.0 * cross.abs()).sqrt());
        expected[2].push(von_mises(first) + von_mises(second));
    }
    assert!(opposed > 0, "some elements must see opposed modal stress");
    for (policy, expected) in [
        ModalCombination::CompleteQuadraticCombination,
        ModalCombination::TenPercent,
        ModalCombination::AbsoluteSum,
    ]
    .into_iter()
    .zip(&expected)
    {
        let (actual, _) = spectrum_fields(
            &summary,
            &basis,
            &[direction],
            policy,
            DirectionalCombination::Srss,
            |_| {},
        );
        assert_field_close(&actual, expected, 1.0e-10);
    }
}

#[test]
fn directions_and_rigid_response_join_von_mises_by_the_study_rules() {
    let (summary, basis) = cantilever_basis(0.053, 2);
    let directions = [[0.0, 1.0, 0.3], [0.0, -0.4, 1.0]];
    let fields = |directions: &[[f64; 3]], directional, rigid| {
        spectrum_fields(
            &summary,
            &basis,
            directions,
            ModalCombination::CompleteQuadraticCombination,
            directional,
            |spectrum| spectrum.rigid_response = rigid,
        )
        .0
    };
    let disabled = runmat_analysis_core::RigidResponsePolicy::Disabled;
    let [first, second] =
        directions.map(|direction| fields(&[direction], DirectionalCombination::Srss, disabled));
    let joined = |rule: &dyn Fn(f64, f64) -> f64| {
        first
            .iter()
            .zip(&second)
            .map(|(first, second)| rule(*first, *second))
            .collect::<Vec<_>>()
    };
    for (rule, expected) in [
        (DirectionalCombination::Srss, joined(&f64::hypot)),
        (
            DirectionalCombination::AbsoluteSum,
            joined(&|first, second| first + second),
        ),
        (
            DirectionalCombination::PercentageRule {
                primary: 1.0,
                secondary: 0.4,
            },
            joined(&|first, second| (first + 0.4 * second).max(0.4 * first + second)),
        ),
    ] {
        assert_field_close(&fields(&directions, rule, disabled), &expected, 1.0e-10);
    }

    // Gupta's coefficient is ln(f / f1) / ln(f2 / f1) between the two key frequencies.
    let frequencies = [0, 1].map(|mode| basis.modes()[mode].frequency_hz());
    let key = [frequencies[0] * 0.5, frequencies[0] * 2.0];
    let rigid = frequencies.map(|frequency| (frequency / key[0]).ln() / (key[1] / key[0]).ln());
    let ratio = frequencies[1] / frequencies[0];
    let zeta_squared = DAMPING_RATIO * DAMPING_RATIO;
    let correlation = 8.0 * zeta_squared * (1.0 + ratio) * ratio.powf(1.5)
        / ((1.0 - ratio * ratio).powi(2) + 4.0 * zeta_squared * ratio * (1.0 + ratio).powi(2));
    let modal = signed_modal_stress(&summary, &basis, directions[0]);
    let expected = modal[0]
        .iter()
        .zip(&modal[1])
        .map(|(first, second)| {
            let in_phase =
                std::array::from_fn::<_, 6, _>(|c| rigid[0] * first[c] + rigid[1] * second[c]);
            let periodic = rigid.map(|coefficient| 1.0 - coefficient * coefficient);
            (periodic[0] * deviatoric_product(first, first)
                + periodic[1] * deviatoric_product(second, second)
                + 2.0
                    * correlation
                    * (periodic[0] * periodic[1]).sqrt()
                    * deviatoric_product(first, second)
                + deviatoric_product(&in_phase, &in_phase))
            .sqrt()
        })
        .collect::<Vec<_>>();
    let gupta = runmat_analysis_core::RigidResponsePolicy::Gupta {
        periodic_frequency_hz: key[0],
        rigid_frequency_hz: key[1],
    };
    assert_field_close(
        &fields(&directions[..1], DirectionalCombination::Srss, gupta),
        &expected,
        1.0e-10,
    );
}

#[test]
fn linear_quantities_convert_to_statistical_quantities_of_the_same_name() {
    for quantity in StructuralLinearFieldQuantity::ALL {
        let statistical = StatisticalFieldQuantity::from(quantity);
        assert_eq!(statistical.modal_source(), quantity);
        assert_eq!(
            serde_json::to_value(statistical).unwrap(),
            serde_json::to_value(quantity).unwrap()
        );
    }
}
