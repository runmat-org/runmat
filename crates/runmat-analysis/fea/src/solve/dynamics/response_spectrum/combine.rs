use runmat_analysis_core::{DirectionalCombination, ModalCombination};

use crate::{
    contracts::FeaRunError,
    post::fields::{von_mises_product, TENSOR_COMPONENT_COUNT},
};

pub(super) fn combine_modal_responses(
    modal_vectors: &[Vec<f64>],
    frequencies_hz: &[f64],
    damping_ratio: f64,
    policy: ModalCombination,
) -> Result<Vec<f64>, FeaRunError> {
    let width = validate_vectors(modal_vectors)?;
    if modal_vectors.len() != frequencies_hz.len()
        || frequencies_hz
            .iter()
            .any(|frequency| !frequency.is_finite() || *frequency <= 0.0)
    {
        return Err(FeaRunError::Solve(
            "modal response inventory is incomplete or invalid".into(),
        ));
    }
    let mut combined = vec![0.0; width];
    match policy {
        ModalCombination::AbsoluteSum => {
            for vector in modal_vectors {
                for (combined, response) in combined.iter_mut().zip(vector) {
                    *combined += response.abs();
                }
            }
        }
        ModalCombination::Srss => {
            for vector in modal_vectors {
                for (combined, response) in combined.iter_mut().zip(vector) {
                    *combined += response * response;
                }
            }
            combined.iter_mut().for_each(|value| *value = value.sqrt());
        }
        ModalCombination::TenPercent | ModalCombination::CompleteQuadraticCombination => {
            for (left_index, left) in modal_vectors.iter().enumerate() {
                for (right_index, right) in modal_vectors.iter().enumerate() {
                    let coefficient = pair_correlation(
                        policy,
                        frequencies_hz[left_index],
                        frequencies_hz[right_index],
                        damping_ratio,
                        left_index == right_index,
                    );
                    let absolute = policy == ModalCombination::TenPercent;
                    for ((combined, left), right) in combined.iter_mut().zip(left).zip(right) {
                        let term = coefficient * left * right;
                        // The ten percent method adds the magnitude of every closely spaced
                        // cross product (U.S. NRC Regulatory Guide 1.92, Revision 1, Eq. 5), so
                        // modal responses of opposite sign do not cancel.
                        *combined += if absolute { term.abs() } else { term };
                    }
                }
            }
            for value in &mut combined {
                let tolerance = 256.0 * f64::EPSILON * value.abs().max(1.0);
                if *value < -tolerance {
                    return Err(FeaRunError::Solve(
                        "modal correlation produced a negative response variance".into(),
                    ));
                }
                *value = value.max(0.0).sqrt();
            }
        }
    }
    Ok(combined)
}

pub(super) fn combine_periodic_and_rigid_responses(
    modal_vectors: &[Vec<f64>],
    frequencies_hz: &[f64],
    rigid_coefficients: &[f64],
    damping_ratio: f64,
    policy: ModalCombination,
) -> Result<(Vec<f64>, Vec<f64>), FeaRunError> {
    if modal_vectors.len() != rigid_coefficients.len()
        || rigid_coefficients
            .iter()
            .any(|coefficient| !coefficient.is_finite() || !(0.0..=1.0).contains(coefficient))
    {
        return Err(FeaRunError::Solve(
            "rigid-response coefficients do not match the modal inventory".into(),
        ));
    }
    let periodic_vectors = periodic_parts(modal_vectors, rigid_coefficients);
    let periodic =
        combine_modal_responses(&periodic_vectors, frequencies_hz, damping_ratio, policy)?;
    let width = validate_vectors(modal_vectors)?;
    let mut rigid = vec![0.0; width];
    for (vector, coefficient) in modal_vectors.iter().zip(rigid_coefficients) {
        for (rigid, value) in rigid.iter_mut().zip(vector) {
            *rigid += coefficient * value;
        }
    }
    Ok((periodic, rigid))
}

/// The part of each modal response that a rigid-response policy leaves to modal combination.
pub(super) fn periodic_parts(
    modal_vectors: &[Vec<f64>],
    rigid_coefficients: &[f64],
) -> Vec<Vec<f64>> {
    modal_vectors
        .iter()
        .zip(rigid_coefficients)
        .map(|(vector, coefficient)| {
            let scale = (1.0 - coefficient * coefficient).max(0.0).sqrt();
            vector.iter().map(|value| scale * value).collect()
        })
        .collect()
}

pub(super) fn combine_directional_responses(
    responses: &[&[f64]],
    policy: DirectionalCombination,
) -> Result<Vec<f64>, FeaRunError> {
    let width = validate_slices(responses)?;
    let mut combined = vec![0.0; width];
    match policy {
        DirectionalCombination::Srss => {
            for response in responses {
                for (combined, response) in combined.iter_mut().zip(*response) {
                    *combined += response * response;
                }
            }
            combined.iter_mut().for_each(|value| *value = value.sqrt());
        }
        DirectionalCombination::AbsoluteSum => {
            for response in responses {
                for (combined, response) in combined.iter_mut().zip(*response) {
                    *combined += response.abs();
                }
            }
        }
        DirectionalCombination::PercentageRule { primary, secondary } => {
            for component in 0..width {
                combined[component] = responses
                    .iter()
                    .enumerate()
                    .map(|(primary_index, _)| {
                        responses
                            .iter()
                            .enumerate()
                            .map(|(index, response)| {
                                (if index == primary_index {
                                    primary
                                } else {
                                    secondary
                                }) * response[component].abs()
                            })
                            .sum::<f64>()
                    })
                    .fold(0.0_f64, f64::max);
            }
        }
    }
    Ok(combined)
}

/// Combines the von Mises stress of signed modal stress tensors.
///
/// The study's modal rule is applied to the quadratic form of von Mises stress, so the result is
/// `sqrt(sum_ij rho_ij B(s_i, s_j))` with the correlations `rho_ij` of the rule and the signed
/// modal tensors `s_i`. The ten percent rule adds the magnitude of each close pair, and the
/// absolute sum adds the von Mises stress of the modes. Like the combined components, the value
/// is an estimate of the peak by that rule. Only the absolute sum bounds the peak of the modes.
pub(super) fn combine_modal_von_mises(
    modal_stress: &[Vec<f64>],
    frequencies_hz: &[f64],
    damping_ratio: f64,
    policy: ModalCombination,
) -> Result<Vec<f64>, FeaRunError> {
    let width = validate_vectors(modal_stress)?;
    if width % TENSOR_COMPONENT_COUNT != 0 || modal_stress.len() != frequencies_hz.len() {
        return Err(FeaRunError::Solve(
            "modal stress is not one symmetric tensor per element and mode".into(),
        ));
    }
    let mode_count = modal_stress.len();
    let mut correlated_pairs = Vec::with_capacity(mode_count * mode_count);
    for left in 0..mode_count {
        for right in 0..mode_count {
            let correlation = pair_correlation(
                policy,
                frequencies_hz[left],
                frequencies_hz[right],
                damping_ratio,
                left == right,
            );
            if correlation != 0.0 {
                correlated_pairs.push((left, right, correlation));
            }
        }
    }
    (0..width / TENSOR_COMPONENT_COUNT)
        .map(|element| {
            let stress = |mode: usize| {
                &modal_stress[mode][element * TENSOR_COMPONENT_COUNT..][..TENSOR_COMPONENT_COUNT]
            };
            if policy == ModalCombination::AbsoluteSum {
                return Ok((0..mode_count)
                    .map(|mode| von_mises_product(stress(mode), stress(mode)).sqrt())
                    .sum());
            }
            let mut value = 0.0;
            let mut scale = 0.0;
            for &(left, right, correlation) in &correlated_pairs {
                let term = correlation * von_mises_product(stress(left), stress(right));
                value += if policy == ModalCombination::TenPercent {
                    term.abs()
                } else {
                    term
                };
                scale += term.abs();
            }
            if value < -256.0 * f64::EPSILON * scale {
                return Err(FeaRunError::Solve(
                    "modal correlation produced a negative squared von Mises stress".into(),
                ));
            }
            Ok(value.max(0.0).sqrt())
        })
        .collect()
}

/// Correlation of two modal peaks under a rule that combines pairs of modes.
fn pair_correlation(
    policy: ModalCombination,
    left_hz: f64,
    right_hz: f64,
    damping_ratio: f64,
    same_mode: bool,
) -> f64 {
    match policy {
        ModalCombination::Srss => f64::from(u8::from(same_mode)),
        ModalCombination::TenPercent => {
            // Regulatory Guide 1.92, Revision 1, Eq. 6: spacing relative to the lower
            // frequency, with the ten percent boundary counted as closely spaced.
            let lower = left_hz.min(right_hz);
            let upper = left_hz.max(right_hz);
            f64::from(u8::from(upper <= 1.1 * lower))
        }
        ModalCombination::CompleteQuadraticCombination => {
            cqc_coefficient(left_hz, right_hz, damping_ratio)
        }
        ModalCombination::AbsoluteSum => 1.0,
    }
}

fn cqc_coefficient(left_hz: f64, right_hz: f64, damping: f64) -> f64 {
    if left_hz == right_hz {
        return 1.0;
    }
    let ratio = right_hz / left_hz;
    let numerator = 8.0 * damping * damping * (1.0 + ratio) * ratio.powf(1.5);
    let denominator =
        (1.0 - ratio * ratio).powi(2) + 4.0 * damping * damping * ratio * (1.0 + ratio).powi(2);
    numerator / denominator
}

fn validate_vectors(vectors: &[Vec<f64>]) -> Result<usize, FeaRunError> {
    validate_slices(&vectors.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

fn validate_slices(vectors: &[&[f64]]) -> Result<usize, FeaRunError> {
    let width = vectors.first().map(|vector| vector.len()).unwrap_or(0);
    if width == 0
        || vectors
            .iter()
            .any(|vector| vector.len() != width || vector.iter().any(|value| !value.is_finite()))
    {
        return Err(FeaRunError::Solve(
            "response vectors must be finite, nonempty, and shape-compatible".into(),
        ));
    }
    Ok(width)
}
