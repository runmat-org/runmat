//! What a random response says about the modes it used: how many, of how many, with which share
//! of the mass, and whether modes were left out that respond to the excitation.

use runmat_analysis_core::RandomExcitationSpectrum;

use crate::{
    assembly::dofs::StructuralDofKind,
    contracts::FeaRunError,
    diagnostics::{FeaDiagnostic, FeaDiagnosticSeverity},
    pipeline::modal_basis::{ModalBasisArtifact, ModalBasisMode},
};

use super::{plan::normalized_direction, ModalRandomResponseResult};

/// How many of the computed modes a random response used and which share of the mass they hold.
pub const RANDOM_RESPONSE_MODES_USED_CODE: &str = "FEA_RANDOM_RESPONSE_MODES_USED";
/// Modes that respond to the excitation were left out, and the result depends on them.
pub const RANDOM_RESPONSE_MODES_LEFT_OUT_CODE: &str = "FEA_RANDOM_RESPONSE_MODES_LEFT_OUT";

/// A share of the mass below which leaving out modes is worth a warning.
const WELL_COVERED_MASS_RATIO: f64 = 0.9;
/// The smallest share of the mass that counts as a response. Rounding leaves about 1e-26.
const RESPONDING_MASS_RATIO: f64 = 1.0e-9;
/// A node stands still when it moves less than this part of the largest movement.
const STILL_MOVEMENT_RATIO: f64 = 1.0e-9;
/// A mode moves a node when the node reaches this part of the mode's largest movement.
const MOVING_SHAPE_RATIO: f64 = 1.0e-6;

const TRANSLATIONS: [StructuralDofKind; 3] = [
    StructuralDofKind::Ux,
    StructuralDofKind::Uy,
    StructuralDofKind::Uz,
];

/// The share of the mass a set of modes holds in the direction of one excitation channel.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct ChannelMassShare {
    pub(super) channel: String,
    pub(super) ratio: f64,
}

/// The statements about the modes of a finished random response: always the number of modes and
/// their share of the mass, and a warning when modes were left out that change the result.
pub fn random_response_mode_diagnostics(
    basis: &ModalBasisArtifact,
    excitation: &RandomExcitationSpectrum,
    result: &ModalRandomResponseResult,
) -> Result<Vec<FeaDiagnostic>, FeaRunError> {
    let used = result.selected_mode_count();
    let shares = excitation
        .channels
        .iter()
        .zip(result.captured_mass_ratio_by_channel())
        .map(|(channel, ratio)| ChannelMassShare {
            channel: channel.channel_id.0.clone(),
            ratio: *ratio,
        })
        .collect::<Vec<_>>();
    let mut diagnostics = vec![FeaDiagnostic {
        code: RANDOM_RESPONSE_MODES_USED_CODE.into(),
        severity: FeaDiagnosticSeverity::Info,
        message: modes_used(used, basis.modes().len(), &shares),
    }];
    let directions = excitation
        .channels
        .iter()
        .map(|channel| normalized_direction(channel.direction.vector))
        .collect::<Result<Vec<_>, _>>()?;
    let left_out = basis
        .modes()
        .iter()
        .skip(used)
        .filter(|mode| responds(basis, mode, &directions))
        .collect::<Vec<_>>();
    let poorly_covered = shares
        .iter()
        .any(|share| share.ratio < WELL_COVERED_MASS_RATIO);
    if !left_out.is_empty()
        && (poorly_covered || stills_a_moving_node(basis, &left_out, result.dof_rms()))
    {
        diagnostics.push(FeaDiagnostic {
            code: RANDOM_RESPONSE_MODES_LEFT_OUT_CODE.into(),
            severity: FeaDiagnosticSeverity::Warning,
            message: modes_left_out(
                used,
                basis.modes().len(),
                &shares,
                result.policy().minimum_cumulative_mass_ratio,
            ),
        });
    }
    Ok(diagnostics)
}

fn modes_used(used: usize, computed: usize, shares: &[ChannelMassShare]) -> String {
    format!("Uses {used} of {computed} modes, {}.", held_mass(shares))
}

fn modes_left_out(
    used: usize,
    computed: usize,
    shares: &[ChannelMassShare],
    required: f64,
) -> String {
    let holders = if used == 1 {
        "that mode already holds"
    } else {
        "those modes already hold"
    };
    format!(
        "This random response uses {used} of the {computed} computed modes, because {holders} {}, \
         and this study asks for {}. The modes that were left out respond to this excitation too, \
         so results can be too small or zero. Raise `minimum_cumulative_mass_ratio` to use more \
         modes.",
        held_mass(shares),
        percent(required)
    )
}

/// The refusal of a basis whose computed modes together hold too little of the mass.
pub(super) fn too_few_modes(computed: usize, shares: &[ChannelMassShare], required: f64) -> String {
    let holders = if computed == 1 {
        "The 1 computed mode holds".to_string()
    } else {
        format!("The {computed} computed modes hold")
    };
    format!(
        "{holders} {}, and this study asks for {}. Compute more modes, or lower \
         `minimum_cumulative_mass_ratio`.",
        held_mass(shares),
        percent(required)
    )
}

fn held_mass(shares: &[ChannelMassShare]) -> String {
    shares
        .iter()
        .enumerate()
        .map(|(index, share)| {
            let of_the_mass = if index == 0 { " of the mass" } else { "" };
            format!(
                "{}{of_the_mass} in the direction of `{}`",
                percent(share.ratio),
                share.channel
            )
        })
        .collect::<Vec<_>>()
        .join(" and ")
}

/// Rounded down to a tenth, so a share just below the limit never reads as the limit. The guard
/// keeps a share such as 0.7, which binary numbers hold slightly low, at 70 %.
fn percent(ratio: f64) -> String {
    let tenths = (ratio * 1000.0 + 1.0e-6).floor() / 10.0;
    format!("{tenths} %")
}

fn responds(basis: &ModalBasisArtifact, mode: &ModalBasisMode, directions: &[[f64; 3]]) -> bool {
    directions.iter().any(|direction| {
        let participation = direction
            .iter()
            .zip(mode.directional())
            .map(|(component, metric)| component * metric.participation_factor())
            .sum::<f64>();
        participation * participation * mode.modal_mass()
            > RESPONDING_MASS_RATIO * basis.total_free_mass_in_direction(*direction)
    })
}

/// Whether some node stands still in the result although a mode that was left out moves it.
fn stills_a_moving_node(
    basis: &ModalBasisArtifact,
    left_out: &[&ModalBasisMode],
    dof_rms: &[f64],
) -> bool {
    let layout = basis.coordinates().full_dof_layout();
    let movement = |values: &[f64]| {
        (0..layout.node_count())
            .map(|node| {
                TRANSLATIONS
                    .iter()
                    .filter_map(|kind| layout.index(node, *kind))
                    .map(|row| values[row].abs())
                    .fold(0.0, f64::max)
            })
            .collect::<Vec<f64>>()
    };
    let largest = |values: &[f64]| values.iter().copied().fold(0.0, f64::max);
    let result = movement(dof_rms);
    let still = STILL_MOVEMENT_RATIO * largest(&result);
    left_out.iter().any(|mode| {
        let shape = movement(mode.dof_shape());
        let moving = MOVING_SHAPE_RATIO * largest(&shape);
        result
            .iter()
            .zip(&shape)
            .any(|(result, shape)| *result <= still && *shape > moving)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn share(channel: &str, ratio: f64) -> ChannelMassShare {
        ChannelMassShare {
            channel: channel.into(),
            ratio,
        }
    }

    #[test]
    fn a_finished_run_names_its_modes_and_their_share_of_the_mass() {
        assert_eq!(
            modes_used(3, 25, &[share("x", 0.91)]),
            "Uses 3 of 25 modes, 91 % of the mass in the direction of `x`."
        );
        assert_eq!(
            modes_used(3, 25, &[share("x", 0.91), share("up", 0.953)]),
            "Uses 3 of 25 modes, 91 % of the mass in the direction of `x` and 95.3 % in the \
             direction of `up`."
        );
    }

    #[test]
    fn the_warning_names_the_share_reached_and_the_share_asked_for() {
        assert_eq!(
            modes_left_out(1, 25, &[share("x", 0.0537)], 0.05),
            "This random response uses 1 of the 25 computed modes, because that mode already \
             holds 5.3 % of the mass in the direction of `x`, and this study asks for 5 %. The \
             modes that were left out respond to this excitation too, so results can be too small \
             or zero. Raise `minimum_cumulative_mass_ratio` to use more modes."
        );
    }

    #[test]
    fn the_refusal_never_rounds_a_missed_share_up_to_the_limit() {
        assert_eq!(
            too_few_modes(25, &[share("x", 0.8999)], 0.9),
            "The 25 computed modes hold 89.9 % of the mass in the direction of `x`, and this \
             study asks for 90 %. Compute more modes, or lower `minimum_cumulative_mass_ratio`."
        );
        assert_eq!(percent(0.7), "70 %");
        assert_eq!(percent(0.95), "95 %");
        assert_eq!(percent(1.0), "100 %");
    }
}
