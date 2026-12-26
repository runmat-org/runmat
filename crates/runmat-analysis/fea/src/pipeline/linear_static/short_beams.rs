//! Names the cause when a frame's static solve stops because its beam elements are too short.
//!
//! The bending terms of a beam element grow with 1/length³. Rounding the displacement to one
//! double then leaves a force of about `ε·|K||u|`, and below some element length this force alone
//! exceeds the solver's limit. No further solving gets below it, but longer elements do.

use std::collections::BTreeSet;

use crate::{
    assembly::{dofs::StructuralDofKind, AssemblySummary, BeamRecoveryElementSummary},
    contracts::SolverMethod,
    solve::linear::{LinearSolveResult, DEFAULT_RELATIVE_TOLERANCE},
};

/// Above this part of the load the leftover force is no longer a matter of rounding.
const LARGEST_ROUNDING_RESIDUAL: f64 = 1.0e-3;
/// A frame that moves more than this part of its member length is treated as loosely held.
const LARGEST_RELATIVE_MOVEMENT: f64 = 0.1;

/// The message for a stopped solve, or `None` when short beam elements do not explain it.
pub(super) fn stopped_by_rounding(
    summary: &AssemblySummary,
    result: &LinearSolveResult,
) -> Option<String> {
    let relative_residual = result.relative_residual?;
    let beams = &summary.structural_beam_recovery;
    if result.converged
        || result.solver_method != SolverMethod::SparseDirectCholesky
        || beams.is_empty()
        || summary.structural_solid_element_count > 0
        || summary.structural_shell_element_count > 0
        || !(DEFAULT_RELATIVE_TOLERANCE..=LARGEST_ROUNDING_RESIDUAL).contains(&relative_residual)
        || result.residual_norm > rounding_force(summary, &result.solution)?
        || !moves_like_a_held_frame(summary, beams, &result.solution)
    {
        return None;
    }
    let lengths = beams.iter().map(|beam| beam.length_m.canonical_value());
    let shortest = lengths.clone().fold(f64::INFINITY, f64::min) * 1.0e3;
    let longest = lengths.fold(0.0, f64::max) * 1.0e3;
    Some(format!(
        "FEA_BEAM_ELEMENTS_TOO_SHORT: some beam elements are too short for the solver's accuracy \
         check. The mesh has {} beam elements, from {shortest:.3} mm to {longest:.3} mm long. The \
         forces are out of balance by {relative_residual:.1e} of the load, and the limit is \
         {DEFAULT_RELATIVE_TOLERANCE:.0e}. Rounding alone causes this much with elements this \
         short. Use longer elements: raise `target_size` for straight members or \
         `maximum_deviation` for curved members, and remove very short edges from the geometry. A \
         larger `maximum_deviation` changes the result a little. On a half circle of 1.5 m radius \
         the displacement was 0.006 % off with 0.4 mm and 0.09 % off with 6.4 mm; the support \
         moment moved by 0.0001 % at most.",
        beams.len(),
    ))
}

/// An upper bound of the force that rounding leaves: `(m + 2)·ε·‖|K||u|‖` with `m` the longest row.
fn rounding_force(summary: &AssemblySummary, displacement: &[f64]) -> Option<f64> {
    let matrix = summary.operator.operators().stiffness();
    let (pattern, values) = (matrix.pattern(), matrix.values());
    let (mut squares, mut longest_row) = (0.0, 0);
    for row in 0..matrix.rows() {
        let range = pattern.row_range(row);
        longest_row = longest_row.max(range.len());
        let mut force = 0.0;
        for entry in range {
            let column = usize::try_from(pattern.column_indices()[entry]).ok()?;
            force += (values[entry] * displacement.get(column)?).abs();
        }
        squares += force * force;
    }
    Some((longest_row + 2) as f64 * f64::EPSILON * squares.sqrt())
}

/// Whether the members' own bending can explain the movement. A structure held only by a nearly
/// loose support moves much further, and longer elements would not help it.
fn moves_like_a_held_frame(
    summary: &AssemblySummary,
    beams: &[BeamRecoveryElementSummary],
    displacement: &[f64],
) -> bool {
    let length: f64 = beams
        .iter()
        .map(|beam| beam.length_m.canonical_value())
        .sum();
    let bending_stiffness = beams
        .iter()
        .map(|beam| {
            beam.material.youngs_modulus_pa.canonical_value()
                * beam
                    .section
                    .iy_m4
                    .canonical_value()
                    .min(beam.section.iz_m4.canonical_value())
        })
        .fold(f64::INFINITY, f64::min);
    let nodes = beams
        .iter()
        .flat_map(|beam| [beam.node_i_index, beam.node_j_index])
        .collect::<BTreeSet<_>>();
    let (mut force, mut moment, mut movement) = (0.0_f64, 0.0_f64, 0.0_f64);
    for node in nodes {
        for kind in StructuralDofKind::ORDER {
            let Some(row) = summary.structural_dof_layout.index(node, kind) else {
                continue;
            };
            if kind.is_translational() {
                force += summary.physical_load[row].abs();
                movement = movement.max(displacement[row].abs());
            } else {
                moment += summary.physical_load[row].abs();
            }
        }
    }
    let bending = (force * length + moment) * length * length / bending_stiffness;
    movement <= (LARGEST_RELATIVE_MOVEMENT * length).min(bending)
}

#[cfg(test)]
#[path = "short_beams_tests.rs"]
mod tests;
