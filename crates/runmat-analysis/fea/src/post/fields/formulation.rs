use runmat_analysis_core::AnalysisField;
use runmat_analysis_core::{AnalysisFieldLayout, FieldLocation, ObservationQuantity};
use runmat_simulation_usage::{
    AsyncCapacityOwner, LedgerError, OperationCount, UsageCategory, UsageContext,
};

use crate::{
    algebra::coercivity::NumericalCapacityError,
    assembly::{
        dofs::StructuralDofKind,
        elements::{
            beam::{local_stiffness_matrix, BeamElementError, BeamSection, BEAM_ELEMENT_DOF_COUNT},
            shell::SHELL_ELEMENT_DOF_COUNT,
        },
        AssemblySummary, BeamRecoveryElementSummary, ShellRecoveryElementSummary,
    },
    contracts::{
        FEA_FIELD_STRUCTURAL_BEAM_AXIAL_FORCE, FEA_FIELD_STRUCTURAL_BEAM_BENDING_MOMENT,
        FEA_FIELD_STRUCTURAL_BEAM_BENDING_STRESS, FEA_FIELD_STRUCTURAL_BEAM_NORMAL_STRESS,
        FEA_FIELD_STRUCTURAL_BEAM_SHEAR_FORCE, FEA_FIELD_STRUCTURAL_BEAM_TORSION_MOMENT,
        FEA_FIELD_STRUCTURAL_BEAM_TORSION_STRESS, FEA_FIELD_STRUCTURAL_SHELL_BENDING_MOMENT,
        FEA_FIELD_STRUCTURAL_SHELL_MEMBRANE_FORCE, FEA_FIELD_STRUCTURAL_SHELL_TRANSVERSE_SHEAR,
        FEA_FIELD_STRUCTURAL_SHELL_VON_MISES,
    },
    planning::resource::{execute_scoped_chunks, LocalExecutionPlan, ScopedLocalExecutionError},
    post::error::StructuralFieldRecoveryError,
    progress::{cancellation_token, FeaCancellationToken},
};

struct BeamResultValues {
    axial_force: Vec<f64>,
    shear_force: Vec<f64>,
    torsion_moment: Vec<f64>,
    bending_moment: Vec<f64>,
    bending_stress: Vec<f64>,
    torsion_stress: Vec<f64>,
    normal_stress: Vec<f64>,
}

/// The grant is for the selected immutable beam schedule. The stiffness kernel
/// owns its 64 operations; only the two matvecs and active stress ratios are
/// reserved by this recovery loop.
pub(super) async fn recover_beam_result_fields_with_capacity<A>(
    summary: &AssemblySummary,
    solution: &[f64],
    plan: LocalExecutionPlan,
    owner: Option<&dyn AsyncCapacityOwner<A>>,
) -> Result<Option<Vec<AnalysisField>>, NumericalCapacityError<StructuralFieldRecoveryError, A>> {
    if summary.structural_beam_recovery.is_empty() {
        return Ok(None);
    }
    let mut work = OperationCount::ZERO;
    for beam in &summary.structural_beam_recovery {
        validate_beam_recovery_input(beam).map_err(NumericalCapacityError::Numerical)?;
        work = work
            .checked_add(OperationCount::from_operations(64 + beam_outer_work(beam)))
            .map_err(LedgerError::from)
            .map_err(StructuralFieldRecoveryError::from)
            .map_err(NumericalCapacityError::Numerical)?;
    }
    if let Some(owner) = owner {
        owner
            .ensure_capacity(work)
            .await
            .map_err(NumericalCapacityError::Admission)?;
    }
    recover_beam_result_fields(summary, solution, plan).map_err(NumericalCapacityError::Numerical)
}

fn validate_beam_recovery_input(
    beam: &BeamRecoveryElementSummary,
) -> Result<(), StructuralFieldRecoveryError> {
    let source = beam
        .section
        .validate()
        .and_then(|()| beam.material.validate())
        .and_then(|()| {
            let length = beam.length_m.canonical_value();
            if length > 0.0 && length.is_finite() {
                Ok(())
            } else {
                Err(BeamElementError::DegenerateLength)
            }
        });
    source.map_err(|source| StructuralFieldRecoveryError::Beam {
        element_id: beam.element_id.clone(),
        source,
    })
}

/// Two dense 12-term dot products per output: 2 × 12 × (12 products + 11
/// additions) = 552. Each positive section ratio adds one multiply/divide pair. The few operations of
/// the largest normal stress aren't counted, so a study costs the same whether it asks for it or not.
fn beam_outer_work(beam: &BeamRecoveryElementSummary) -> u64 {
    let section = beam.section;
    let bending_y = (section.outer_fiber_z_m.canonical_value() > 0.0
        && section.iy_m4.canonical_value() > 0.0) as u64;
    let bending_z = (section.outer_fiber_y_m.canonical_value() > 0.0
        && section.iz_m4.canonical_value() > 0.0) as u64;
    let torsion = (section.torsion_outer_radius_m.canonical_value() > 0.0
        && section.torsion_j_m4.canonical_value() > 0.0) as u64;
    552 + 2 * (bending_y + bending_z + torsion)
}

pub(super) fn recover_beam_result_fields(
    summary: &AssemblySummary,
    solution: &[f64],
    plan: LocalExecutionPlan,
) -> Result<Option<Vec<AnalysisField>>, StructuralFieldRecoveryError> {
    if summary.structural_beam_recovery.is_empty() {
        return Ok(None);
    }
    let cancellation = cancellation_token();
    let mut values = if plan.is_serial() {
        recover_beam_result_values(
            summary,
            solution,
            &summary.structural_beam_recovery,
            &cancellation,
        )?
    } else {
        let usage = UsageContext::capture();
        let partitions = execute_scoped_chunks(
            plan,
            summary.structural_beam_recovery.len() as u64,
            |chunk| {
                let _usage = usage.as_ref().map(UsageContext::enter);
                recover_beam_result_values(
                    summary,
                    solution,
                    &summary.structural_beam_recovery
                        [chunk.start() as usize..chunk.end_exclusive() as usize],
                    &cancellation,
                )
            },
        )
        .map_err(scoped_recovery_error)?;
        let mut merged = BeamResultValues::with_capacity(summary.structural_beam_recovery.len());
        for mut partition in partitions {
            merged.append(&mut partition);
        }
        merged
    };
    if cancellation.is_cancelled() {
        return Err(StructuralFieldRecoveryError::Cancelled);
    }
    let normal_stress = AnalysisField::host_f64(
        FEA_FIELD_STRUCTURAL_BEAM_NORMAL_STRESS,
        AnalysisFieldLayout::scalar(
            ObservationQuantity::BeamNormalStress,
            FieldLocation::Element,
        ),
        vec![summary.structural_beam_recovery.len()],
        std::mem::take(&mut values.normal_stress),
    );
    let mut fields = values.into_fields();
    fields.push(normal_stress);
    Ok(Some(fields))
}

impl BeamResultValues {
    fn into_fields(self) -> Vec<AnalysisField> {
        let element_count = self.axial_force.len();
        vec![
            AnalysisField::host_f64(
                FEA_FIELD_STRUCTURAL_BEAM_AXIAL_FORCE,
                AnalysisFieldLayout::scalar(
                    ObservationQuantity::BeamAxialForce,
                    FieldLocation::Element,
                ),
                vec![element_count],
                self.axial_force,
            ),
            AnalysisField::host_f64(
                FEA_FIELD_STRUCTURAL_BEAM_SHEAR_FORCE,
                AnalysisFieldLayout::canonical(
                    ObservationQuantity::BeamShearForce,
                    FieldLocation::Element,
                ),
                vec![element_count, 2],
                self.shear_force,
            ),
            AnalysisField::host_f64(
                FEA_FIELD_STRUCTURAL_BEAM_TORSION_MOMENT,
                AnalysisFieldLayout::scalar(
                    ObservationQuantity::BeamTorsionMoment,
                    FieldLocation::Element,
                ),
                vec![element_count],
                self.torsion_moment,
            ),
            AnalysisField::host_f64(
                FEA_FIELD_STRUCTURAL_BEAM_BENDING_MOMENT,
                AnalysisFieldLayout::canonical(
                    ObservationQuantity::BeamBendingMoment,
                    FieldLocation::Element,
                ),
                vec![element_count, 2],
                self.bending_moment,
            ),
            AnalysisField::host_f64(
                FEA_FIELD_STRUCTURAL_BEAM_BENDING_STRESS,
                AnalysisFieldLayout::canonical(
                    ObservationQuantity::BeamBendingStress,
                    FieldLocation::Element,
                ),
                vec![element_count, 2],
                self.bending_stress,
            ),
            AnalysisField::host_f64(
                FEA_FIELD_STRUCTURAL_BEAM_TORSION_STRESS,
                AnalysisFieldLayout::scalar(
                    ObservationQuantity::BeamTorsionStress,
                    FieldLocation::Element,
                ),
                vec![element_count],
                self.torsion_stress,
            ),
        ]
    }

    fn with_capacity(count: usize) -> Self {
        Self {
            axial_force: Vec::with_capacity(count),
            shear_force: Vec::with_capacity(count * 2),
            torsion_moment: Vec::with_capacity(count),
            bending_moment: Vec::with_capacity(count * 2),
            bending_stress: Vec::with_capacity(count * 2),
            torsion_stress: Vec::with_capacity(count),
            normal_stress: Vec::with_capacity(count),
        }
    }

    fn append(&mut self, other: &mut Self) {
        self.axial_force.append(&mut other.axial_force);
        self.shear_force.append(&mut other.shear_force);
        self.torsion_moment.append(&mut other.torsion_moment);
        self.bending_moment.append(&mut other.bending_moment);
        self.bending_stress.append(&mut other.bending_stress);
        self.torsion_stress.append(&mut other.torsion_stress);
        self.normal_stress.append(&mut other.normal_stress);
    }
}

/// Beam fields of the real and imaginary parts of one harmonic response. Both parts come from
/// the element end with the larger amplitude, so together they are the phasor of one section.
pub(in crate::post) fn recover_beam_phasor_fields(
    summary: &AssemblySummary,
    real: &[f64],
    imaginary: &[f64],
) -> Result<[Vec<AnalysisField>; 2], StructuralFieldRecoveryError> {
    recover_beam_part_values(
        summary,
        [real, imaginary],
        &summary.structural_beam_recovery,
        &cancellation_token(),
    )
    .map(|parts| parts.map(BeamResultValues::into_fields))
}

fn recover_beam_result_values(
    summary: &AssemblySummary,
    solution: &[f64],
    beams: &[BeamRecoveryElementSummary],
    cancellation: &FeaCancellationToken,
) -> Result<BeamResultValues, StructuralFieldRecoveryError> {
    recover_beam_part_values(summary, [solution], beams, cancellation).map(|[values]| values)
}

/// Recovers the parts of one response together, so every part reports the same element end.
fn recover_beam_part_values<const PARTS: usize>(
    summary: &AssemblySummary,
    parts: [&[f64]; PARTS],
    beams: &[BeamRecoveryElementSummary],
    cancellation: &FeaCancellationToken,
) -> Result<[BeamResultValues; PARTS], StructuralFieldRecoveryError> {
    let mut values = parts.map(|_| BeamResultValues::with_capacity(beams.len()));
    let usage = UsageContext::capture();

    for beam in beams {
        if cancellation.is_cancelled() {
            return Err(StructuralFieldRecoveryError::Cancelled);
        }
        validate_beam_recovery_input(beam)?;
        let outer_work = beam_outer_work(beam) * PARTS as u64;
        let mut batch = usage
            .as_ref()
            .map(|usage| {
                usage.ledger().reserve(
                    UsageCategory::Solve,
                    OperationCount::from_operations(outer_work),
                )
            })
            .transpose()?;
        let q_local = parts.map(|solution| {
            let q_global = beam_global_displacement(summary, solution, beam);
            multiply_beam_matrix_vector(&beam.transform_global_to_local, &q_global)
        });
        let k_local = match local_stiffness_matrix(
            beam.section,
            beam.material,
            beam.length_m.canonical_value(),
        ) {
            Ok(matrix) => matrix,
            Err(source) => {
                if let Some(batch) = &mut batch {
                    batch.complete(OperationCount::from_operations(276))?;
                }
                return Err(StructuralFieldRecoveryError::Beam {
                    element_id: beam.element_id.clone(),
                    source,
                });
            }
        };
        let f_local = q_local.map(|q_local| multiply_beam_matrix_vector(&k_local, &q_local));
        let size = |row: usize| {
            f_local
                .iter()
                .fold(0.0_f64, |size, part| size.hypot(part[row]))
        };
        let axial_row = if size(0) >= size(6) { 0 } else { 6 };
        let sections = f_local
            .each_ref()
            .map(|f_local| section_actions(beam, f_local));
        let actions: [[f64; PARTS]; 5] = std::array::from_fn(|action| {
            peak_along_member(
                sections.map(|[near, _]| near[action]),
                sections.map(|[_, far]| far[action]),
            )
        });
        for (part, values) in values.iter_mut().enumerate() {
            let axial = f_local[part][axial_row];
            let [shear_y, shear_z, torsion, bending_y, bending_z] =
                actions.map(|action| action[part]);

            values.axial_force.push(axial);
            values.shear_force.extend([shear_y, shear_z]);
            values.torsion_moment.push(torsion);
            values.bending_moment.extend([bending_y, bending_z]);
            values.bending_stress.extend([
                bending_stress_from_moment(
                    bending_y,
                    beam.section.outer_fiber_z_m.canonical_value(),
                    beam.section.iy_m4.canonical_value(),
                ),
                bending_stress_from_moment(
                    bending_z,
                    beam.section.outer_fiber_y_m.canonical_value(),
                    beam.section.iz_m4.canonical_value(),
                ),
            ]);
            values.torsion_stress.push(torsion_stress_from_moment(
                torsion,
                beam.section.torsion_outer_radius_m.canonical_value(),
                beam.section.torsion_j_m4.canonical_value(),
            ));
            // A phasor has no largest amount over the section; harmonic steps don't publish one.
            if PARTS == 1 {
                values
                    .normal_stress
                    .push(largest_normal_stress(&beam.section, &f_local[part]));
            }
        }
        if let Some(batch) = &mut batch {
            batch.complete(OperationCount::from_operations(outer_work))?;
        }
    }

    Ok(values)
}

fn beam_global_displacement(
    summary: &AssemblySummary,
    solution: &[f64],
    beam: &BeamRecoveryElementSummary,
) -> [f64; BEAM_ELEMENT_DOF_COUNT] {
    let mut q = [0.0; BEAM_ELEMENT_DOF_COUNT];
    for (node_offset, node_index) in [beam.node_i_index, beam.node_j_index].iter().enumerate() {
        for (component, kind) in StructuralDofKind::ORDER.iter().enumerate() {
            let target = node_offset * StructuralDofKind::ORDER.len() + component;
            q[target] = summary
                .structural_dof_layout
                .index(*node_index, *kind)
                .and_then(|row| solution.get(row).copied())
                .unwrap_or(0.0);
        }
    }
    q
}

fn multiply_beam_matrix_vector(
    matrix: &[[f64; BEAM_ELEMENT_DOF_COUNT]; BEAM_ELEMENT_DOF_COUNT],
    vector: &[f64; BEAM_ELEMENT_DOF_COUNT],
) -> [f64; BEAM_ELEMENT_DOF_COUNT] {
    let mut out = [0.0; BEAM_ELEMENT_DOF_COUNT];
    for (row, out_value) in out.iter_mut().enumerate() {
        *out_value = matrix[row]
            .iter()
            .zip(vector.iter())
            .map(|(entry, value)| entry * value)
            .sum();
    }
    out
}

/// A member whose direction cosine with an axis is smaller than this is normal to it.
const NORMAL_DIRECTION_COSINE: f64 = 1.0e-9;

/// Shear y and z, torsion moment, and bending moment about y and z at both ends of an element,
/// first the end that comes first along the member.
///
/// The signs belong to the section and not to the element, whose node order the mesh chooses. The
/// member runs toward increasing global x, or y where it is normal to x, or z where it is normal to
/// both; within 1e-9 of a right angle (as a direction cosine) counts as normal. Local y follows the
/// assigned orientation and local z completes the right-handed frame. A bending moment is positive
/// where it pulls the +z side (about y) or the +y side (about z); shear and torsion are positive as
/// the part further along the member acts on the part before it.
fn section_actions(
    beam: &BeamRecoveryElementSummary,
    f_local: &[f64; BEAM_ELEMENT_DOF_COUNT],
) -> [[f64; 5]; 2] {
    let axis = &beam.transform_global_to_local[0][..3];
    let forward = axis
        .iter()
        .find(|component| component.abs() > NORMAL_DIRECTION_COSINE)
        .is_none_or(|component| *component > 0.0);
    let along = if forward { 1.0 } else { -1.0 };
    let at = |end: &[f64], face: f64| {
        [
            along * face * end[1],
            face * end[2],
            face * end[3],
            along * face * end[4],
            -face * end[5],
        ]
    };
    let (first, last) = (at(&f_local[..6], -1.0), at(&f_local[6..], 1.0));
    if forward {
        [first, last]
    } else {
        [last, first]
    }
}

/// The value at the end where its size over all parts (one for a static value, the real and the
/// imaginary one of an amplitude) is larger. Equal sizes take the end that comes first along the
/// member, so that rounding doesn't choose it.
fn peak_along_member<const PARTS: usize>(near: [f64; PARTS], far: [f64; PARTS]) -> [f64; PARTS] {
    let size = |parts: &[f64; PARTS]| parts.iter().fold(0.0_f64, |size, part| size.hypot(*part));
    let (near_size, far_size) = (size(&near), size(&far));
    let magnitude = near_size.max(far_size);
    let peak = if near_size > 0.0 && near_size >= magnitude * (1.0 - 1.0e-9) {
        near.map(|part| part / near_size * magnitude)
    } else {
        far
    };
    // A zero has no sign.
    peak.map(|part| part + 0.0)
}

fn bending_stress_from_moment(moment_n_m: f64, outer_fiber_m: f64, inertia_m4: f64) -> f64 {
    if outer_fiber_m > 0.0 && inertia_m4 > 0.0 {
        moment_n_m * outer_fiber_m / inertia_m4
    } else {
        0.0
    }
}

/// Where a section has its largest normal stress.
#[derive(Clone, Copy)]
enum NormalStress {
    /// On the outer circle, where both bending moments act together.
    Round,
    /// At a corner, where the two bending stresses add up. That is exact for a rectangle. For a
    /// section given by its numbers it is the corner of the box around it, which is on the high
    /// side when the section doesn't reach that corner.
    Corner,
}

/// `None` where an outer distance is missing.
fn normal_stress_kind(section: &BeamSection) -> Option<NormalStress> {
    let (y, z) = (
        section.outer_fiber_y_m.canonical_value(),
        section.outer_fiber_z_m.canonical_value(),
    );
    let known = section.area_m2.canonical_value() > 0.0
        && section.iy_m4.canonical_value() > 0.0
        && section.iz_m4.canonical_value() > 0.0
        && y > 0.0
        && z > 0.0;
    known.then(|| {
        if y == z && section.is_round(y) {
            NormalStress::Round
        } else {
            NormalStress::Corner
        }
    })
}

/// The larger one of both ends of an element. 0 where an outer distance is missing: the output is
/// then left out, with a warning.
pub(super) fn largest_normal_stress(
    section: &BeamSection,
    f_local: &[f64; BEAM_ELEMENT_DOF_COUNT],
) -> f64 {
    normal_stress_kind(section).map_or(0.0, |kind| {
        let [first, last] = [&f_local[..6], &f_local[6..]]
            .map(|end| normal_stress(section, kind, [end[0], end[4], end[5]]));
        first.max(last)
    })
}

/// The largest amount of axial and bending stress together over the outer points of the section,
/// from the axial force and the bending moments about y and z at one end. An amount has no sign,
/// so the direction of the member doesn't matter.
fn normal_stress(
    section: &BeamSection,
    kind: NormalStress,
    [axial, about_y, about_z]: [f64; 3],
) -> f64 {
    let (iy, iz) = (
        section.iy_m4.canonical_value(),
        section.iz_m4.canonical_value(),
    );
    let (y, z) = (
        section.outer_fiber_y_m.canonical_value(),
        section.outer_fiber_z_m.canonical_value(),
    );
    let bending = match kind {
        NormalStress::Round => about_y.hypot(about_z) * z / iy,
        NormalStress::Corner => about_y.abs() * z / iy + about_z.abs() * y / iz,
    };
    axial.abs() / section.area_m2.canonical_value() + bending
}

fn torsion_stress_from_moment(moment_n_m: f64, outer_radius_m: f64, torsion_j_m4: f64) -> f64 {
    if outer_radius_m > 0.0 && torsion_j_m4 > 0.0 {
        moment_n_m * outer_radius_m / torsion_j_m4
    } else {
        0.0
    }
}

struct ShellResultValues {
    membrane_force: Vec<f64>,
    bending_moment: Vec<f64>,
    transverse_shear: Vec<f64>,
    von_mises: Vec<f64>,
}

/// The constitutive layer count fixes the outer resultants schedule. Geometry
/// and MITC operators retain their own admitted boundaries (62 + 68 + 597).
/// Constitutive invariant validation is outside this reference numerical
/// kernel, as in the other FEA validation boundaries.
pub(super) async fn recover_shell_result_fields_with_capacity<A>(
    summary: &AssemblySummary,
    solution: &[f64],
    plan: LocalExecutionPlan,
    owner: Option<&dyn AsyncCapacityOwner<A>>,
) -> Result<Option<Vec<AnalysisField>>, NumericalCapacityError<StructuralFieldRecoveryError, A>> {
    if summary.structural_shell_recovery.is_empty() {
        return Ok(None);
    }
    let mut work = OperationCount::ZERO;
    for shell in &summary.structural_shell_recovery {
        let selected = shell_outer_work(shell)
            .map_err(StructuralFieldRecoveryError::from)
            .map_err(NumericalCapacityError::Numerical)?
            .checked_add(OperationCount::from_operations(62 + 68 + 597))
            .map_err(LedgerError::from)
            .map_err(StructuralFieldRecoveryError::from)
            .map_err(NumericalCapacityError::Numerical)?;
        work = work
            .checked_add(selected)
            .map_err(LedgerError::from)
            .map_err(StructuralFieldRecoveryError::from)
            .map_err(NumericalCapacityError::Numerical)?;
    }
    if let Some(owner) = owner {
        owner
            .ensure_capacity(work)
            .await
            .map_err(NumericalCapacityError::Admission)?;
    }
    recover_shell_result_fields(summary, solution, plan).map_err(NumericalCapacityError::Numerical)
}

/// 18 frame dots (90), two B3 contractions (210), B2 (70), four D3 (60),
/// D2 (6), and two add3 (6) = 442. Each layer has two surfaces; each surface
/// uses scale3 (3), add3 (3), D3 (15), and von Mises (9) = 30.
fn shell_outer_work(shell: &ShellRecoveryElementSummary) -> Result<OperationCount, LedgerError> {
    let layers = u64::try_from(shell.constitutive.recovery_layers.len())
        .map_err(|_| LedgerError::CountOverflow)?;
    OperationCount::from_operations(60)
        .checked_mul(layers)
        .and_then(|layers| layers.checked_add(OperationCount::from_operations(442)))
        .map_err(LedgerError::from)
}

pub(super) fn recover_shell_result_fields(
    summary: &AssemblySummary,
    solution: &[f64],
    plan: LocalExecutionPlan,
) -> Result<Option<Vec<AnalysisField>>, StructuralFieldRecoveryError> {
    if summary.structural_shell_recovery.is_empty() {
        return Ok(None);
    }
    let cancellation = cancellation_token();
    let values = if plan.is_serial() {
        recover_shell_result_values(
            summary,
            solution,
            &summary.structural_shell_recovery,
            &cancellation,
        )?
    } else {
        let usage = UsageContext::capture();
        let partitions = execute_scoped_chunks(
            plan,
            summary.structural_shell_recovery.len() as u64,
            |chunk| {
                let _usage = usage.as_ref().map(UsageContext::enter);
                recover_shell_result_values(
                    summary,
                    solution,
                    &summary.structural_shell_recovery
                        [chunk.start() as usize..chunk.end_exclusive() as usize],
                    &cancellation,
                )
            },
        )
        .map_err(scoped_recovery_error)?;
        let mut merged = ShellResultValues::with_capacity(summary.structural_shell_recovery.len());
        for mut partition in partitions {
            merged.append(&mut partition);
        }
        merged
    };
    if cancellation.is_cancelled() {
        return Err(StructuralFieldRecoveryError::Cancelled);
    }
    let element_count = summary.structural_shell_recovery.len();
    Ok(Some(vec![
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_SHELL_MEMBRANE_FORCE,
            AnalysisFieldLayout::canonical(
                ObservationQuantity::ShellMembraneForce,
                FieldLocation::Element,
            ),
            vec![element_count, 3],
            values.membrane_force,
        ),
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_SHELL_BENDING_MOMENT,
            AnalysisFieldLayout::canonical(
                ObservationQuantity::ShellBendingMoment,
                FieldLocation::Element,
            ),
            vec![element_count, 3],
            values.bending_moment,
        ),
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_SHELL_TRANSVERSE_SHEAR,
            AnalysisFieldLayout::canonical(
                ObservationQuantity::ShellTransverseShear,
                FieldLocation::Element,
            ),
            vec![element_count, 2],
            values.transverse_shear,
        ),
        AnalysisField::host_f64(
            FEA_FIELD_STRUCTURAL_SHELL_VON_MISES,
            AnalysisFieldLayout::scalar(ObservationQuantity::ShellVonMises, FieldLocation::Element),
            vec![element_count],
            values.von_mises,
        ),
    ]))
}

fn recover_shell_result_values(
    summary: &AssemblySummary,
    solution: &[f64],
    shells: &[ShellRecoveryElementSummary],
    cancellation: &FeaCancellationToken,
) -> Result<ShellResultValues, StructuralFieldRecoveryError> {
    let mut values = ShellResultValues::with_capacity(shells.len());
    let usage = UsageContext::capture();

    for shell in shells {
        if cancellation.is_cancelled() {
            return Err(StructuralFieldRecoveryError::Cancelled);
        }
        let outer_work = shell_outer_work(shell)?;
        let mut batch = usage
            .as_ref()
            .map(|usage| usage.ledger().reserve(UsageCategory::Solve, outer_work))
            .transpose()?;
        let q = shell_node_values(summary, solution, shell);
        let global_displacement =
            std::array::from_fn::<_, SHELL_ELEMENT_DOF_COUNT, _>(|index| q[index / 6][index % 6]);
        let result = crate::assembly::elements::shell::recover_resultants_for_constitutive(
            &shell.constitutive,
            shell.geometry,
            global_displacement,
        )
        .map_err(|source| StructuralFieldRecoveryError::Shell {
            element_id: shell.element_id.clone(),
            source,
        })?;
        values.membrane_force.extend(result.membrane_force_n_per_m);
        values.bending_moment.extend(result.bending_moment_n);
        values
            .transverse_shear
            .extend(result.transverse_shear_n_per_m);
        values.von_mises.push(result.surface_von_mises_pa);
        if let Some(batch) = &mut batch {
            batch.complete(outer_work)?;
        }
    }

    Ok(values)
}

impl ShellResultValues {
    fn with_capacity(count: usize) -> Self {
        Self {
            membrane_force: Vec::with_capacity(count * 3),
            bending_moment: Vec::with_capacity(count * 3),
            transverse_shear: Vec::with_capacity(count * 2),
            von_mises: Vec::with_capacity(count),
        }
    }

    fn append(&mut self, other: &mut Self) {
        self.membrane_force.append(&mut other.membrane_force);
        self.bending_moment.append(&mut other.bending_moment);
        self.transverse_shear.append(&mut other.transverse_shear);
        self.von_mises.append(&mut other.von_mises);
    }
}

fn scoped_recovery_error(
    error: ScopedLocalExecutionError<StructuralFieldRecoveryError>,
) -> StructuralFieldRecoveryError {
    match error {
        ScopedLocalExecutionError::Work { source, .. } => source,
        other => StructuralFieldRecoveryError::ScopedExecution {
            reason: other.to_string(),
        },
    }
}

fn shell_node_values(
    summary: &AssemblySummary,
    solution: &[f64],
    shell: &ShellRecoveryElementSummary,
) -> [[f64; 6]; 3] {
    let mut out = [[0.0; 6]; 3];
    for (node_offset, node_index) in shell.node_indices.iter().enumerate() {
        for (component, kind) in StructuralDofKind::ORDER.iter().enumerate() {
            out[node_offset][component] = summary
                .structural_dof_layout
                .index(*node_index, *kind)
                .and_then(|row| solution.get(row).copied())
                .unwrap_or(0.0);
        }
    }
    out
}
