use crate::execution::{
    StructuralModalResponseSpectrumAssemblyRequest, StructuralModalResponseSpectrumDirectionRequest,
};

use super::{add, count, invalid, invalid_error, multiply};
use crate::planning::resource::{
    ByteCount, Count, PhaseResourcePolicy, PreparedOutputResourceFacts, ResourcePlanningError,
    SolveResourcePolicy, CANONICAL_F64_BYTES_UPPER_BOUND,
};
use crate::solve::dynamics::{
    ModalResponseSpectrumModeContribution, ModalResponseSpectrumModeKind,
};
use runmat_canonical_codec::CanonicalLimits;

const DIRECTION_FIXED_PAYLOAD_BYTES: u64 = 256 * 1024;
const ASSEMBLY_FIXED_PAYLOAD_BYTES: u64 = 256 * 1024;
const RECEIPT_PAYLOAD_BYTES: u64 = 16 * 1024;
const MODE_RECORD_LIMITS: CanonicalLimits = CanonicalLimits::platform_content(65_536, 32);

pub(super) fn missing_mass_static_system_workspace_bytes(
    full_dimension: u64,
    reduced_dimension: u64,
    reduced_stiffness_nonzeros: u64,
    preconditioner_bytes: u64,
) -> Result<u64, ResourcePlanningError> {
    let reduced_stiffness_bytes = add(
        multiply(
            add(reduced_dimension, 1, "missing-mass reduced stiffness rows")?,
            8,
            "missing-mass reduced stiffness row offsets",
        )?,
        multiply(
            reduced_stiffness_nonzeros,
            16,
            "missing-mass reduced stiffness entries",
        )?,
        "missing-mass reduced stiffness storage",
    )?;
    let vector_values = add(
        multiply(
            full_dimension,
            6,
            "missing-mass full-order static workspace",
        )?,
        multiply(
            reduced_dimension,
            8,
            "missing-mass reduced static workspace",
        )?,
        "missing-mass static vector workspace",
    )?;
    add(
        add(
            reduced_stiffness_bytes,
            preconditioner_bytes,
            "missing-mass reduced system and preconditioner",
        )?,
        multiply(
            vector_values,
            8,
            "missing-mass static vector workspace bytes",
        )?,
        "missing-mass static system workspace",
    )
}

/// Response values one direction result holds: the periodic, rigid, combined and truncation
/// correction vectors.
fn direction_result_value_count(dofs: u64) -> Result<u64, ResourcePlanningError> {
    multiply(dofs, 4, "direction response vectors")
}

/// Memory policies of one direction task, whose two phases run one after the other. The solve
/// holds the work vectors (one per combined mode plus the combination vectors), correlation
/// pairs and interpolation values as workspace. Afterwards only the result remains, and the
/// output budget covers its construction.
pub(super) fn direction_phase_policies(
    dofs: u64,
    response_vector_count: u64,
    correlation_pairs: u64,
    point_count: u64,
    result_bytes: u64,
    output: &PreparedOutputResourceFacts,
) -> Result<(SolveResourcePolicy, PhaseResourcePolicy), ResourcePlanningError> {
    let workspace_values = [
        multiply(dofs, response_vector_count, "response work vector values")?,
        correlation_pairs,
        multiply(point_count, 2, "interpolation values")?,
    ]
    .into_iter()
    .try_fold(0, |total, values| {
        add(total, values, "response-spectrum workspace values")
    })?;
    Ok((
        SolveResourcePolicy::NoSolve {
            workspace_bytes_upper_bound: ByteCount(multiply(
                workspace_values,
                8,
                "response-spectrum workspace bytes",
            )?),
        },
        PhaseResourcePolicy {
            resident_value_count: Count(direction_result_value_count(dofs)?),
            resident_bytes_upper_bound: output.construction_resident_bytes_admission_budget,
            scratch_bytes: ByteCount(0),
            retained_bytes: ByteCount(result_bytes),
        },
    ))
}

/// Canonical payload ceiling of one direction result: the embedded request, the numerical
/// copy of its spectrum, four response vectors (periodic, rigid, combined and truncation
/// correction), and one contribution record and rigid coefficient per combined mode.
pub(super) fn direction_payload_bytes_upper_bound(
    request: &StructuralModalResponseSpectrumDirectionRequest,
    mode_count: u64,
) -> Result<u64, ResourcePlanningError> {
    request.validate().map_err(invalid_error)?;
    let request_bytes = count(
        request.canonical_bytes().map_err(invalid_error)?.len(),
        "request bytes",
    )?;
    let dofs = count(request.scope().physical_dof_count(), "physical DOFs")?;
    [
        multiply(request_bytes, 2, "request and numerical spectrum copies")?,
        multiply(
            direction_result_value_count(dofs)?,
            CANONICAL_F64_BYTES_UPPER_BOUND,
            "direction value bytes",
        )?,
        multiply(
            mode_count,
            add(
                mode_contribution_bytes_upper_bound()?,
                CANONICAL_F64_BYTES_UPPER_BOUND,
                "direction mode record",
            )?,
            "direction mode records",
        )?,
    ]
    .into_iter()
    .try_fold(DIRECTION_FIXED_PAYLOAD_BYTES, |total, bytes| {
        add(total, bytes, "direction payload")
    })
}

/// Widest canonical encoding of one mode record, measured on the record type itself so an
/// added field is charged without editing this bound.
fn mode_contribution_bytes_upper_bound() -> Result<u64, ResourcePlanningError> {
    let record = ModalResponseSpectrumModeContribution {
        kind: ModalResponseSpectrumModeKind::ResidualVector,
        mode_index: usize::MAX,
        frequency_hz: 0.0,
        interpolated_ordinate: 0.0,
        directional_participation_factor: 0.0,
        directional_effective_mass: 0.0,
        cumulative_mass_ratio: 0.0,
        generalized_peak: 0.0,
    };
    Ok(
        runmat_canonical_codec::profile_serialized_shape(&record, MODE_RECORD_LIMITS)
            .map_err(invalid_error)?
            .encoded_bytes_upper_bound,
    )
}

/// Canonical payload ceiling of the assembled result. The result embeds the assembly request
/// and repeats each entry's contribution, which the request's own encoding already contains,
/// so two request encodings cover both; the final combined response is one more vector.
pub fn structural_modal_response_spectrum_assembly_payload_bytes_upper_bound(
    request: &StructuralModalResponseSpectrumAssemblyRequest,
) -> Result<u64, ResourcePlanningError> {
    request.validate().map_err(invalid_error)?;
    let request_bytes = count(
        request.canonical_bytes().map_err(invalid_error)?.len(),
        "assembly request bytes",
    )?;
    let dofs = count(
        request.scope().physical_dof_count(),
        "assembly physical DOFs",
    )?;
    add(
        ASSEMBLY_FIXED_PAYLOAD_BYTES,
        add(
            multiply(request_bytes, 2, "request and numerical contributions")?,
            multiply(
                dofs,
                CANONICAL_F64_BYTES_UPPER_BOUND,
                "assembly combined response bytes",
            )?,
            "assembly variable payload",
        )?,
        "assembly payload",
    )
}

pub const fn structural_modal_response_spectrum_receipt_payload_bytes_upper_bound() -> u64 {
    RECEIPT_PAYLOAD_BYTES
}

pub(super) fn validate_output(
    output: &PreparedOutputResourceFacts,
    expected: u64,
    label: &'static str,
) -> Result<(), ResourcePlanningError> {
    if output.encoded_payload_bytes_upper_bound.0 != expected
        || output.transport_closure_bytes_upper_bound.0 < expected
        || output.construction_resident_bytes_admission_budget.0 < expected
    {
        return Err(invalid(format!(
            "{label} output facts differ from its canonical payload ceiling"
        )));
    }
    Ok(())
}
