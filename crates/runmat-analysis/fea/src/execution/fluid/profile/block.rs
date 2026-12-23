//! Profile of one retained time block of the original fluid wire shape.

use super::super::{AnalysisExecutionResult, LIMITS};
use super::{original_profile, BoundaryProfiles, OriginalProfile, Repeated};
use runmat_canonical_codec::{profile_serialized_shape, SerializedCanonicalProfile};
use runmat_execution::Digest;
use serde::Serialize;

pub(in crate::execution::fluid) fn original_block_profile<'a>(
    cells: usize,
    faces: usize,
    authorities: impl Iterator<Item = &'a str> + Clone,
    intervals: usize,
    retained: usize,
) -> impl Serialize {
    #[derive(Serialize)]
    #[serde(bound(serialize = "BoundaryProfiles<I>: Serialize"))]
    struct Block<I> {
        identity: Digest,
        start_ordinal: usize,
        end_ordinal: usize,
        intervals: Repeated<super::super::FluidIntervalEvidence>,
        retained: Repeated<(usize, OriginalProfile<I>)>,
    }
    Block {
        identity: Digest::from_bytes([0; 32]),
        start_ordinal: usize::MAX,
        end_ordinal: usize::MAX,
        intervals: Repeated {
            sample: super::super::FluidIntervalEvidence {
                ordinal: usize::MAX,
                outer_iterations: usize::MAX,
                linear_iterations: u64::MAX,
                momentum_relative: f64::MAX,
                continuity_relative: f64::MAX,
                fields_digest: Digest::from_bytes([0; 32]),
            },
            count: intervals,
        },
        retained: Repeated {
            sample: (usize::MAX, original_profile(cells, faces, authorities)),
            count: retained,
        },
    }
}

pub(in crate::execution::fluid) fn original_block_encoding_profile<'a>(
    cells: usize,
    faces: usize,
    authorities: impl Iterator<Item = &'a str> + Clone,
    intervals: usize,
    retained: usize,
) -> AnalysisExecutionResult<SerializedCanonicalProfile> {
    Ok(profile_serialized_shape(
        &original_block_profile(cells, faces, authorities, intervals, retained),
        LIMITS,
    )?)
}
