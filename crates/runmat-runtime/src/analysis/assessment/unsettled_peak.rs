//! The warning on an assessed peak stress that the mesh has not settled.
use super::PublishedStudyAssessment;
use runmat_analysis_core::{LoweredAuthoredObservation, SpatialReduction};
use serde::{Deserialize, Serialize};

/// The recovery difference above which a peak stress is reported as not settled.
///
/// Refinement series of linear static studies place it. On Tet10 meshes, element peaks at sharp
/// inside corners stay between 0.50 and 0.78 at every mesh size and nodal ones between 0.33 and
/// 0.56, while peaks on smooth stress start at 0.21 or below on a coarse fillet and tend to
/// fall as the mesh is refined. On Tet4 meshes a sharp corner gives 0.56 to 0.74 and smooth
/// bending 0.12 to 0.46; those above the threshold are reported although no corner is involved,
/// because one constant-stress element at the peak reads it poorly.
///
/// A peak at the edge of a fixed face rises too slowly for one mesh to show it: such a peak gave
/// 0.13 while it was still rising, less than the settled fillet on its coarse mesh. No threshold
/// separates those two, so a peak below the threshold is not reported as settled.
pub(crate) const UNSETTLED_DIFFERENCE: f64 = 0.25;

/// Why an assessed peak stress is not settled.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnsettledPeak {
    /// The difference between the stress in the element at the peak and the averaged stress
    /// around it, as a fraction of the peak.
    pub stress_difference: f64,
    /// The warning in words, for a reader of the result.
    pub message: String,
}

/// The warning for `assessment`, whose output `producer` computes: set when the output is the
/// maximum of a solid von Mises field and its recovery difference exceeds
/// [`UNSETTLED_DIFFERENCE`]. It changes neither the result nor the verdict.
pub(super) fn of(
    assessment: &PublishedStudyAssessment,
    producer: &LoweredAuthoredObservation,
) -> Option<UnsettledPeak> {
    let maximum = producer
        .request
        .spec()?
        .reduction
        .as_ref()
        .is_some_and(|reduction| reduction.spatial == SpatialReduction::Maximum);
    let stress_difference = assessment
        .evidence
        .as_ref()?
        .recovery_difference
        .filter(|difference| maximum && *difference > UNSETTLED_DIFFERENCE)?;
    Some(UnsettledPeak {
        stress_difference,
        message: message(stress_difference),
    })
}

fn message(stress_difference: f64) -> String {
    format!(
        "This peak isn't settled. The stress in the element at the peak and the averaged \
         stress around it differ by {:.0}% of the peak, so a finer mesh there is likely to \
         change the peak and any factor or margin taken from it. Refine the mesh at the peak, \
         with Tet10 elements, and run again. If the peak keeps rising, it sits on a feature \
         with no finite stress in the model, such as a sharp inside corner, the edge of a \
         fixed face or a point load: model the corner's radius, or assess the stress in a \
         region away from it.",
        100.0 * stress_difference
    )
}
