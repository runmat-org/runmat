//! What a person reads when a run or one of its parts reaches a time limit.
//!
//! Every text names the limit and its length, and how to get past it where there is a way. A
//! host adds the sentence that names its own setting.
use runmat_analysis_fea::FeaProgressPhase;
use std::time::Duration;

pub(crate) fn run(limit: Duration, phase: FeaProgressPhase, phase_elapsed: Duration) -> String {
    let phase = match phase {
        FeaProgressPhase::GeometryLoad => "reading the geometry",
        FeaProgressPhase::RegionResolution => "finding the regions of the geometry",
        FeaProgressPhase::MeshPrep => "meshing",
        FeaProgressPhase::ModelAssembly => "assembling the model",
        FeaProgressPhase::Solve => "solving",
        FeaProgressPhase::Postprocess => "computing the results",
        FeaProgressPhase::ArtifactPersistence | FeaProgressPhase::Complete => "saving the results",
    };
    format!(
        "The run reached its time limit of {} while {phase}, which had taken {}.",
        duration(limit),
        duration(phase_elapsed)
    )
}

pub(crate) fn geometry_script(limit: Duration) -> String {
    format!(
        "the geometry script took longer than {}, the fixed limit for a geometry script; make it faster",
        duration(limit)
    )
}

pub(crate) fn input_functions(limit: Duration) -> String {
    format!(
        "the functions that compute the study's inputs took longer than {}, their fixed limit; make them faster",
        duration(limit)
    )
}

pub(crate) fn assessment_function(limit: Duration) -> String {
    format!(
        "the assessment function took longer than {}, the fixed limit for one evaluation; make it faster",
        duration(limit)
    )
}

/// A task that reached the limit its study sets.
pub(crate) fn task(limit: Duration) -> String {
    format!(
        "one task of the run took longer than its time limit of {}",
        duration(limit)
    )
}

/// A host recognizes these words and adds the length of the cluster time and its own setting.
pub(crate) const CLUSTER_TIME: &str = "the run reached the end of its cluster time";

pub(crate) fn cluster_time() -> String {
    CLUSTER_TIME.into()
}

/// Whether the diagnostic of a cluster run says that its cluster time was over. A host then adds
/// the length and names its own setting.
pub fn reached_cluster_time(diagnostic: &str) -> bool {
    diagnostic.contains(CLUSTER_TIME)
}

/// `2 h 5 min`, `45 s`: the two largest units of a duration.
fn duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    if seconds == 0 {
        return format!("{} ms", duration.as_millis());
    }
    let units = [
        (seconds / 86_400, "d"),
        (seconds / 3_600 % 24, "h"),
        (seconds / 60 % 60, "min"),
        (seconds % 60, "s"),
    ];
    let first = units
        .iter()
        .position(|(count, _)| *count > 0)
        .unwrap_or(units.len() - 1);
    units[first..]
        .iter()
        .take(2)
        .filter(|(count, _)| *count > 0)
        .map(|(count, unit)| format!("{count} {unit}"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_text_names_the_limit_and_its_length() {
        let limit = Duration::from_secs(300);
        for (text, words) in [
            (
                geometry_script(limit),
                "geometry script took longer than 5 min",
            ),
            (
                input_functions(limit),
                "study's inputs took longer than 5 min",
            ),
            (
                assessment_function(limit),
                "assessment function took longer than 5 min",
            ),
            (task(limit), "took longer than its time limit of 5 min"),
            (
                run(limit, FeaProgressPhase::Solve, Duration::from_secs(120)),
                "reached its time limit of 5 min while solving, which had taken 2 min",
            ),
        ] {
            assert!(text.contains(words), "{text}");
        }
    }

    #[test]
    fn durations_read_in_their_two_largest_units() {
        for (seconds, text) in [
            (45, "45 s"),
            (3_600, "1 h"),
            (7_500, "2 h 5 min"),
            (90_000, "1 d 1 h"),
            (3_605, "1 h"),
        ] {
            assert_eq!(duration(Duration::from_secs(seconds)), text);
        }
    }
}
