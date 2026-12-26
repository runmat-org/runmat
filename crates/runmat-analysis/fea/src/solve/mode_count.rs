//! The count that proves a list of lowest modes complete, and the one error for a list that isn't.
//!
//! An eigenvalue search stops when the pairs it holds are accurate. That says nothing about a pair
//! it never met: a block of `p` start vectors spans at most `p` directions of a group of equal
//! eigenvalues, and further ones appear through rounding alone. The inertia of `K − σ B` at a shift
//! `σ` below the highest returned value counts the eigenvalues independently of the search.
use serde::{Deserialize, Serialize};

/// What a study counts, by the name its author uses.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountedModes {
    NaturalFrequencies,
    CavityModes,
    BucklingModes,
}

impl std::fmt::Display for CountedModes {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::NaturalFrequencies => "natural frequencies",
            Self::CavityModes => "cavity modes",
            Self::BucklingModes => "buckling modes",
        })
    }
}

/// Modes a search did not return although they lie below its highest one.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[error(
    "the search for the {subject} is incomplete: {counted} lie below the highest value it reached \
     and it found {returned} of them, so {missing} are missing. Request a few more modes, or \
     change the mesh size slightly, and run the study again"
)]
pub struct MissingModes {
    pub subject: CountedModes,
    pub counted: usize,
    pub returned: usize,
    pub missing: usize,
}

/// A search whose higher modes missed the study's accuracy. A run never publishes these.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, thiserror::Error)]
#[error("{accurate} of the {searched} {subject} the search took reached the study's accuracy. {}", advice(.can_give))]
pub struct InaccurateModes {
    pub subject: CountedModes,
    pub searched: usize,
    pub accurate: usize,
    /// The largest number to request whose search stays within the accurate modes.
    pub can_give: usize,
}

fn advice(can_give: &usize) -> String {
    match can_give {
        0 => "Change the mesh size slightly, and run the study again".into(),
        count => format!("This study can give {count}: request {count} or fewer, and run it again"),
    }
}

impl InaccurateModes {
    /// Judges a search by its ascending `values` and whether each is `accurate`. A request searches
    /// `probes` modes further, and a group of values equal to `tolerance` counts whole. `None` when
    /// every mode is accurate.
    pub(crate) fn among(
        subject: CountedModes,
        values: &[f64],
        accurate: &[bool],
        probes: usize,
        tolerance: f64,
    ) -> Option<Self> {
        let leading = accurate.iter().take_while(|accurate| **accurate).count();
        if leading == values.len() {
            return None;
        }
        let apart = |low: usize, high: usize| {
            values[high] - values[low] > tolerance * values[high].abs().max(values[low].abs())
        };
        let can_give = (probes + 1..=leading)
            .rev()
            .find(|&end| apart(end - 1, end) && apart(end - probes - 1, end - 1))
            .map_or(0, |end| end - probes);
        Some(Self {
            subject,
            searched: values.len(),
            accurate: accurate.iter().filter(|accurate| **accurate).count(),
            can_give,
        })
    }
}

impl MissingModes {
    /// The modes a count found below its shift and the search did not return, if there are any.
    pub(crate) fn between(subject: CountedModes, counted: usize, returned: usize) -> Option<Self> {
        (counted > returned).then(|| Self {
            subject,
            counted,
            returned,
            missing: counted - returned,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_search_that_misses_the_accuracy_names_the_number_it_can_give() {
        // Twelve modes, of which 8 and 9 are equal; the last three are inaccurate.
        let values = [1., 2., 3., 4., 5., 6., 7., 8., 8., 10., 11., 12.];
        let accurate = |count: usize| (0..12).map(|i| i < count).collect::<Vec<_>>();
        let judge = |count, probes| {
            InaccurateModes::among(
                CountedModes::NaturalFrequencies,
                &values,
                &accurate(count),
                probes,
                1.0e-6,
            )
        };
        assert_eq!(judge(12, 4), None);
        assert_eq!(judge(9, 4).unwrap().can_give, 5);
        // The search for 4 would end inside the equal pair.
        assert_eq!(judge(8, 4).unwrap().can_give, 3);
        assert_eq!(judge(4, 4).unwrap().can_give, 0);
        assert_eq!(
            judge(9, 4).unwrap().to_string(),
            "9 of the 12 natural frequencies the search took reached the study's accuracy. This \
             study can give 5: request 5 or fewer, and run it again"
        );
    }
}
