//! The count that proves a list of lowest modes complete, and the one error for a list that isn't.
//!
//! An eigenvalue search stops when the pairs it holds are accurate. That says nothing about a pair
//! it never met: a block of `p` start vectors spans at most `p` directions of a group of equal
//! eigenvalues, and further ones appear through rounding alone. The inertia of `K − σ B` at a shift
//! `σ` below the highest returned value counts the eigenvalues independently of the search.
use serde::{Deserialize, Serialize};

use runmat_sparse_solvers::{
    csr::CsrRef,
    eigen::{EigenResult, PencilInertia, DENSE_DIMENSION},
    ordering::Ordering,
    SolverError,
};

use super::shared_sparse::with_plan;
use crate::planning::resource::LocalExecutionPlan;

/// Least distance of the count from the highest returned value, relative to that value's scale. A
/// search with a looser tolerance counts at its tolerance instead, so the error of an accepted
/// pair can't pass for a missing one. The rest of a group that the requested number cuts
/// in two lies above the count: the list then holds the requested number of lowest values.
const COUNT_DISTANCE: f64 = 1.0e-6;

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
    /// `probes` modes further, and a group of values equal to `tolerance` counts whole. Without
    /// probes the search ends at the request itself. `None` when every mode is accurate.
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
            .find(|&end| apart(end - 1, end) && (probes == 0 || apart(end - probes - 1, end - 1)))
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

/// Compares `values`, the ascending eigenvalues a search returned for `K x = λ B x`, with the
/// number of eigenvalues below the highest of them.
///
/// `K` must be positive definite. `B` may be indefinite: `K − σ B` starts at `K` for `σ = 0`. Its
/// eigenvalues in the variable `σ` are the roots `λ`, and along `0 < σ` each eigenvalue
/// `1 − σ θ` of the pencil `(K − σ B, K)`, with `θ = 1/λ`, falls through zero once at a positive
/// `λ` and never at a negative one. The negative pivots at `σ` therefore count exactly the roots
/// in `(0, σ)`; roots of the other sign don't enter.
///
/// The caller releases its factorization first, so the count reuses the memory that one held.
pub(crate) fn missing_modes(
    stiffness: CsrRef<'_, f64>,
    right: CsrRef<'_, f64>,
    values: &[f64],
    tolerance: f64,
    subject: CountedModes,
) -> Result<Option<MissingModes>, SolverError> {
    let Some(&highest) = values.last() else {
        return Ok(None);
    };
    let probe = highest - COUNT_DISTANCE.max(tolerance) * highest;
    if probe <= 0.0 {
        return Ok(None);
    }
    let control = super::shared_sparse::control();
    let counted = PencilInertia::analyze(stiffness, right, &Ordering::Auto, control)?
        .count(probe, control)?
        .negative;
    let returned = values.iter().filter(|&&value| value < probe).count();
    Ok(MissingModes::between(subject, counted, returned))
}

/// The `count` lowest pairs of `K x = λ B x` a study asks for, as [`missing_modes`] takes them.
pub(crate) struct LowestPairs<'a> {
    pub stiffness: CsrRef<'a, f64>,
    pub right: CsrRef<'a, f64>,
    pub count: usize,
    pub tolerance: f64,
    pub plan: LocalExecutionPlan,
    pub subject: CountedModes,
}

/// Completes `result`, the pairs a first search returned, or an empty one. It counts below the
/// highest value and searches again until nothing is missing.
/// `search(found, wanted)` returns the `wanted` lowest pairs whose vectors the `found` ones don't
/// span. Every search must bring some of the missing pairs in; one that brings none stops the
/// study with [`MissingModes`]. Returns whether it searched.
///
/// The search and the count each need a factorization. Neither is alive during the other.
pub(crate) fn complete_lowest<E: From<SolverError> + From<MissingModes>>(
    request: LowestPairs<'_>,
    result: &mut EigenResult,
    mut search: impl FnMut(&[f64], usize) -> Result<EigenResult, E>,
) -> Result<bool, E> {
    let LowestPairs {
        stiffness,
        right,
        count,
        tolerance,
        plan,
        subject,
    } = request;
    let n = stiffness.nrows();
    let mut searched = false;
    let mut before = usize::MAX;
    loop {
        let wanted = if result.values.len() < count {
            count - result.values.len()
        } else {
            let missing = with_plan(plan, || {
                missing_modes(stiffness, right, &result.values, tolerance, subject)
            })?;
            let Some(missing) = missing else {
                return Ok(searched);
            };
            if missing.missing >= before {
                return Err(missing.into());
            }
            before = missing.missing;
            missing.missing.min(count)
        };
        searched = true;
        let brought = if n <= DENSE_DIMENSION {
            // Such a pencil is solved densely, which returns every copy.
            *result = search(&[], count)?;
            result.values.len()
        } else {
            let further = search(&result.vectors, wanted)?;
            let brought = further.values.len();
            merge_lowest(result, further, count, n);
            brought
        };
        // Fewer pairs than asked for exist, or the caller reports a search that didn't converge.
        let exhausted = brought == 0 || n <= DENSE_DIMENSION;
        if !result.converged || (exhausted && result.values.len() < count) {
            return Ok(searched);
        }
    }
}

/// Keeps the `count` lowest pairs of both searches, ascending.
fn merge_lowest(result: &mut EigenResult, further: EigenResult, count: usize, n: usize) {
    let mut pairs = Vec::with_capacity(result.values.len() + further.values.len());
    for (source, found) in [&*result, &further].into_iter().enumerate() {
        pairs.extend((0..found.values.len()).map(|index| (found.values[index], source, index)));
    }
    pairs.sort_by(|left, right| left.0.total_cmp(&right.0));
    pairs.truncate(count);
    let pick = |source: usize| if source == 0 { &*result } else { &further };
    let gather = |of: fn(&EigenResult) -> &[f64]| {
        pairs
            .iter()
            .map(|&(_, source, index)| of(pick(source))[index])
            .collect::<Vec<_>>()
    };
    let values = gather(|found| &found.values);
    let residuals = gather(|found| &found.residuals);
    let backward_errors = gather(|found| &found.backward_errors);
    let vectors = pairs
        .iter()
        .flat_map(|&(_, source, index)| &pick(source).vectors[index * n..(index + 1) * n])
        .copied()
        .collect();
    result.converged &= further.converged;
    result.restarts += further.restarts;
    result.operator_applications += further.operator_applications;
    result.values = values;
    result.residuals = residuals;
    result.backward_errors = backward_errors;
    result.vectors = vectors;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::{MatrixProperties, OperatorRole, RealSparseAssembler, RealSparseMatrix};
    use crate::solve::shared_sparse::CsrArrays;

    fn diagonal(values: &[f64]) -> RealSparseMatrix {
        let mut matrix = RealSparseAssembler::new(
            values.len(),
            values.len(),
            OperatorRole::Stiffness,
            MatrixProperties::SYMMETRIC_INDEFINITE,
        );
        for (row, value) in values.iter().enumerate() {
            matrix.add(row, row, *value);
        }
        matrix.finish().unwrap()
    }

    fn missing(stiffness: &[f64], right: &[f64], values: &[f64]) -> Option<MissingModes> {
        let (stiffness, right) = (diagonal(stiffness), diagonal(right));
        missing_modes(
            CsrArrays::of(&stiffness).view(),
            CsrArrays::of(&right).view(),
            values,
            1.0e-10,
            CountedModes::BucklingModes,
        )
        .unwrap()
    }

    #[test]
    fn a_skipped_copy_of_an_equal_value_is_counted() {
        let stiffness = [1.0, 1.0, 1.0, 2.0, 3.0];
        let ones = [1.0; 5];
        assert_eq!(missing(&stiffness, &ones, &[1.0, 1.0, 1.0, 2.0]), None);
        let found = missing(&stiffness, &ones, &[1.0, 1.0, 2.0]).unwrap();
        assert_eq!((found.counted, found.returned, found.missing), (3, 2, 1));
    }

    #[test]
    fn a_group_cut_by_the_requested_number_is_complete() {
        assert_eq!(missing(&[1.0, 2.0, 2.0, 2.0], &[1.0; 4], &[1.0, 2.0]), None);
    }

    /// Load factors 2, 2, 5 and −1, −3: the negative ones belong to the reversed load.
    #[test]
    fn negative_load_factors_do_not_enter_the_count() {
        let stiffness = [2.0, 2.0, 5.0, 1.0, 3.0];
        let stress = [1.0, 1.0, 1.0, -1.0, -1.0];
        assert_eq!(missing(&stiffness, &stress, &[2.0, 2.0, 5.0]), None);
        let found = missing(&stiffness, &stress, &[2.0, 5.0]).unwrap();
        assert_eq!((found.counted, found.returned), (2, 1));
    }

    /// Eight equal values and one higher; the first search returned five of them.
    #[test]
    fn a_search_that_brings_nothing_stops_with_the_number_missing() {
        let n = 500;
        let stiffness = diagonal(&vec![1.0; n]);
        let right = (0..n)
            .map(|i| if i < 8 { 0.5 } else { 1.0 / (2.5 + i as f64) })
            .collect::<Vec<_>>();
        let right = diagonal(&right);
        let pairs = |rows: &[usize], values: &[f64]| {
            let mut vectors = vec![0.0; n * rows.len()];
            for (index, row) in rows.iter().enumerate() {
                vectors[index * n + row] = 1.0;
            }
            EigenResult {
                values: values.to_vec(),
                vectors,
                residuals: vec![0.0; rows.len()],
                backward_errors: vec![0.0; rows.len()],
                converged: true,
                restarts: 0,
                operator_applications: 0,
                shift: 0.0,
                factorization: None,
                factor_kind: None,
                sturm: None,
            }
        };
        let (stiffness, right) = (CsrArrays::of(&stiffness), CsrArrays::of(&right));
        for further in [pairs(&[], &[]), pairs(&[20], &[22.5])] {
            let mut result = pairs(&[0, 1, 2, 3, 4, 8], &[2.0, 2.0, 2.0, 2.0, 2.0, 10.5]);
            let error = complete_lowest::<Stop>(
                LowestPairs {
                    stiffness: stiffness.view(),
                    right: right.view(),
                    count: 6,
                    tolerance: 1.0e-10,
                    plan: LocalExecutionPlan::serial(),
                    subject: CountedModes::BucklingModes,
                },
                &mut result,
                |found, wanted| {
                    assert_eq!((found.len(), wanted), (6 * n, 3));
                    Ok(further.clone())
                },
            )
            .unwrap_err();
            assert_eq!(
                error.0.to_string(),
                "the search for the buckling modes is incomplete: 8 lie below the highest value \
                 it reached and it found 5 of them, so 3 are missing. Request a few more modes, \
                 or change the mesh size slightly, and run the study again"
            );
        }
    }

    #[derive(Debug)]
    struct Stop(MissingModes);

    impl From<MissingModes> for Stop {
        fn from(missing: MissingModes) -> Self {
            Self(missing)
        }
    }

    impl From<SolverError> for Stop {
        fn from(error: SolverError) -> Self {
            panic!("the count failed: {error}")
        }
    }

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
        // Without probes every leading accurate mode counts, up to a gap in the values.
        assert_eq!(judge(9, 0).unwrap().can_give, 9);
        assert_eq!(judge(8, 0).unwrap().can_give, 7);
        assert_eq!(judge(1, 0).unwrap().can_give, 1);
        assert_eq!(judge(0, 0).unwrap().can_give, 0);
        assert_eq!(
            judge(9, 4).unwrap().to_string(),
            "9 of the 12 natural frequencies the search took reached the study's accuracy. This \
             study can give 5: request 5 or fewer, and run it again"
        );
    }
}
