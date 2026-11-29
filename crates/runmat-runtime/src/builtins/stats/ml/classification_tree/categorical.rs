//! Categorical predictors for fitctree: the `CategoricalPredictors`,
//! `AlgorithmForCategorical` and `MaxNumCategories` arguments and the
//! two-way category partitions of a node.
//!
//! Split search follows the fitctree page and "Splitting Categorical
//! Predictors in Classification Trees": exact search over all
//! 2^(L-1)-1 partitions; for two classes the optimal partition is one of the
//! L-1 splits of the levels ordered by the second class's probability; the
//! heuristics PullLeft, PCA and OVAbyClass for many levels and classes.

use super::training::impurity;
use super::*;

/// The `CategoricalPredictors` value before the predictor names are known.
#[derive(Clone, Debug)]
pub(super) enum CategoricalSelection {
    Indices(Vec<f64>),
    Logical(Vec<bool>),
    Names(Vec<String>),
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CategoricalAlgorithm {
    Auto,
    Exact,
    PullLeft,
    Pca,
    OvaByClass,
}

pub(super) fn parse_selection(value: &Value) -> BuiltinResult<CategoricalSelection> {
    if let Some(text) = scalar_text(value)? {
        if text.eq_ignore_ascii_case("all") {
            return Ok(CategoricalSelection::All);
        }
        return Ok(CategoricalSelection::Names(vec![text]));
    }
    match value {
        Value::Bool(flag) => Ok(CategoricalSelection::Logical(vec![*flag])),
        Value::LogicalArray(array) => Ok(CategoricalSelection::Logical(
            array.data.iter().map(|flag| *flag != 0).collect(),
        )),
        Value::StringArray(_) | Value::CharArray(_) | Value::Cell(_) => Ok(
            CategoricalSelection::Names(text_list(value, "CategoricalPredictors")?),
        ),
        _ => Ok(CategoricalSelection::Indices(numeric_vector(
            value,
            "CategoricalPredictors",
        )?)),
    }
}

pub(super) fn parse_algorithm(value: &Value) -> BuiltinResult<CategoricalAlgorithm> {
    let text = scalar_text(value)?
        .ok_or_else(|| fitctree_invalid("fitctree: AlgorithmForCategorical must be text"))?;
    Ok(match text.to_ascii_lowercase().as_str() {
        "exact" => CategoricalAlgorithm::Exact,
        "pullleft" => CategoricalAlgorithm::PullLeft,
        "pca" => CategoricalAlgorithm::Pca,
        "ovabyclass" => CategoricalAlgorithm::OvaByClass,
        other => {
            return Err(fitctree_invalid(format!(
                "fitctree: unsupported AlgorithmForCategorical '{other}'; use 'Exact', 'PullLeft', 'PCA' or 'OVAbyClass'"
            )))
        }
    })
}

/// Resolve the selection to one flag per predictor. `defaults` marks the
/// table variables that are categorical without the argument (logical).
pub(super) fn resolve(
    selection: Option<&CategoricalSelection>,
    names: &[String],
    defaults: &[bool],
) -> BuiltinResult<Vec<bool>> {
    let count = names.len();
    let Some(selection) = selection else {
        let mut flags = defaults.to_vec();
        flags.resize(count, false);
        return Ok(flags);
    };
    let mut flags = vec![false; count];
    match selection {
        CategoricalSelection::All => flags.iter_mut().for_each(|flag| *flag = true),
        CategoricalSelection::Logical(values) => {
            if values.len() != count {
                return Err(fitctree_invalid(format!(
                    "fitctree: a logical CategoricalPredictors value must have {count} elements"
                )));
            }
            flags.copy_from_slice(values);
        }
        CategoricalSelection::Indices(values) => {
            for value in values {
                if value.fract() != 0.0 || *value < 1.0 || *value > count as f64 {
                    return Err(fitctree_invalid(format!(
                        "fitctree: CategoricalPredictors indices must be integers from 1 to {count}"
                    )));
                }
                flags[*value as usize - 1] = true;
            }
        }
        CategoricalSelection::Names(values) => {
            for value in values {
                let index = names.iter().position(|name| name == value).ok_or_else(|| {
                    fitctree_invalid(format!(
                        "fitctree: CategoricalPredictors name '{value}' is not a predictor name"
                    ))
                })?;
                flags[index] = true;
            }
        }
    }
    Ok(flags)
}

/// One level of a categorical predictor at a node: its value, its weighted
/// class counts and the rows that hold it.
struct Level {
    value: f64,
    counts: Vec<f64>,
    weight: f64,
    rows: Vec<usize>,
}

/// Best two-way partition of a categorical predictor's levels at a node.
pub(super) fn best_categorical_split(
    spec: &FitSpec,
    rows: &[usize],
    col: usize,
) -> Option<SplitCandidate> {
    let classes = spec.class_names.len();
    let mut levels: Vec<Level> = Vec::new();
    for &row in rows {
        let value = x_value(&spec.x, row, col);
        if value.is_nan() {
            continue;
        }
        let position = match levels.iter().position(|level| level.value == value) {
            Some(position) => position,
            None => {
                levels.push(Level {
                    value,
                    counts: vec![0.0; classes],
                    weight: 0.0,
                    rows: Vec::new(),
                });
                levels.len() - 1
            }
        };
        let level = &mut levels[position];
        level.counts[spec.class_indices[row]] += spec.weights[row];
        level.weight += spec.weights[row];
        level.rows.push(row);
    }
    if levels.len() < 2 {
        return None;
    }
    levels.sort_by(|a, b| a.value.total_cmp(&b.value));
    let count = levels.len();
    let observed_classes = levels
        .iter()
        .fold(vec![0.0; classes], |mut totals, level| {
            totals
                .iter_mut()
                .zip(&level.counts)
                .for_each(|(t, c)| *t += c);
            totals
        })
        .iter()
        .filter(|total| **total > 0.0)
        .count();
    let algorithm = match spec.options.algorithm_for_categorical {
        CategoricalAlgorithm::Auto if observed_classes <= 2 => CategoricalAlgorithm::Exact,
        CategoricalAlgorithm::Auto if count <= spec.options.max_num_categories => {
            CategoricalAlgorithm::Exact
        }
        CategoricalAlgorithm::Auto => CategoricalAlgorithm::OvaByClass,
        other => other,
    };
    let probabilities = |level: &Level| -> Vec<f64> {
        if level.weight > 0.0 {
            level.counts.iter().map(|c| c / level.weight).collect()
        } else {
            vec![0.0; classes]
        }
    };
    // Candidate partitions as left-membership masks over the sorted levels.
    let mut candidates: Vec<Vec<bool>> = Vec::new();
    let ordered_prefixes = |order: &[usize], out: &mut Vec<Vec<bool>>| {
        for cut in 1..order.len() {
            let mut mask = vec![false; order.len()];
            order[..cut].iter().for_each(|&level| mask[level] = true);
            out.push(mask);
        }
    };
    match algorithm {
        CategoricalAlgorithm::Exact if observed_classes <= 2 => {
            // Breiman: order by the probability of one class; the optimum is a prefix.
            let target = levels
                .iter()
                .fold(vec![0.0; classes], |mut totals, level| {
                    totals
                        .iter_mut()
                        .zip(&level.counts)
                        .for_each(|(t, c)| *t += c);
                    totals
                })
                .iter()
                .rposition(|total| *total > 0.0)
                .unwrap_or(0);
            let mut order: Vec<usize> = (0..count).collect();
            order.sort_by(|a, b| {
                probabilities(&levels[*a])[target].total_cmp(&probabilities(&levels[*b])[target])
            });
            ordered_prefixes(&order, &mut candidates);
        }
        CategoricalAlgorithm::Exact => {
            if count > 32 {
                return None;
            }
            // Level 0 stays on the right: every partition once.
            for code in 1u64..(1u64 << (count - 1)) {
                candidates.push(
                    (0..count)
                        .map(|l| l > 0 && code >> (l - 1) & 1 == 1)
                        .collect(),
                );
            }
        }
        CategoricalAlgorithm::PullLeft => {
            let mut left = vec![false; count];
            while left.iter().filter(|flag| !**flag).count() > 1 {
                let mut best: Option<(f64, usize)> = None;
                for level in (0..count).filter(|l| !left[*l]) {
                    let mut trial = left.clone();
                    trial[level] = true;
                    if let Some(gain) = partition_gain(spec, &levels, &trial) {
                        if best.is_none_or(|(g, _)| gain > g) {
                            best = Some((gain, level));
                        }
                    }
                }
                let Some((_, level)) = best else { break };
                left[level] = true;
                candidates.push(left.clone());
            }
        }
        CategoricalAlgorithm::Pca => {
            let component = first_principal_component(&levels, classes, &probabilities);
            let scores: Vec<f64> = levels
                .iter()
                .map(|level| {
                    probabilities(level)
                        .iter()
                        .zip(&component)
                        .map(|(p, c)| p * c)
                        .sum()
                })
                .collect();
            let mut order: Vec<usize> = (0..count).collect();
            order.sort_by(|a, b| scores[*a].total_cmp(&scores[*b]));
            ordered_prefixes(&order, &mut candidates);
        }
        CategoricalAlgorithm::OvaByClass => {
            for class in 0..classes {
                let mut order: Vec<usize> = (0..count).collect();
                order.sort_by(|a, b| {
                    probabilities(&levels[*b])[class].total_cmp(&probabilities(&levels[*a])[class])
                });
                ordered_prefixes(&order, &mut candidates);
            }
        }
        CategoricalAlgorithm::Auto => unreachable!("resolved above"),
    }
    let mut best: Option<(f64, Vec<bool>)> = None;
    for mask in candidates {
        if let Some(gain) = partition_gain(spec, &levels, &mask) {
            if best.as_ref().is_none_or(|(g, _)| gain > *g) {
                best = Some((gain, mask));
            }
        }
    }
    let (gain, mask) = best?;
    let mut left_rows = Vec::new();
    let mut right_rows = Vec::new();
    let mut left_levels = Vec::new();
    let mut right_levels = Vec::new();
    for (level, on_left) in levels.iter().zip(&mask) {
        if *on_left {
            left_rows.extend_from_slice(&level.rows);
            left_levels.push(level.value);
        } else {
            right_rows.extend_from_slice(&level.rows);
            right_levels.push(level.value);
        }
    }
    left_rows.sort_unstable();
    right_rows.sort_unstable();
    Some(SplitCandidate {
        predictor: col,
        threshold: f64::NAN,
        categories: Some((left_levels, right_levels)),
        gain,
        left_rows,
        right_rows,
    })
}

/// Impurity decrease of a partition, or None when a child violates
/// MinLeafSize or carries no weight.
fn partition_gain(spec: &FitSpec, levels: &[Level], left: &[bool]) -> Option<f64> {
    let classes = spec.class_names.len();
    let mut left_counts = vec![0.0; classes];
    let mut right_counts = vec![0.0; classes];
    let (mut left_len, mut right_len) = (0usize, 0usize);
    for (level, on_left) in levels.iter().zip(left) {
        let (counts, len) = if *on_left {
            (&mut left_counts, &mut left_len)
        } else {
            (&mut right_counts, &mut right_len)
        };
        counts
            .iter_mut()
            .zip(&level.counts)
            .for_each(|(t, c)| *t += c);
        *len += level.rows.len();
    }
    let left_weight: f64 = left_counts.iter().sum();
    let right_weight: f64 = right_counts.iter().sum();
    if left_len < spec.options.min_leaf_size
        || right_len < spec.options.min_leaf_size
        || left_weight <= 0.0
        || right_weight <= 0.0
    {
        return None;
    }
    let parent: Vec<f64> = left_counts
        .iter()
        .zip(&right_counts)
        .map(|(l, r)| l + r)
        .collect();
    let total = left_weight + right_weight;
    let criterion = spec.options.split_criterion;
    Some(
        impurity(&parent, criterion)
            - left_weight / total * impurity(&left_counts, criterion)
            - right_weight / total * impurity(&right_counts, criterion),
    )
}

/// First principal component of the weighted, centered class-probability
/// matrix (levels by classes), by power iteration on the K-by-K covariance.
fn first_principal_component(
    levels: &[Level],
    classes: usize,
    probabilities: &dyn Fn(&Level) -> Vec<f64>,
) -> Vec<f64> {
    let total: f64 = levels
        .iter()
        .map(|level| level.weight)
        .sum::<f64>()
        .max(EPS);
    let rows: Vec<Vec<f64>> = levels.iter().map(probabilities).collect();
    let mut mean = vec![0.0; classes];
    for (row, level) in rows.iter().zip(levels) {
        mean.iter_mut()
            .zip(row)
            .for_each(|(m, p)| *m += level.weight * p / total);
    }
    let mut covariance = vec![0.0; classes * classes];
    for (row, level) in rows.iter().zip(levels) {
        for i in 0..classes {
            for j in 0..classes {
                covariance[i * classes + j] +=
                    level.weight * (row[i] - mean[i]) * (row[j] - mean[j]) / total;
            }
        }
    }
    let mut vector = vec![1.0 / (classes as f64).sqrt(); classes];
    for _ in 0..200 {
        let mut next = vec![0.0; classes];
        for i in 0..classes {
            next[i] = (0..classes)
                .map(|j| covariance[i * classes + j] * vector[j])
                .sum();
        }
        let norm = next.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm <= EPS {
            break;
        }
        next.iter_mut().for_each(|v| *v /= norm);
        let change: f64 = next.iter().zip(&vector).map(|(a, b)| (a - b).abs()).sum();
        vector = next;
        if change < 1e-12 {
            break;
        }
    }
    vector
}
