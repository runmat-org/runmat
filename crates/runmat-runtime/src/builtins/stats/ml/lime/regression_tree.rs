//! Weighted regression tree for the `lime` tree simple model.
//!
//! Splits minimize the weighted squared error (the fitrtree 'mse'
//! criterion), level by level, until `MaxNumSplits` branch nodes exist.
//! A node needs at least 10 observations to split (MinParentSize) and each
//! child at least one (MinLeafSize), the fitrtree defaults. A continuous
//! predictor splits at the midpoint between adjacent distinct values. A
//! categorical predictor splits its categories into two sets: the
//! categories are ordered by weighted mean response, which gives the best
//! binary partition for squared error (Breiman et al., 1984, Thm 4.5).

use super::invalid;
use crate::BuiltinResult;

const MIN_PARENT: usize = 10;

#[derive(Clone, Debug)]
pub(super) enum Rule {
    Threshold(f64),
    /// Category codes routed to the left child.
    Left(Vec<usize>),
}

#[derive(Clone, Debug)]
pub(super) struct Node {
    pub mean: f64,
    pub split: Option<(usize, Rule, usize, usize)>,
}

#[derive(Clone, Debug)]
pub(super) struct Tree {
    pub nodes: Vec<Node>,
}

impl Tree {
    /// The leaf reached by one observation; missing values stop at the node.
    pub(super) fn leaf(&self, row: &[f64]) -> usize {
        let mut node = 0;
        while let Some((predictor, rule, left, right)) = &self.nodes[node].split {
            let value = row[*predictor];
            if value.is_nan() {
                break;
            }
            let go_left = match rule {
                Rule::Threshold(threshold) => value <= *threshold,
                Rule::Left(codes) => codes.contains(&(value as usize)),
            };
            node = if go_left { *left } else { *right };
        }
        node
    }

    pub(super) fn predict(&self, row: &[f64]) -> f64 {
        self.nodes[self.leaf(row)].mean
    }
}

/// `columns` are predictor columns; `categorical[j]` marks code columns.
pub(super) fn fit(
    columns: &[Vec<f64>],
    categorical: &[bool],
    response: &[f64],
    weights: &[f64],
    max_splits: usize,
) -> BuiltinResult<Tree> {
    let rows: Vec<usize> = (0..response.len())
        .filter(|&row| weights[row] > 0.0 && response[row].is_finite())
        .collect();
    if rows.is_empty() {
        return Err(invalid(
            "the tree simple model has no positively weighted samples",
        ));
    }
    let mut nodes = vec![Node {
        mean: weighted_mean(&rows, response, weights),
        split: None,
    }];
    let mut members = vec![rows];
    let mut level = vec![0usize];
    let mut splits = 0;
    while !level.is_empty() && splits < max_splits {
        let mut next = Vec::new();
        for node in level {
            if splits >= max_splits {
                break;
            }
            let rows = std::mem::take(&mut members[node]);
            let Some((predictor, rule, left_rows, right_rows)) =
                best_split(columns, categorical, response, weights, &rows)
            else {
                continue;
            };
            let left = nodes.len();
            let right = left + 1;
            nodes.push(Node {
                mean: weighted_mean(&left_rows, response, weights),
                split: None,
            });
            nodes.push(Node {
                mean: weighted_mean(&right_rows, response, weights),
                split: None,
            });
            members.push(left_rows);
            members.push(right_rows);
            nodes[node].split = Some((predictor, rule, left, right));
            next.push(left);
            next.push(right);
            splits += 1;
        }
        level = next;
    }
    Ok(Tree { nodes })
}

type Split = (usize, Rule, Vec<usize>, Vec<usize>);

fn best_split(
    columns: &[Vec<f64>],
    categorical: &[bool],
    response: &[f64],
    weights: &[f64],
    rows: &[usize],
) -> Option<Split> {
    if rows.len() < MIN_PARENT {
        return None;
    }
    let mut best: Option<(f64, usize, Rule)> = None;
    for (predictor, column) in columns.iter().enumerate() {
        let present: Vec<usize> = rows
            .iter()
            .copied()
            .filter(|r| !column[*r].is_nan())
            .collect();
        if present.len() < 2 {
            continue;
        }
        // Order the observations: by value, or by the category's mean response.
        let mut keys: Vec<(f64, usize)> = if categorical[predictor] {
            let mut sums: Vec<(usize, f64, f64)> = Vec::new();
            for &row in &present {
                let code = column[row] as usize;
                match sums.iter_mut().find(|entry| entry.0 == code) {
                    Some(entry) => {
                        entry.1 += weights[row] * response[row];
                        entry.2 += weights[row];
                    }
                    None => sums.push((code, weights[row] * response[row], weights[row])),
                }
            }
            present
                .iter()
                .map(|&row| {
                    let entry = sums.iter().find(|e| e.0 == column[row] as usize).unwrap();
                    (entry.1 / entry.2, row)
                })
                .collect()
        } else {
            present.iter().map(|&row| (column[row], row)).collect()
        };
        keys.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let total_w: f64 = keys.iter().map(|(_, r)| weights[*r]).sum();
        let total_s: f64 = keys.iter().map(|(_, r)| weights[*r] * response[*r]).sum();
        let (mut left_w, mut left_s) = (0.0, 0.0);
        for index in 0..keys.len() - 1 {
            let row = keys[index].1;
            left_w += weights[row];
            left_s += weights[row] * response[row];
            if keys[index].0 == keys[index + 1].0 {
                continue;
            }
            let right_w = total_w - left_w;
            let right_s = total_s - left_s;
            if left_w <= 0.0 || right_w <= 0.0 {
                continue;
            }
            // Reduction in weighted squared error.
            let gain = left_s * left_s / left_w + right_s * right_s / right_w
                - total_s * total_s / total_w;
            if gain > best.as_ref().map_or(1e-12 * total_w.max(1.0), |b| b.0) {
                let rule = if categorical[predictor] {
                    let mut codes: Vec<usize> = keys[..=index]
                        .iter()
                        .map(|(_, r)| column[*r] as usize)
                        .collect();
                    codes.sort_unstable();
                    codes.dedup();
                    Rule::Left(codes)
                } else {
                    Rule::Threshold((keys[index].0 + keys[index + 1].0) / 2.0)
                };
                best = Some((gain, predictor, rule));
            }
        }
    }
    let (_, predictor, rule) = best?;
    let (left, right): (Vec<usize>, Vec<usize>) = rows.iter().partition(|&&row| {
        let value = columns[predictor][row];
        match &rule {
            Rule::Threshold(threshold) => value <= *threshold,
            Rule::Left(codes) => !value.is_nan() && codes.contains(&(value as usize)),
        }
    });
    Some((predictor, rule, left, right))
}

fn weighted_mean(rows: &[usize], response: &[f64], weights: &[f64]) -> f64 {
    let (sum, total) = rows.iter().fold((0.0, 0.0), |(s, t), &row| {
        (s + weights[row] * response[row], t + weights[row])
    });
    if total > 0.0 {
        sum / total
    } else {
        f64::NAN
    }
}
