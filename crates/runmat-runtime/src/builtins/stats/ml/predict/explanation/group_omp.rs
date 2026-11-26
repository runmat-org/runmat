//! Weighted group orthogonal matching pursuit (Lozano et al., Figure 1).
//!
//! The input columns are a disjoint partition in original predictor order.
//! A group may contain several encoded columns. The returned ranks refer to
//! original groups, independent of how many numerical directions survive.

use super::predictors::scan_with_budget;
use super::{check, invalid, CapturedHostAllocation, RuntimeContext, RuntimeError};
use crate::execution::CpuCooperationBudget;

pub(super) fn admit_work(
    rows: usize,
    columns: usize,
    max_groups: usize,
) -> Result<(), RuntimeError> {
    let cells = rows.checked_mul(columns);
    let terms = columns
        .checked_mul(2)
        .and_then(|width| width.checked_add(8))
        .and_then(|width| cells?.checked_mul(width));
    if rows == 0
        || columns == 0
        || max_groups == 0
        || cells.is_none_or(|cells| cells > 2_000_000)
        || terms.is_none_or(|terms| terms > 100_000_000)
    {
        return Err(invalid(
            "group OMP design or predictor count is outside the admitted range",
        ));
    }
    Ok(())
}

pub(in crate::builtins::stats::ml) async fn select(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    groups: &[usize],
    weights: &[f64],
    max_groups: usize,
    mut sample: impl FnMut(usize, usize) -> Result<f64, RuntimeError>,
    response: impl FnMut(usize) -> Result<f64, RuntimeError>,
) -> Result<Vec<usize>, RuntimeError> {
    let columns = groups.iter().try_fold(0usize, |total, width| {
        if *width == 0 {
            None
        } else {
            total.checked_add(*width)
        }
    });
    let columns =
        columns.ok_or_else(|| invalid("group OMP requires a nonempty column partition"))?;
    let rows = weights.len();
    admit_work(rows, columns, max_groups)?;
    let mut work = Work {
        runtime,
        allocation,
        cooperation: runtime.cpu_cooperation(),
    };
    let mut maximum = 0.0_f64;
    work.scan(rows, |row| {
        let weight = weights[row];
        if !weight.is_finite() || weight < 0.0 {
            return Err(invalid("group OMP requires finite nonnegative weights"));
        }
        maximum = maximum.max(weight);
        Ok(())
    })
    .await?;
    if maximum == 0.0 {
        return Err(invalid("group OMP has no positively weighted observations"));
    }
    let mut roots = reserved(rows)?;
    let mut total = 0.0;
    let mut positive_rows = 0;
    let maximum_root = maximum.sqrt();
    work.scan(rows, |row| {
        // Take square roots first so an extreme weight ratio need not be
        // representable before whitening the observations.
        let root = weights[row].sqrt() / maximum_root;
        total += root * root;
        if root > 0.0 {
            positive_rows += 1;
        }
        roots.push(root);
        Ok(())
    })
    .await?;

    let response = work.centered(&roots, total, response).await?;
    let response_norm = work.norm(&response).await?;
    if response_norm == 0.0 {
        return Ok(Vec::new());
    }
    // Internal binary64 rank/stopping floor, not the public BetaTolerance.
    let tolerance = 8.0 * f64::EPSILON * (rows.max(columns) as f64);
    let max_rank = positive_rows - 1; // One direction belongs to the intercept.
    let mut subspaces = reserved(groups.len())?;
    let mut column = 0;
    for &width in groups {
        let group_rank = width.min(max_rank);
        let mut directions = reserved(group_rank)?;
        for _ in 0..width {
            let mut vector = work
                .centered(&roots, total, |row| sample(row, column))
                .await?;
            column += 1;
            // Normalize each feature before rank detection; changing the
            // units of one predictor cannot erase that direction.
            if work.normalize(&mut vector, 0.0).await? {
                work.append_direction(&mut directions, vector, tolerance, group_rank)
                    .await?;
            }
        }
        subspaces.push(directions);
    }
    drop(roots);

    let limit = max_groups.min(groups.len());
    let mut visited = reserved(groups.len())?;
    visited.resize(groups.len(), false);
    let mut ranked = reserved(limit)?;
    let total_rank = columns.min(max_rank);
    let mut selected_basis = reserved(total_rank)?;
    let mut residual = reserved(rows)?;
    residual.extend_from_slice(&response);
    let floor = tolerance * response_norm;
    while ranked.len() < limit && selected_basis.len() < total_rank {
        let mut best = None;
        let mut best_score = floor;
        for (index, basis) in subspaces.iter().enumerate() {
            if visited[index] {
                continue;
            }
            let mut score = 0.0_f64;
            for direction in basis {
                score = score.hypot(work.dot(direction, &residual).await?);
            }
            // Strict comparison makes exact score ties retain the earlier
            // predictor, independent of basis rank and encoded width.
            if score > best_score {
                best = Some(index);
                best_score = score;
            }
        }
        let Some(index) = best else { break };
        visited[index] = true;
        let old_rank = selected_basis.len();
        for direction in &subspaces[index] {
            let mut vector = reserved(rows)?;
            vector.extend_from_slice(direction);
            work.append_direction(&mut selected_basis, vector, tolerance, total_rank)
                .await?;
        }
        if selected_basis.len() != old_rank {
            ranked.push(index);
            // Refit jointly by projecting the original centered response
            // onto the span of every accepted group, not just the latest.
            residual.copy_from_slice(&response);
            work.reject_components(&mut residual, &selected_basis)
                .await?;
        }
    }
    check(runtime, allocation)?;
    Ok(ranked)
}

fn reserved<T>(len: usize) -> Result<Vec<T>, RuntimeError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(len)
        .map_err(|_| invalid("unable to allocate group OMP workspace"))?;
    Ok(result)
}

struct Work<'a> {
    runtime: &'a RuntimeContext,
    allocation: &'a CapturedHostAllocation,
    cooperation: CpuCooperationBudget,
}

impl Work<'_> {
    async fn scan(
        &mut self,
        len: usize,
        read: impl FnMut(usize) -> Result<(), RuntimeError>,
    ) -> Result<(), RuntimeError> {
        scan_with_budget(
            self.runtime,
            self.allocation,
            &mut self.cooperation,
            len,
            read,
        )
        .await
    }

    // Subtract the weighted mean and multiply by sqrt(weight) to eliminate
    // the unconstrained intercept. Scale first so ±MAX cannot overflow.
    async fn centered(
        &mut self,
        roots: &[f64],
        total: f64,
        mut read: impl FnMut(usize) -> Result<f64, RuntimeError>,
    ) -> Result<Vec<f64>, RuntimeError> {
        let rows = roots.len();
        let mut values = reserved(rows)?;
        let mut scale = 0.0_f64;
        let mut first = None;
        let mut varies = false;
        self.scan(rows, |row| {
            let value = read(row)?;
            if !value.is_finite() {
                return Err(invalid("group OMP inputs must be finite"));
            }
            if roots[row] > 0.0 {
                scale = scale.max(value.abs());
                varies |= *first.get_or_insert(value) != value;
                values.push(value);
            } else {
                values.push(0.0);
            }
            Ok(())
        })
        .await?;
        if !varies {
            values.fill(0.0);
            return Ok(values);
        }
        let mut mean = 0.0;
        self.scan(rows, |row| {
            values[row] /= scale;
            mean += (values[row] * roots[row]) * roots[row];
            Ok(())
        })
        .await?;
        mean /= total;
        self.scan(rows, |row| {
            values[row] = (values[row] - mean) * roots[row];
            Ok(())
        })
        .await?;
        Ok(values)
    }

    async fn dot(&mut self, left: &[f64], right: &[f64]) -> Result<f64, RuntimeError> {
        let mut result = 0.0;
        self.scan(left.len(), |row| {
            result = left[row].mul_add(right[row], result);
            Ok(())
        })
        .await?;
        Ok(result)
    }

    async fn norm(&mut self, values: &[f64]) -> Result<f64, RuntimeError> {
        let mut result = 0.0_f64;
        self.scan(values.len(), |row| {
            result = result.hypot(values[row]);
            Ok(())
        })
        .await?;
        Ok(result)
    }

    async fn normalize(&mut self, values: &mut [f64], floor: f64) -> Result<bool, RuntimeError> {
        let norm = self.norm(values).await?;
        if norm <= floor {
            return Ok(false);
        }
        self.scan(values.len(), |row| {
            values[row] /= norm;
            Ok(())
        })
        .await?;
        Ok(true)
    }

    async fn reject_components(
        &mut self,
        values: &mut [f64],
        basis: &[Vec<f64>],
    ) -> Result<(), RuntimeError> {
        for _ in 0..2 {
            for direction in basis {
                let dot = self.dot(direction, values).await?;
                self.scan(values.len(), |row| {
                    values[row] = (-dot).mul_add(direction[row], values[row]);
                    Ok(())
                })
                .await?;
            }
        }
        Ok(())
    }

    async fn append_direction(
        &mut self,
        basis: &mut Vec<Vec<f64>>,
        mut vector: Vec<f64>,
        floor: f64,
        max_rank: usize,
    ) -> Result<bool, RuntimeError> {
        self.reject_components(&mut vector, basis).await?;
        if !self.normalize(&mut vector, floor).await? {
            return Ok(false);
        }
        if basis.len() == max_rank {
            return Err(invalid("group OMP exceeded the admitted numerical rank"));
        }
        basis.push(vector);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_selection_preserves_original_ids_and_refits_the_joint_span() {
        let runtime = crate::user_functions::test_support::exact_fixture_runtime();
        let allocation = super::super::capture(&runtime).unwrap();
        let run = |groups: &[usize],
                   columns: &[[f64; 4]],
                   response: &[f64; 4],
                   weights: &[f64],
                   limit| {
            futures::executor::block_on(select(
                &runtime,
                &allocation,
                groups,
                weights,
                limit,
                |row, col| Ok(columns[col][row]),
                |row| Ok(response[row]),
            ))
        };
        let a = [1.0, 1.0, -1.0, -1.0];
        let b = [1.0, -1.0, 1.0, -1.0];
        let c = [1.0, -1.0, -1.0, 1.0];
        let response = std::array::from_fn(|i| 3.0 * a[i] + 3.0 * b[i] + 4.0 * c[i]);
        let columns = [c, a, b, b, c, [1.0; 4]];
        // The two-column group explains more than any single column.
        // The duplicate of c ties but cannot displace its original ID.
        assert_eq!(
            run(&[1, 2, 1, 1, 1], &columns, &response, &[1.0; 4], 1).unwrap(),
            [1]
        );
        assert_eq!(
            run(&[1, 2, 1, 1, 1], &columns, &response, &[1.0; 4], 5).unwrap(),
            [1, 0]
        );

        let correlated = std::array::from_fn(|i| a[i] + b[i]);
        let response = std::array::from_fn(|i| 4.0 * a[i] + b[i]);
        // Refit in the joint span after the second group. Removing only its
        // projection of the original response would leave a spurious score
        // on the duplicate of the first column.
        assert_eq!(
            run(&[1, 1, 1], &[a, correlated, a], &response, &[1.0; 4], 3).unwrap(),
            [0, 1]
        );

        // The response is constant on the supported rows even though it
        // differs on zero-weight rows.
        assert!(
            run(&[1], &[b], &[4.0, 4.0, 9.0, -9.0], &[1.0, 1.0, 0.0, 0.0], 1)
                .unwrap()
                .is_empty()
        );
        assert!(run(&[1], &[b], &response, &[0.0; 4], 1).is_err());
    }
}
