//! Moments from data, portfolio risk and return, feasibility checks and
//! the bounds of the portfolio set.

use nalgebra::{DMatrix, DVector};
use runmat_value::Value;

use super::frontier::{port_return, port_risk};
use super::normalize::establish;
use super::solver::{Goal, Model, Outcome, Solver};
use super::state::{self, column, empty, row_value, Mat, Port};
use super::{invalid, outputs, warn, Call};
use crate::BuiltinResult;

/// Portfolio weights given as a NumAssets-by-NumPorts matrix.
fn weights(port: &Port, value: Option<&Value>) -> BuiltinResult<Vec<Vec<f64>>> {
    let n = port.n()?;
    let m = value
        .map(|v| state::matrix(v, "pwgt"))
        .transpose()?
        .flatten()
        .ok_or_else(|| invalid("pwgt must be a NumAssets-by-NumPorts matrix"))?;
    let m = if m.rows != n && m.cols == n && m.rows == 1 {
        Mat {
            rows: n,
            cols: 1,
            data: m.data,
        }
    } else {
        m
    };
    if m.rows != n {
        return Err(invalid(format!("pwgt must have {n} rows (one per asset)")));
    }
    Ok((0..m.cols).map(|c| m.col(c).to_vec()).collect())
}

pub(super) async fn estimate_port_risk(call: Call<'_>) -> BuiltinResult<Value> {
    if call.port.asset_covar.is_none() {
        return Err(invalid("AssetCovar is not set"));
    }
    let ports = weights(&call.port, call.args.first())?;
    let risks: Vec<f64> = ports.iter().map(|x| port_risk(&call.port, x)).collect();
    column(&risks)
}

pub(super) async fn estimate_port_return(call: Call<'_>) -> BuiltinResult<Value> {
    Model::require_mean(&call.port)?;
    let ports = weights(&call.port, call.args.first())?;
    let returns: Vec<f64> = ports.iter().map(|x| port_return(&call.port, x)).collect();
    column(&returns)
}

pub(super) async fn estimate_port_moments(call: Call<'_>) -> BuiltinResult<Value> {
    if call.port.asset_covar.is_none() {
        return Err(invalid("AssetCovar is not set"));
    }
    let ports = weights(&call.port, call.args.first())?;
    let risks: Vec<f64> = ports.iter().map(|x| port_risk(&call.port, x)).collect();
    let mut values = vec![column(&risks)?];
    if crate::output_context::requested_output_count().unwrap_or(1) > 1 {
        Model::require_mean(&call.port)?;
        let returns: Vec<f64> = ports.iter().map(|x| port_return(&call.port, x)).collect();
        values.push(column(&returns)?);
    }
    Ok(outputs(values))
}

/// Tolerance for constraint checks (the hidden `defaultTolCon`).
const TOL: f64 = 1e-8;

fn satisfies(port: &Port, x: &[f64]) -> bool {
    let n = x.len();
    let le = |a: f64, b: f64| a <= b + TOL * b.abs().max(1.0);
    let dot = |a: &[f64]| a.iter().zip(x).map(|(p, q)| p * q).sum::<f64>();
    let conditional = port.bound_type.clone().unwrap_or_else(|| vec![false; n]);
    for i in 0..n {
        let lo = port
            .lower_bound
            .as_ref()
            .map_or(f64::NEG_INFINITY, |v| v[i]);
        let hi = port.upper_bound.as_ref().map_or(f64::INFINITY, |v| v[i]);
        let zero = x[i].abs() <= TOL;
        if conditional[i] && zero {
            continue;
        }
        if !(le(lo, x[i]) && le(x[i], hi)) {
            return false;
        }
    }
    let total: f64 = x.iter().sum();
    if port.lower_budget.is_some_and(|b| !le(b, total))
        || port.upper_budget.is_some_and(|b| !le(total, b))
    {
        return false;
    }
    if let (Some(a), Some(b)) = (&port.a_inequality, &port.b_inequality) {
        if (0..a.rows).any(|r| !le(dot(&a.row(r)), b[r])) {
            return false;
        }
    }
    if let (Some(a), Some(b)) = (&port.a_equality, &port.b_equality) {
        if (0..a.rows).any(|r| (dot(&a.row(r)) - b[r]).abs() > TOL * b[r].abs().max(1.0)) {
            return false;
        }
    }
    if let Some(g) = &port.group_matrix {
        for r in 0..g.rows {
            let v = dot(&g.row(r));
            if port.lower_group.as_ref().is_some_and(|l| !le(l[r], v))
                || port.upper_group.as_ref().is_some_and(|u| !le(v, u[r]))
            {
                return false;
            }
        }
    }
    if let (Some(ga), Some(gb)) = (&port.group_a, &port.group_b) {
        for r in 0..ga.rows {
            let (a, b) = (dot(&ga.row(r)), dot(&gb.row(r)));
            if port.lower_ratio.as_ref().is_some_and(|l| !le(b * l[r], a))
                || port.upper_ratio.as_ref().is_some_and(|u| !le(a, b * u[r]))
            {
                return false;
            }
        }
    }
    let x0 = port.init(n);
    let buys: f64 = x.iter().zip(&x0).map(|(a, b)| (a - b).max(0.0)).sum();
    let sells: f64 = x.iter().zip(&x0).map(|(a, b)| (b - a).max(0.0)).sum();
    if port.turnover.is_some_and(|t| !le(0.5 * (buys + sells), t))
        || port.buy_turnover.is_some_and(|t| !le(buys, t))
        || port.sell_turnover.is_some_and(|t| !le(sells, t))
    {
        return false;
    }
    if let (Some(te), Some(c)) = (port.tracking_error, &port.asset_covar) {
        let center = port.tracking_port.clone().unwrap_or_else(|| vec![0.0; n]);
        let d: Vec<f64> = x.iter().zip(&center).map(|(a, b)| a - b).collect();
        let mut v = 0.0;
        for i in 0..n {
            for j in 0..n {
                v += d[i] * c.at(i, j) * d[j];
            }
        }
        if !le(v.max(0.0).sqrt(), te) {
            return false;
        }
    }
    let held = x.iter().filter(|v| v.abs() > TOL).count() as f64;
    if port.min_num_assets.is_some_and(|m| held < m)
        || port.max_num_assets.is_some_and(|m| held > m)
    {
        return false;
    }
    if let (Some(theta), Some(beta)) = (&port.cond_threshold, port.cond_upper_budget) {
        let sum: f64 = x
            .iter()
            .zip(theta)
            .filter(|(v, t)| **v >= **t)
            .map(|(v, _)| *v)
            .sum();
        if !le(sum, beta) {
            return false;
        }
    }
    true
}

/// `status = checkFeasibility(obj, pwgt)`: a logical row, one per portfolio.
pub(super) async fn check_feasibility(call: Call<'_>) -> BuiltinResult<Value> {
    let ports = weights(&call.port, call.args.first())?;
    let flags: Vec<f64> = ports
        .iter()
        .map(|x| f64::from(u8::from(satisfies(&call.port, x))))
        .collect();
    let row = row_value(&flags)?;
    super::call(call.runtime, "logical", &[row]).await
}

/// `[glb, gub, isbounded] = estimateBounds(obj, obtainExactBounds)`.
pub(super) async fn estimate_bounds(call: Call<'_>) -> BuiltinResult<Value> {
    let exact = match call.args.first() {
        None => true,
        Some(v) => state::scalar(v, "obtainExactBounds")?.is_none_or(|v| v != 0.0),
    };
    let n = call.port.n()?;
    let base = Model::build(&call.port, true)?;
    let s = Solver {
        runtime: call.runtime,
        port: &call.port,
    };
    let mut glb = vec![f64::NEG_INFINITY; n];
    let mut gub = vec![f64::INFINITY; n];
    let mut empty_set = super::solver::budget_excludes_bounds(&call.port, n);
    'assets: for i in 0..n {
        if empty_set {
            break;
        }
        for (sign, slot) in [(-1.0, 0), (1.0, 1)] {
            let known = if slot == 0 { base.lb[i] } else { base.ub[i] };
            if !exact && known.is_finite() {
                if slot == 0 {
                    glb[i] = known
                } else {
                    gub[i] = known
                }
                continue;
            }
            let mut model = base.clone();
            model.ret = vec![0.0; model.nv];
            model.ret[i] = sign;
            model.ret0 = 0.0;
            match s
                .relaxation(&model, Goal::MaxReturn, &model.lb, &model.ub)
                .await
            {
                Ok(Outcome::Solved(z, _)) => {
                    let v = if z[i].abs() < 1e-10 { 0.0 } else { z[i] };
                    if slot == 0 {
                        glb[i] = v
                    } else {
                        gub[i] = v
                    }
                }
                Ok(Outcome::Infeasible) => {
                    empty_set = true;
                    break 'assets;
                }
                Err(e) if e.identifier() == Some("RunMat:Portfolio:UnboundedSet") => {}
                Err(e) => return Err(e),
            }
        }
    }
    if empty_set {
        let nan = vec![f64::NAN; n];
        return Ok(outputs(vec![column(&nan)?, column(&nan)?, empty()]));
    }
    let bounded = glb.iter().chain(&gub).all(|v| v.is_finite());
    Ok(outputs(vec![
        column(&glb)?,
        column(&gub)?,
        Value::Bool(bounded),
    ]))
}

/// `estimateAssetMoments(obj, AssetReturns, Name, Value)`.
pub(super) async fn estimate_asset_moments(mut call: Call<'_>) -> BuiltinResult<Value> {
    let Some(data) = call.args.first().cloned() else {
        return Err(invalid("estimateAssetMoments requires AssetReturns"));
    };
    let mut prices = false;
    let mut missing = false;
    let mut get_list = false;
    let mut probabilities = None;
    let rest = call.args[1..].to_vec();
    if !rest.len().is_multiple_of(2) {
        return Err(invalid("name-value arguments must come in pairs"));
    }
    for pair in rest.chunks(2) {
        let name = state::text(&pair[0])?
            .unwrap_or_default()
            .to_ascii_lowercase();
        let flag = |v: &Value| -> BuiltinResult<bool> {
            Ok(state::scalar(v, &name)?.is_some_and(|v| v != 0.0))
        };
        match name.as_str() {
            "dataformat" => {
                prices = match state::text(&pair[1])?
                    .unwrap_or_default()
                    .to_ascii_lowercase()
                    .as_str()
                {
                    "returns" => false,
                    "prices" => true,
                    other => {
                        return Err(invalid(format!(
                            "DataFormat must be \"Returns\" or \"Prices\", not \"{other}\""
                        )))
                    }
                }
            }
            "missingdata" => missing = flag(&pair[1])?,
            "getassetlist" => get_list = flag(&pair[1])?,
            "probabilities" => probabilities = state::vector(&pair[1], "Probabilities")?,
            _ => return Err(invalid(format!("unknown name-value argument '{name}'"))),
        }
    }
    let runtime = call.runtime;
    let class = state::text(&super::call(runtime, "class", std::slice::from_ref(&data)).await?)?
        .unwrap_or_default();
    let (matrix_value, names) = match class.as_str() {
        "table" | "timetable" => {
            let table = if class == "timetable" {
                super::call(
                    runtime,
                    "timetable2table",
                    &[
                        data.clone(),
                        state::char_value("ConvertRowTimes"),
                        Value::Bool(false),
                    ],
                )
                .await?
            } else {
                data.clone()
            };
            let Value::Object(object) = &table else {
                return Err(invalid("AssetReturns table could not be read"));
            };
            let names = crate::builtins::table::table_variable_names_from_object(object)?;
            (
                super::call(runtime, "table2array", std::slice::from_ref(&table)).await?,
                Some(names),
            )
        }
        _ => (data.clone(), None),
    };
    let x = state::numeric_with_missing(&matrix_value, "AssetReturns")
        .map_err(|_| invalid("AssetReturns must be a numeric matrix, table or timetable"))?;
    let x = x.ok_or_else(|| invalid("AssetReturns must not be empty"))?;
    // NaN is allowed in data; state::matrix rejects it, so read raw.
    let mut x = raw_matrix(&matrix_value).unwrap_or(x);
    if prices {
        if x.rows < 2 {
            return Err(invalid("price data needs at least two observations"));
        }
        let mut r = Mat::zeros(x.rows - 1, x.cols);
        for c in 0..x.cols {
            for t in 1..x.rows {
                r.set(t - 1, c, x.at(t, c) / x.at(t - 1, c) - 1.0);
            }
        }
        x = r;
    }
    let n = x.cols;
    if let Some(p) = &probabilities {
        if p.len() != x.rows {
            return Err(invalid(format!(
                "Probabilities must have {} elements",
                x.rows
            )));
        }
        if p.iter().any(|v| *v < 0.0) || (p.iter().sum::<f64>() - 1.0).abs() > 1e-8 {
            return Err(invalid("Probabilities must be nonnegative and sum to 1"));
        }
        if missing {
            warn(
                "RunMat:Portfolio:ProbabilitiesIgnoreMissing",
                "MissingData is not supported with Probabilities; rows with missing values are ignored",
            )?;
            missing = false;
        }
    }
    let (mean, covar) = if missing {
        ecm(&x)?
    } else {
        let keep: Vec<usize> = (0..x.rows)
            .filter(|&t| (0..n).all(|c| !x.at(t, c).is_nan()))
            .collect();
        if keep.is_empty() {
            return Err(invalid("AssetReturns has no complete observations"));
        }
        let weights: Vec<f64> = match &probabilities {
            Some(p) => {
                let total: f64 = keep.iter().map(|&t| p[t]).sum();
                keep.iter().map(|&t| p[t] / total).collect()
            }
            None => vec![1.0 / keep.len() as f64; keep.len()],
        };
        let mut mean = vec![0.0; n];
        for (k, &t) in keep.iter().enumerate() {
            for c in 0..n {
                mean[c] += weights[k] * x.at(t, c);
            }
        }
        let denom = if probabilities.is_some() {
            1.0
        } else {
            let m = keep.len() as f64;
            if m > 1.0 {
                (m - 1.0) / m
            } else {
                1.0
            }
        };
        let mut covar = Mat::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                let mut v = 0.0;
                for (k, &t) in keep.iter().enumerate() {
                    v += weights[k] * (x.at(t, i) - mean[i]) * (x.at(t, j) - mean[j]);
                }
                covar.set(i, j, v / denom);
            }
        }
        (mean, covar)
    };
    if call.port.num_assets.is_some_and(|known| known != n) {
        return Err(invalid(format!(
            "AssetReturns has {n} assets but the portfolio has {}",
            call.port.num_assets.unwrap_or(0)
        )));
    }
    call.port.asset_mean = Some(mean);
    call.port.asset_covar = Some(covar);
    if get_list {
        call.port.asset_list = Some(match names {
            Some(names) => names,
            None => (1..=n)
                .map(|i| format!("{}{i}", call.port.default_asset_prefix))
                .collect(),
        });
    }
    establish(&mut call.port, Some(n))?;
    call.port.build(runtime).await
}

/// Real data that may contain NaN for missing values.
fn raw_matrix(value: &Value) -> Option<Mat> {
    let t = crate::builtins::common::tensor::value_to_tensor(value).ok()?;
    let shape = t.shape().to_vec();
    if shape.len() > 2 {
        return None;
    }
    Some(Mat {
        rows: shape.first().copied().unwrap_or(1),
        cols: shape.get(1).copied().unwrap_or(1),
        data: t.as_f64_slice()?.to_vec(),
    })
}

/// Expectation conditional maximization for the mean and (maximum
/// likelihood) covariance of normal data with missing values.
fn ecm(x: &Mat) -> BuiltinResult<(Vec<f64>, Mat)> {
    let n = x.cols;
    let rows: Vec<usize> = (0..x.rows)
        .filter(|&t| (0..n).any(|c| !x.at(t, c).is_nan()))
        .collect();
    if rows.is_empty() {
        return Err(invalid("AssetReturns has no observations"));
    }
    // Start from the available-case means and variances.
    let mut mean = DVector::zeros(n);
    let mut covar = DMatrix::zeros(n, n);
    for c in 0..n {
        let values: Vec<f64> = rows
            .iter()
            .map(|&t| x.at(t, c))
            .filter(|v| !v.is_nan())
            .collect();
        if values.is_empty() {
            return Err(invalid("every asset needs at least one observation"));
        }
        let m = values.iter().sum::<f64>() / values.len() as f64;
        mean[c] = m;
        covar[(c, c)] = values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / values.len() as f64;
        if covar[(c, c)] <= 0.0 {
            covar[(c, c)] = 1e-12;
        }
    }
    let count = rows.len() as f64;
    for _ in 0..1000 {
        let mut sum = DVector::zeros(n);
        let mut second = DMatrix::zeros(n, n);
        for &t in &rows {
            let observed: Vec<usize> = (0..n).filter(|&c| !x.at(t, c).is_nan()).collect();
            let hidden: Vec<usize> = (0..n).filter(|&c| x.at(t, c).is_nan()).collect();
            let mut filled = DVector::zeros(n);
            for &c in &observed {
                filled[c] = x.at(t, c);
            }
            let mut extra = DMatrix::zeros(n, n);
            if !hidden.is_empty() {
                let soo = DMatrix::from_fn(observed.len(), observed.len(), |a, b| {
                    covar[(observed[a], observed[b])]
                });
                let smo = DMatrix::from_fn(hidden.len(), observed.len(), |a, b| {
                    covar[(hidden[a], observed[b])]
                });
                let smm = DMatrix::from_fn(hidden.len(), hidden.len(), |a, b| {
                    covar[(hidden[a], hidden[b])]
                });
                let gain = if observed.is_empty() {
                    DMatrix::zeros(hidden.len(), 0)
                } else {
                    let inv = soo
                        .clone()
                        .pseudo_inverse(1e-12)
                        .map_err(|e| invalid(format!("ECM step failed: {e}")))?;
                    &smo * inv
                };
                let deviation = DVector::from_fn(observed.len(), |a, _| {
                    x.at(t, observed[a]) - mean[observed[a]]
                });
                let conditional = if observed.is_empty() {
                    DVector::zeros(hidden.len())
                } else {
                    &gain * deviation
                };
                for (a, &h) in hidden.iter().enumerate() {
                    filled[h] = mean[h] + conditional[a];
                }
                let residual = if observed.is_empty() {
                    smm.clone()
                } else {
                    &smm - &gain * smo.transpose()
                };
                for (a, &ha) in hidden.iter().enumerate() {
                    for (b, &hb) in hidden.iter().enumerate() {
                        extra[(ha, hb)] = residual[(a, b)];
                    }
                }
            }
            sum += &filled;
            second += &filled * filled.transpose() + extra;
        }
        let new_mean = &sum / count;
        let new_covar = &second / count - &new_mean * new_mean.transpose();
        let change = (&new_mean - &mean).norm() + (&new_covar - &covar).norm();
        mean = new_mean;
        covar = (&new_covar + new_covar.transpose()) * 0.5;
        if change < 1e-10 {
            break;
        }
    }
    let mut out = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            out.set(i, j, covar[(i, j)]);
        }
    }
    Ok((mean.iter().copied().collect(), out))
}
