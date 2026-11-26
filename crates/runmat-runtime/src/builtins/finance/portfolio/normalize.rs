//! Constructor name-value pairs and the shared consistency step: the asset
//! count, scalar expansion and validation that every edit runs.

use runmat_value::Value;

use super::state::{self, Mat, Port};
use super::{invalid, warn};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// Property names the constructor accepts, with their documented
/// shortcuts. `budget` sets both budget limits.
fn property_for(name: &str) -> Option<&'static str> {
    let lower = name.to_ascii_lowercase();
    let shortcut = match lower.as_str() {
        "n" | "num" => Some("NumAssets"),
        "mean" => Some("AssetMean"),
        "covar" => Some("AssetCovar"),
        "rfr" => Some("RiskFreeRate"),
        "lb" => Some("LowerBound"),
        "ub" => Some("UpperBound"),
        "ae" => Some("AEquality"),
        "be" => Some("bEquality"),
        "ai" => Some("AInequality"),
        "bi" => Some("bInequality"),
        "assetnames" | "assets" => Some("AssetList"),
        "group" => Some("GroupMatrix"),
        "budget" => Some("budget"),
        _ => None,
    };
    shortcut.or_else(|| {
        state::DISPLAYED
            .iter()
            .chain(state::HIDDEN.iter())
            .find(|p| p.eq_ignore_ascii_case(name))
            .copied()
    })
}

pub(super) async fn apply_name_value(
    runtime: &RuntimeContext,
    port: &mut Port,
    args: &[Value],
) -> BuiltinResult<()> {
    if !args.len().is_multiple_of(2) {
        return Err(invalid("expected property name-value pairs"));
    }
    let mut count = None;
    for pair in args.chunks(2) {
        let name = state::text(&pair[0])?.ok_or_else(|| invalid("property names must be text"))?;
        let property =
            property_for(&name).ok_or_else(|| invalid(format!("unknown property '{name}'")))?;
        let value = &pair[1];
        if property == "NumAssets" {
            count = state::scalar(value, "NumAssets")?.map(|v| v as usize);
            continue;
        }
        assign(runtime, port, property, value).await?;
    }
    establish(port, count)
}

/// Store one property from a value (constructor and the setters).
pub(super) async fn assign(
    runtime: &RuntimeContext,
    port: &mut Port,
    property: &str,
    value: &Value,
) -> BuiltinResult<()> {
    let v = |label| state::vector(value, label);
    let s = |label| state::scalar(value, label);
    let m = |label| state::matrix(value, label);
    match property {
        "Name" => {
            if !state::is_empty(value) {
                state::text(value)?;
            }
            port.name = Some(value.clone()).filter(|v| !state::is_empty(v));
        }
        "AssetList" => port.asset_list = state::texts(runtime, value).await?,
        "InitPort" => port.init_port = v("InitPort")?,
        "AssetMean" => port.asset_mean = v("AssetMean")?,
        "AssetCovar" => port.asset_covar = m("AssetCovar")?,
        "RiskFreeRate" => port.risk_free_rate = s("RiskFreeRate")?,
        "BuyCost" => port.buy_cost = v("BuyCost")?,
        "SellCost" => port.sell_cost = v("SellCost")?,
        "AInequality" => port.a_inequality = m("AInequality")?,
        "bInequality" => port.b_inequality = v("bInequality")?,
        "AEquality" => port.a_equality = m("AEquality")?,
        "bEquality" => port.b_equality = v("bEquality")?,
        "LowerBound" => port.lower_bound = v("LowerBound")?,
        "UpperBound" => port.upper_bound = v("UpperBound")?,
        "LowerBudget" => port.lower_budget = s("LowerBudget")?,
        "UpperBudget" => port.upper_budget = s("UpperBudget")?,
        "budget" => {
            port.lower_budget = s("budget")?;
            port.upper_budget = port.lower_budget;
        }
        "GroupMatrix" => port.group_matrix = m("GroupMatrix")?,
        "LowerGroup" => port.lower_group = v("LowerGroup")?,
        "UpperGroup" => port.upper_group = v("UpperGroup")?,
        "GroupA" => port.group_a = m("GroupA")?,
        "GroupB" => port.group_b = m("GroupB")?,
        "LowerRatio" => port.lower_ratio = v("LowerRatio")?,
        "UpperRatio" => port.upper_ratio = v("UpperRatio")?,
        "TrackingError" => port.tracking_error = s("TrackingError")?,
        "TrackingPort" => port.tracking_port = v("TrackingPort")?,
        "Turnover" => port.turnover = s("Turnover")?,
        "BuyTurnover" => port.buy_turnover = s("BuyTurnover")?,
        "SellTurnover" => port.sell_turnover = s("SellTurnover")?,
        "MinNumAssets" => port.min_num_assets = s("MinNumAssets")?,
        "MaxNumAssets" => port.max_num_assets = s("MaxNumAssets")?,
        "ConditionalBudgetThreshold" => port.cond_threshold = v("ConditionalBudgetThreshold")?,
        "ConditionalUpperBudget" => port.cond_upper_budget = s("ConditionalUpperBudget")?,
        "BoundType" => {
            port.bound_type = match state::texts(runtime, value).await? {
                None => None,
                Some(labels) => Some(
                    labels
                        .iter()
                        .map(|l| state::parse_bound_type(l))
                        .collect::<BuiltinResult<_>>()?,
                ),
            }
        }
        "solverType" => port.solver_type = state::text(value)?.unwrap_or_default(),
        "solverOptions" => port.solver_options = value.clone(),
        "solverTypeMINLP" => port.solver_type_minlp = state::text(value)?.unwrap_or_default(),
        "solverOptionsMINLP" => port.solver_options_minlp = value.clone(),
        "defaultforAssetList" => {
            port.default_asset_prefix = state::text(value)?.unwrap_or_else(|| "Asset".into())
        }
        "uppercaseAssetList" => {
            port.uppercase_asset_list =
                state::scalar(value, "uppercaseAssetList")?.is_some_and(|v| v != 0.0)
        }
        other => return Err(invalid(format!("unknown property '{other}'"))),
    }
    Ok(())
}

/// Establish NumAssets from the properties (or `requested`), expand scalar
/// properties to the asset count and validate every dimension.
pub(super) fn establish(port: &mut Port, requested: Option<usize>) -> BuiltinResult<()> {
    if let Some(n) = requested {
        if n == 0 {
            return Err(invalid("NumAssets must be a positive integer"));
        }
        if port.num_assets.is_some_and(|known| known != n) {
            return Err(invalid(format!(
                "cannot change NumAssets from {} to {n}",
                port.num_assets.unwrap_or(0)
            )));
        }
    }
    let mut extent: Option<(usize, &'static str)> = port.num_assets.map(|n| (n, "NumAssets"));
    if extent.is_none() {
        extent = requested.map(|n| (n, "NumAssets"));
    }
    let mut note = |count: usize, label: &'static str| -> BuiltinResult<()> {
        match extent {
            Some((known, from)) if known != count => Err(invalid(format!(
                "{label} has {count} assets but {from} has {known}"
            ))),
            Some(_) => Ok(()),
            None => {
                extent = Some((count, label));
                Ok(())
            }
        }
    };
    let vectors: [(&Option<Vec<f64>>, &'static str); 8] = [
        (&port.asset_mean, "AssetMean"),
        (&port.init_port, "InitPort"),
        (&port.lower_bound, "LowerBound"),
        (&port.upper_bound, "UpperBound"),
        (&port.buy_cost, "BuyCost"),
        (&port.sell_cost, "SellCost"),
        (&port.tracking_port, "TrackingPort"),
        (&port.cond_threshold, "ConditionalBudgetThreshold"),
    ];
    let mut scalar_set = false;
    for (value, label) in vectors {
        if let Some(v) = value {
            if v.len() > 1 {
                note(v.len(), label)?;
            } else {
                scalar_set = true;
            }
        }
    }
    if let Some(c) = &port.asset_covar {
        if c.rows > 1 || c.cols > 1 {
            note(c.rows.max(c.cols), "AssetCovar")?;
        } else {
            scalar_set = true;
        }
    }
    for (matrix, label) in [
        (&port.a_inequality, "AInequality"),
        (&port.a_equality, "AEquality"),
        (&port.group_matrix, "GroupMatrix"),
        (&port.group_a, "GroupA"),
        (&port.group_b, "GroupB"),
    ] {
        if let Some(m) = matrix {
            note(m.cols, label)?;
        }
    }
    if let Some(list) = &port.asset_list {
        if list.len() > 1 {
            note(list.len(), "AssetList")?;
        } else {
            scalar_set = true;
        }
    }
    if let Some(types) = &port.bound_type {
        if types.len() > 1 {
            note(types.len(), "BoundType")?;
        }
    }
    let n = match extent {
        Some((n, _)) => n,
        None if scalar_set || port.bound_type.is_some() => 1,
        None => {
            validate_scalars(port)?;
            return Ok(());
        }
    };
    port.num_assets = Some(n);
    let expand = |v: &mut Option<Vec<f64>>| {
        if let Some(values) = v {
            if values.len() == 1 && n > 1 {
                *values = vec![values[0]; n];
            }
        }
    };
    for v in [
        &mut port.asset_mean,
        &mut port.init_port,
        &mut port.lower_bound,
        &mut port.upper_bound,
        &mut port.buy_cost,
        &mut port.sell_cost,
        &mut port.tracking_port,
        &mut port.cond_threshold,
    ] {
        expand(v);
    }
    if let Some(types) = &mut port.bound_type {
        if types.len() == 1 && n > 1 {
            *types = vec![types[0]; n];
        }
    }
    if let Some(list) = &port.asset_list {
        if list.len() != n {
            return Err(invalid(format!(
                "AssetList has {} names but the portfolio has {n} assets",
                list.len()
            )));
        }
        if port.uppercase_asset_list {
            port.asset_list = Some(list.iter().map(|s| s.to_uppercase()).collect());
        }
    }
    // A scalar covariance is a common variance; a vector is the diagonal.
    if let Some(c) = &port.asset_covar {
        let covar = if c.rows * c.cols == 1 {
            diagonal(&vec![c.data[0]; n])
        } else if (c.rows == 1 || c.cols == 1) && c.data.len() == n {
            diagonal(&c.data)
        } else if c.rows == n && c.cols == n {
            let mut sym = c.clone();
            for i in 0..n {
                for j in 0..n {
                    let (a, b) = (c.at(i, j), c.at(j, i));
                    let scale = a.abs().max(b.abs()).max(1e-300);
                    if (a - b).abs() > 1e-8 * scale.max(1.0) {
                        return Err(invalid("AssetCovar must be a symmetric matrix"));
                    }
                    sym.set(i, j, 0.5 * (a + b));
                }
            }
            sym
        } else {
            return Err(invalid(format!("AssetCovar must be {n}-by-{n}")));
        };
        if covar.data.iter().any(|v| !v.is_finite()) {
            return Err(invalid("AssetCovar must be finite"));
        }
        let largest = covar.data.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
        if super::solver::min_eigenvalue(&covar) < -1e-10 * largest.max(1.0) {
            return Err(invalid(
                "AssetCovar must be positive semidefinite; use nearcorr or a shrinkage estimate to repair it",
            ));
        }
        port.asset_covar = Some(covar);
    }
    // Mis-ordered bounds are swapped.
    if let (Some(lb), Some(ub)) = (&mut port.lower_bound, &mut port.upper_bound) {
        for i in 0..n {
            if lb[i] > ub[i] {
                std::mem::swap(&mut lb[i], &mut ub[i]);
            }
        }
    }
    for (value, label) in [
        (&port.asset_mean, "AssetMean"),
        (&port.init_port, "InitPort"),
        (&port.tracking_port, "TrackingPort"),
        (&port.buy_cost, "BuyCost"),
        (&port.sell_cost, "SellCost"),
    ] {
        if value
            .as_ref()
            .is_some_and(|v| v.iter().any(|x| !x.is_finite()))
        {
            return Err(invalid(format!("{label} must be finite")));
        }
    }
    if port
        .cond_threshold
        .as_ref()
        .is_some_and(|v| v.contains(&f64::NEG_INFINITY))
    {
        return Err(invalid("ConditionalBudgetThreshold cannot be -Inf"));
    }
    if port.has_bounds_conditional()
        && port.lower_bound.as_ref().is_some_and(|lb| {
            lb.iter()
                .zip(port.bound_type.as_ref().unwrap())
                .any(|(l, c)| *c && *l < 0.0)
        })
    {
        return Err(invalid("conditional bounds cannot be negative"));
    }
    pair_rows(
        &port.a_inequality,
        &port.b_inequality,
        "AInequality",
        "bInequality",
    )?;
    pair_rows(&port.a_equality, &port.b_equality, "AEquality", "bEquality")?;
    expand_rows(&port.group_matrix, &mut port.lower_group, "LowerGroup")?;
    expand_rows(&port.group_matrix, &mut port.upper_group, "UpperGroup")?;
    if let (Some(a), Some(b)) = (&port.group_a, &port.group_b) {
        if a.rows != b.rows {
            return Err(invalid(
                "GroupA and GroupB must have the same number of rows",
            ));
        }
    }
    expand_rows(&port.group_a, &mut port.lower_ratio, "LowerRatio")?;
    expand_rows(&port.group_a, &mut port.upper_ratio, "UpperRatio")?;
    validate_scalars(port)
}

fn validate_scalars(port: &Port) -> BuiltinResult<()> {
    if let (Some(lo), Some(hi)) = (port.lower_budget, port.upper_budget) {
        if lo > hi {
            return Err(invalid("LowerBudget must not exceed UpperBudget"));
        }
    }
    for (value, label) in [
        (port.turnover, "Turnover"),
        (port.buy_turnover, "BuyTurnover"),
        (port.sell_turnover, "SellTurnover"),
        (port.tracking_error, "TrackingError"),
    ] {
        if value.is_some_and(|v| !(v.is_finite() && v >= 0.0)) {
            return Err(invalid(format!(
                "{label} must be a nonnegative finite scalar"
            )));
        }
    }
    if let (Some(lo), Some(hi)) = (port.min_num_assets, port.max_num_assets) {
        if lo > hi {
            return Err(invalid("MinNumAssets must not exceed MaxNumAssets"));
        }
    }
    for value in [port.min_num_assets, port.max_num_assets]
        .into_iter()
        .flatten()
    {
        if value < 0.0 || value.fract() != 0.0 {
            return Err(invalid(
                "MinNumAssets and MaxNumAssets must be nonnegative integers",
            ));
        }
    }
    Ok(())
}

fn pair_rows(a: &Option<Mat>, b: &Option<Vec<f64>>, al: &str, bl: &str) -> BuiltinResult<()> {
    match (a, b) {
        (Some(a), Some(b)) if a.rows != b.len() => Err(invalid(format!(
            "{al} has {} rows but {bl} has {} elements",
            a.rows,
            b.len()
        ))),
        (Some(_), None) | (None, Some(_)) => {
            Err(invalid(format!("{al} and {bl} must be set together")))
        }
        _ => Ok(()),
    }
}

fn expand_rows(m: &Option<Mat>, v: &mut Option<Vec<f64>>, label: &str) -> BuiltinResult<()> {
    if let (Some(m), Some(values)) = (m, v.as_mut()) {
        if values.len() == 1 && m.rows > 1 {
            *values = vec![values[0]; m.rows];
        } else if values.len() != m.rows {
            return Err(invalid(format!(
                "{label} must have one element per group ({})",
                m.rows
            )));
        }
    }
    Ok(())
}

pub(super) fn diagonal(values: &[f64]) -> Mat {
    let n = values.len();
    let mut m = Mat::zeros(n, n);
    for (i, v) in values.iter().enumerate() {
        m.set(i, i, *v);
    }
    m
}

/// Warn when every threshold is at or above the conditional upper budget.
pub(super) fn check_conditional_budget(port: &Port) -> BuiltinResult<()> {
    if let (Some(theta), Some(beta)) = (&port.cond_threshold, port.cond_upper_budget) {
        if theta.iter().all(|t| *t >= beta) {
            warn(
                "RunMat:Portfolio:RedundantConditionalBudget",
                "Redundant conditional budget constraint",
            )?;
        }
    }
    Ok(())
}
