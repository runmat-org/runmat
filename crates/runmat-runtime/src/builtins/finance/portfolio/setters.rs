//! Property setters, adders and getters of the Portfolio object.

use runmat_value::Value;

use super::normalize::{assign, check_conditional_budget, establish};
use super::state::{self, column, empty, Mat};
use super::{invalid, outputs, Call};
use crate::BuiltinResult;

impl Call<'_> {
    fn arg(&self, index: usize) -> Option<&Value> {
        self.args.get(index)
    }

    fn at_most(&self, count: usize) -> BuiltinResult<()> {
        if self.args.len() > count {
            return Err(invalid(format!("{}: too many input arguments", self.name)));
        }
        Ok(())
    }

    fn require(&self, count: usize) -> BuiltinResult<()> {
        if self.args.len() < count {
            return Err(invalid(format!(
                "{}: not enough input arguments",
                self.name
            )));
        }
        Ok(())
    }

    /// An optional trailing NumAssets argument.
    fn num_assets_arg(&self, index: usize) -> BuiltinResult<Option<usize>> {
        match self.arg(index) {
            None => Ok(None),
            Some(v) => Ok(state::scalar(v, "NumAssets")?.map(|v| v as usize)),
        }
    }

    async fn set(&mut self, property: &str, index: usize) -> BuiltinResult<()> {
        if let Some(value) = self.args.get(index).cloned() {
            assign(self.runtime, &mut self.port, property, &value).await?;
        }
        Ok(())
    }

    async fn finish(mut self, count: Option<usize>) -> BuiltinResult<Value> {
        establish(&mut self.port, count)?;
        self.port.build(self.runtime).await
    }
}

fn opt_col(v: &Option<Vec<f64>>) -> BuiltinResult<Value> {
    v.as_ref().map_or_else(|| Ok(empty()), |v| column(v))
}

fn opt_mat(m: &Option<Mat>) -> BuiltinResult<Value> {
    m.as_ref().map_or_else(|| Ok(empty()), Mat::value)
}

fn opt_num(v: Option<f64>) -> Value {
    v.map_or_else(empty, Value::Num)
}

/// A limit slot, its new value and the default fill.
type Limit<'a> = (&'a mut Option<Vec<f64>>, Option<Vec<f64>>, f64);

/// `setAssetList(obj, AssetList)` or `setAssetList(obj, 'a1', 'a2', ...)`.
pub(super) async fn set_asset_list(mut call: Call<'_>) -> BuiltinResult<Value> {
    match call.args.len() {
        0 => {
            if call.port.asset_list.is_none() {
                let n = call.port.num_assets.unwrap_or(1);
                call.port.num_assets = Some(n);
                let prefix = call.port.default_asset_prefix.clone();
                call.port.asset_list = Some((1..=n).map(|i| format!("{prefix}{i}")).collect());
            }
        }
        1 => {
            let value = call.args[0].clone();
            call.port.asset_list = state::texts(call.runtime, &value).await?;
        }
        _ => {
            let mut names = Vec::with_capacity(call.args.len());
            for v in &call.args {
                names.push(state::text(v)?.ok_or_else(|| invalid("asset names must be text"))?);
            }
            call.port.asset_list = Some(names);
        }
    }
    call.finish(None).await
}

/// `setInitPort(obj, InitPort, NumAssets)`.
pub(super) async fn set_init_port(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(2)?;
    let n = call.num_assets_arg(1)?;
    call.set("InitPort", 0).await?;
    call.finish(n).await
}

/// `setDefaultConstraints(obj, NumAssets)`: LowerBound 0, budget 1 and no
/// upper bound; other constraints are unchanged.
pub(super) async fn set_default_constraints(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(1)?;
    let requested = call.num_assets_arg(0)?;
    let n = requested.or(call.port.num_assets).unwrap_or(1);
    call.port.lower_bound = Some(vec![0.0; n]);
    call.port.upper_bound = None;
    call.port.lower_budget = Some(1.0);
    call.port.upper_budget = Some(1.0);
    call.finish(Some(n)).await
}

pub(super) async fn get_asset_moments(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_col(&call.port.asset_mean)?,
        opt_mat(&call.port.asset_covar)?,
    ]))
}

/// `setAssetMoments(obj, AssetMean, AssetCovar, NumAssets)`.
pub(super) async fn set_asset_moments(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(3)?;
    let n = call.num_assets_arg(2)?;
    call.set("AssetMean", 0).await?;
    if call.arg(1).is_some() {
        call.set("AssetCovar", 1).await?;
        if call.arg(1).is_some_and(state::is_empty) && n.is_none() && call.port.asset_mean.is_none()
        {
            call.port.num_assets = None;
        }
    }
    call.finish(n).await
}

/// `setCosts(obj, BuyCost, SellCost, InitPort, NumAssets)`.
pub(super) async fn set_costs(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(4)?;
    let n = call.num_assets_arg(3)?;
    call.set("BuyCost", 0).await?;
    call.set("SellCost", 1).await?;
    if let Some(init) = call.arg(2).cloned() {
        let keeps = call.port.buy_cost.is_some()
            || call.port.sell_cost.is_some()
            || call.port.turnover.is_some();
        if !state::is_empty(&init) || !keeps {
            assign(call.runtime, &mut call.port, "InitPort", &init).await?;
        }
    }
    call.finish(n).await
}

async fn set_pair(mut call: Call<'_>, a: &str, b: &str, append: bool) -> BuiltinResult<Value> {
    call.require(2)?;
    call.at_most(2)?;
    let new_a = state::matrix(&call.args[0], a)?;
    let new_b = state::vector(&call.args[1], b)?;
    let (target_a, target_b) = if a == "AEquality" {
        (&mut call.port.a_equality, &mut call.port.b_equality)
    } else {
        (&mut call.port.a_inequality, &mut call.port.b_inequality)
    };
    match (append, new_a, new_b) {
        (true, Some(na), Some(nb)) if target_a.is_some() => {
            let old = target_a.take().expect("checked");
            if old.cols != na.cols {
                return Err(invalid(format!("{a} must have {} columns", old.cols)));
            }
            *target_a = Some(old.vstack(&na));
            let mut bs = target_b.take().unwrap_or_default();
            bs.extend(nb);
            *target_b = Some(bs);
        }
        (_, na, nb) => {
            *target_a = na;
            *target_b = nb;
        }
    }
    call.finish(None).await
}

pub(super) async fn set_equality(call: Call<'_>) -> BuiltinResult<Value> {
    set_pair(call, "AEquality", "bEquality", false).await
}

pub(super) async fn add_equality(call: Call<'_>) -> BuiltinResult<Value> {
    set_pair(call, "AEquality", "bEquality", true).await
}

pub(super) async fn set_inequality(call: Call<'_>) -> BuiltinResult<Value> {
    set_pair(call, "AInequality", "bInequality", false).await
}

pub(super) async fn add_inequality(call: Call<'_>) -> BuiltinResult<Value> {
    set_pair(call, "AInequality", "bInequality", true).await
}

/// Row-expand a scalar group limit to the number of new group rows.
fn group_limit(value: Option<&Value>, rows: usize, label: &str) -> BuiltinResult<Option<Vec<f64>>> {
    let Some(value) = value else { return Ok(None) };
    Ok(state::vector(value, label)?.map(|v| {
        if v.len() == 1 && rows > 1 {
            vec![v[0]; rows]
        } else {
            v
        }
    }))
}

/// Append rows to an optional matrix and its limit vectors. A missing limit
/// on either side becomes -Inf/+Inf for the rows that lack it.
fn append_rows(matrix: &mut Option<Mat>, limits: [Limit<'_>; 2], new: Mat) -> BuiltinResult<()> {
    let old_rows = matrix.as_ref().map_or(0, |m| m.rows);
    if let Some(old) = matrix.as_ref() {
        if old.cols != new.cols {
            return Err(invalid(format!(
                "group matrices must have {} columns",
                old.cols
            )));
        }
    }
    let rows = new.rows;
    *matrix = Some(match matrix.take() {
        Some(old) => old.vstack(&new),
        None => new,
    });
    for (target, added, fill) in limits {
        if target.is_none() && added.is_none() {
            continue;
        }
        let mut values = target.take().unwrap_or_else(|| vec![fill; old_rows]);
        values.extend(added.unwrap_or_else(|| vec![fill; rows]));
        *target = Some(values);
    }
    Ok(())
}

/// `setGroups(obj, GroupMatrix, LowerGroup, UpperGroup)`.
pub(super) async fn set_groups(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(2)?;
    call.at_most(3)?;
    let g = state::matrix(&call.args[0], "GroupMatrix")?;
    let rows = g.as_ref().map_or(0, |g| g.rows);
    call.port.group_matrix = g;
    call.port.lower_group = group_limit(call.arg(1), rows, "LowerGroup")?;
    call.port.upper_group = group_limit(call.arg(2), rows, "UpperGroup")?;
    fill_missing(
        &mut call.port.lower_group,
        &call.port.upper_group,
        rows,
        f64::NEG_INFINITY,
    );
    fill_missing(
        &mut call.port.upper_group,
        &call.port.lower_group,
        rows,
        f64::INFINITY,
    );
    call.finish(None).await
}

fn fill_missing(target: &mut Option<Vec<f64>>, other: &Option<Vec<f64>>, rows: usize, fill: f64) {
    if target.is_none() && other.is_some() {
        *target = Some(vec![fill; rows]);
    }
}

/// `addGroups(obj, GroupMatrix, LowerGroup, UpperGroup)`.
pub(super) async fn add_groups(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(2)?;
    call.at_most(3)?;
    let Some(g) = state::matrix(&call.args[0], "GroupMatrix")? else {
        return call.finish(None).await;
    };
    let rows = g.rows;
    let lower = group_limit(call.arg(1), rows, "LowerGroup")?;
    let upper = group_limit(call.arg(2), rows, "UpperGroup")?;
    let port = &mut call.port;
    append_rows(
        &mut port.group_matrix,
        [
            (&mut port.lower_group, lower, f64::NEG_INFINITY),
            (&mut port.upper_group, upper, f64::INFINITY),
        ],
        g,
    )?;
    let rows = port.group_matrix.as_ref().map_or(0, |g| g.rows);
    fill_missing(
        &mut port.lower_group,
        &port.upper_group,
        rows,
        f64::NEG_INFINITY,
    );
    fill_missing(
        &mut port.upper_group,
        &port.lower_group,
        rows,
        f64::INFINITY,
    );
    call.finish(None).await
}

/// `setGroupRatio(obj, GroupA, GroupB, LowerRatio, UpperRatio)`.
pub(super) async fn set_group_ratio(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(3)?;
    call.at_most(4)?;
    let a = state::matrix(&call.args[0], "GroupA")?;
    let b = state::matrix(&call.args[1], "GroupB")?;
    let rows = a.as_ref().map_or(0, |a| a.rows);
    call.port.group_a = a;
    call.port.group_b = b;
    call.port.lower_ratio = group_limit(call.arg(2), rows, "LowerRatio")?;
    call.port.upper_ratio = group_limit(call.arg(3), rows, "UpperRatio")?;
    fill_missing(
        &mut call.port.lower_ratio,
        &call.port.upper_ratio,
        rows,
        f64::NEG_INFINITY,
    );
    fill_missing(
        &mut call.port.upper_ratio,
        &call.port.lower_ratio,
        rows,
        f64::INFINITY,
    );
    call.finish(None).await
}

/// `addGroupRatio(obj, GroupA, GroupB, LowerRatio, UpperRatio)`.
pub(super) async fn add_group_ratio(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(3)?;
    call.at_most(4)?;
    let (Some(a), Some(b)) = (
        state::matrix(&call.args[0], "GroupA")?,
        state::matrix(&call.args[1], "GroupB")?,
    ) else {
        return call.finish(None).await;
    };
    let rows = a.rows;
    let lower = group_limit(call.arg(2), rows, "LowerRatio")?;
    let upper = group_limit(call.arg(3), rows, "UpperRatio")?;
    let port = &mut call.port;
    append_rows(
        &mut port.group_a,
        [
            (&mut port.lower_ratio, lower, f64::NEG_INFINITY),
            (&mut port.upper_ratio, upper, f64::INFINITY),
        ],
        a,
    )?;
    port.group_b = Some(match port.group_b.take() {
        Some(old) => old.vstack(&b),
        None => b,
    });
    let rows = port.group_a.as_ref().map_or(0, |g| g.rows);
    fill_missing(
        &mut port.lower_ratio,
        &port.upper_ratio,
        rows,
        f64::NEG_INFINITY,
    );
    fill_missing(
        &mut port.upper_ratio,
        &port.lower_ratio,
        rows,
        f64::INFINITY,
    );
    call.finish(None).await
}

pub(super) async fn get_bounds(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_col(&call.port.lower_bound)?,
        opt_col(&call.port.upper_bound)?,
    ]))
}

pub(super) async fn get_budget(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_num(call.port.lower_budget),
        opt_num(call.port.upper_budget),
    ]))
}

pub(super) async fn get_costs(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_col(&call.port.buy_cost)?,
        opt_col(&call.port.sell_cost)?,
    ]))
}

pub(super) async fn get_equality(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_mat(&call.port.a_equality)?,
        opt_col(&call.port.b_equality)?,
    ]))
}

pub(super) async fn get_inequality(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_mat(&call.port.a_inequality)?,
        opt_col(&call.port.b_inequality)?,
    ]))
}

pub(super) async fn get_groups(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_mat(&call.port.group_matrix)?,
        opt_col(&call.port.lower_group)?,
        opt_col(&call.port.upper_group)?,
    ]))
}

pub(super) async fn get_group_ratio(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_mat(&call.port.group_a)?,
        opt_mat(&call.port.group_b)?,
        opt_col(&call.port.lower_ratio)?,
        opt_col(&call.port.upper_ratio)?,
    ]))
}

pub(super) async fn get_one_way_turnover(call: Call<'_>) -> BuiltinResult<Value> {
    call.at_most(0)?;
    Ok(outputs(vec![
        opt_num(call.port.buy_turnover),
        opt_num(call.port.sell_turnover),
    ]))
}

/// `setBounds(obj, LowerBound, UpperBound, 'BoundType', t, 'NumAssets', n)`.
pub(super) async fn set_bounds(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    let positional = call
        .args
        .iter()
        .position(|v| {
            state::text(v).ok().flatten().is_some_and(|t| {
                t.eq_ignore_ascii_case("BoundType") || t.eq_ignore_ascii_case("NumAssets")
            })
        })
        .unwrap_or(call.args.len());
    if positional > 2 {
        return Err(invalid("setBounds: too many input arguments"));
    }
    let options = call.args[positional..].to_vec();
    if !options.len().is_multiple_of(2) {
        return Err(invalid(
            "setBounds: name-value arguments must come in pairs",
        ));
    }
    let mut count = None;
    let mut bound_type = None;
    for pair in options.chunks(2) {
        let name = state::text(&pair[0])?.unwrap_or_default();
        if name.eq_ignore_ascii_case("NumAssets") {
            count = state::scalar(&pair[1], "NumAssets")?.map(|v| v as usize);
        } else {
            bound_type = Some(pair[1].clone());
        }
    }
    call.set("LowerBound", 0).await?;
    if positional > 1 {
        call.set("UpperBound", 1).await?;
    }
    match bound_type {
        Some(value) if state::is_empty(&value) => call.port.bound_type = Some(vec![false]),
        Some(value) => assign(call.runtime, &mut call.port, "BoundType", &value).await?,
        None => {
            if call.port.bound_type.is_none() {
                call.port.bound_type = Some(vec![false]);
            }
        }
    }
    if let Some(types) = &call.port.bound_type {
        if types.len() == 1 {
            let n = count.or(call.port.num_assets).or_else(|| {
                call.port
                    .lower_bound
                    .as_ref()
                    .or(call.port.upper_bound.as_ref())
                    .map(Vec::len)
            });
            if let Some(n) = n {
                call.port.bound_type = Some(vec![types[0]; n]);
            }
        }
    }
    call.finish(count).await
}

/// `setBudget(obj, LowerBudget, UpperBudget)`.
pub(super) async fn set_budget(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(2)?;
    call.set("LowerBudget", 0).await?;
    call.set("UpperBudget", 1).await?;
    call.finish(None).await
}

/// `setConditionalBudget(obj, ConditionalBudgetThreshold, ConditionalUpperBudget)`.
pub(super) async fn set_conditional_budget(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(2)?;
    call.at_most(2)?;
    call.set("ConditionalBudgetThreshold", 0).await?;
    call.set("ConditionalUpperBudget", 1).await?;
    if call
        .port
        .cond_upper_budget
        .is_some_and(|b| b.is_nan() || b == f64::NEG_INFINITY)
    {
        return Err(invalid("ConditionalUpperBudget cannot be NaN or -Inf"));
    }
    establish(&mut call.port, None)?;
    check_conditional_budget(&call.port)?;
    call.port.build(call.runtime).await
}

/// `setOneWayTurnover(obj, BuyTurnover, SellTurnover, InitPort, NumAssets)`.
pub(super) async fn set_one_way_turnover(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(4)?;
    let n = call.num_assets_arg(3)?;
    call.set("BuyTurnover", 0).await?;
    call.set("SellTurnover", 1).await?;
    if call.arg(2).is_some_and(|v| !state::is_empty(v)) {
        call.set("InitPort", 2).await?;
    }
    call.finish(n).await
}

/// `setTurnover(obj, Turnover, InitPort, NumAssets)`.
pub(super) async fn set_turnover(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(3)?;
    let n = call.num_assets_arg(2)?;
    call.set("Turnover", 0).await?;
    if call.arg(1).is_some_and(|v| !state::is_empty(v)) {
        call.set("InitPort", 1).await?;
    }
    call.finish(n).await
}

/// `setTrackingPort(obj, TrackingPort, NumAssets)`.
pub(super) async fn set_tracking_port(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(2)?;
    let n = call.num_assets_arg(1)?;
    call.set("TrackingPort", 0).await?;
    call.finish(n).await
}

/// `setTrackingError(obj, TrackingError, TrackingPort, NumAssets)`.
pub(super) async fn set_tracking_error(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(3)?;
    let n = call.num_assets_arg(2)?;
    call.set("TrackingError", 0).await?;
    if call.port.tracking_error.is_none() {
        call.port.tracking_port = None;
    }
    if call.arg(1).is_some() {
        call.set("TrackingPort", 1).await?;
    }
    call.finish(n).await
}

/// `setMinMaxNumAssets(obj, MinNumAssets, MaxNumAssets)`.
pub(super) async fn set_min_max_num_assets(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    call.at_most(2)?;
    call.set("MinNumAssets", 0).await?;
    call.set("MaxNumAssets", 1).await?;
    if let (Some(n), Some(max)) = (call.port.num_assets, call.port.max_num_assets) {
        if max > n as f64 {
            return Err(invalid("MaxNumAssets cannot exceed NumAssets"));
        }
    }
    call.finish(None).await
}

const SOLVERS: [&str; 3] = ["quadprog", "lcprog", "fmincon"];
const MINLP_SOLVERS: [&str; 3] = ["OuterApproximation", "ExtendedCP", "TrustRegionCP"];

/// `setSolver(obj, solverType, Name, Value)` or `setSolver(obj, solverType, options)`.
pub(super) async fn set_solver(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    let requested = state::text(&call.args[0])?.unwrap_or_default();
    let solver = SOLVERS
        .iter()
        .find(|s| s.eq_ignore_ascii_case(&requested))
        .ok_or_else(|| {
            invalid(format!(
                "solverType must be 'quadprog', 'lcprog' or 'fmincon', not '{requested}'"
            ))
        })?;
    let rest = call.args[1..].to_vec();
    let options = if solver == &"lcprog" {
        let mut fields = vec![
            (
                "MaxIter",
                Value::Num(1.0 + (call.port.num_assets.unwrap_or(1) as f64).powi(3)),
            ),
            ("TieBreak", state::char_value("first")),
            ("TolPiv", Value::Num(1e-9)),
        ];
        for pair in rest.chunks(2) {
            let name = state::text(&pair[0])?.unwrap_or_default();
            let slot = fields
                .iter_mut()
                .find(|(k, _)| k.eq_ignore_ascii_case(&name))
                .ok_or_else(|| invalid(format!("unknown lcprog option '{name}'")))?;
            slot.1 = pair.get(1).cloned().unwrap_or_else(empty);
        }
        state::struct_value(fields)
    } else if rest.len() == 1 {
        rest[0].clone()
    } else {
        let algorithm = if solver == &"quadprog" {
            "interior-point-convex"
        } else {
            "sqp"
        };
        let mut args = vec![
            state::char_value(solver),
            state::char_value("Algorithm"),
            state::char_value(algorithm),
            state::char_value("Display"),
            state::char_value("off"),
        ];
        args.extend(rest);
        super::call(call.runtime, "optimoptions", &args).await?
    };
    call.port.solver_type = (*solver).to_string();
    call.port.solver_options = options;
    call.port.build(call.runtime).await
}

/// `setSolverMINLP(obj, solverTypeMINLP, Name, Value)`.
pub(super) async fn set_solver_minlp(mut call: Call<'_>) -> BuiltinResult<Value> {
    call.require(1)?;
    let requested = state::text(&call.args[0])?.unwrap_or_default();
    let solver = MINLP_SOLVERS
        .iter()
        .find(|s| s.eq_ignore_ascii_case(&requested))
        .ok_or_else(|| {
            invalid(format!(
                "solverTypeMINLP must be 'OuterApproximation', 'ExtendedCP' or 'TrustRegionCP', not '{requested}'"
            ))
        })?;
    let Value::Struct(mut options) = super::solver::default_minlp_options() else {
        unreachable!("MINLP defaults are a struct")
    };
    let rest = &call.args[1..];
    if !rest.len().is_multiple_of(2) {
        return Err(invalid(
            "setSolverMINLP: name-value arguments must come in pairs",
        ));
    }
    for pair in rest.chunks(2) {
        let name = state::text(&pair[0])?.unwrap_or_default();
        let key = options
            .field_names()
            .find(|k| k.eq_ignore_ascii_case(&name))
            .map(str::to_string)
            .ok_or_else(|| invalid(format!("unknown setSolverMINLP option '{name}'")))?;
        options = super::state::struct_with(options, &key, pair[1].clone());
    }
    call.port.solver_type_minlp = (*solver).to_string();
    call.port.solver_options_minlp = Value::Struct(options);
    call.port.build(call.runtime).await
}
