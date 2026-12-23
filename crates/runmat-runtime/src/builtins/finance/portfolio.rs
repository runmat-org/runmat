//! `Portfolio`: mean–variance portfolio optimization.
//!
//! A `Portfolio` object holds asset moments, an initial portfolio,
//! transaction costs and constraints. Its methods set those properties,
//! estimate the moments from data, and find efficient portfolios on the
//! shared optimization solvers (`quadprog`, `linprog`, `coneprog`, and
//! `fmincon` for custom objectives). Methods are builtins that take the
//! object first, so `setBounds(p, 0, 1)` and `p.setBounds(0, 1)` both work.

use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};

#[path = "portfolio/estimate.rs"]
mod estimate;
#[path = "portfolio/frontier.rs"]
mod frontier;
#[path = "portfolio/lcprog.rs"]
mod lcprog;
#[path = "portfolio/normalize.rs"]
mod normalize;
#[path = "portfolio/plot.rs"]
mod plot;
#[path = "portfolio/setters.rs"]
mod setters;
#[path = "portfolio/solver.rs"]
mod solver;
#[path = "portfolio/state.rs"]
mod state;

use state::Port;

const PORTFOLIO: &str = "Portfolio";

fn validate_call(name: &str, inputs: usize) -> BuiltinResult<()> {
    let entry = runmat_builtins::builtin_catalog_entry_by_name(name)
        .ok_or_else(|| invalid(format!("{name}: missing call declaration")))?;
    let limit = entry
        .descriptor
        .output_limit(Some(inputs))
        .ok_or_else(|| invalid(format!("{name}: invalid number of inputs ({inputs})")))?;
    if crate::output_context::requested_output_count().is_some_and(|count| count > limit) {
        return Err(invalid(format!("{name}: too many output arguments")));
    }
    Ok(())
}

/// Define each method as a builtin that takes the Portfolio object first.
macro_rules! methods {
    ($($function:ident => $name:tt, $handler:path;)*) => {
        $(
            #[runtime_builtin(
                name = $name,
                binding_variant = "default",
                context = true,
                builtin_path = "crate::builtins::finance::portfolio"
            )]
            async fn $function(
                runtime: Option<RuntimeContext>,
                rest: crate::call::BuiltinArguments,
            ) -> BuiltinResult<Value> {
                validate_call($name,rest.len())?;
                let runtime = require_runtime(runtime.as_ref())?;
                let mut args = gather(rest, runtime).await?;
                // plotFrontier(ax, obj, ...) passes the axes first.
                if $name == "plotFrontier" && args.len() > 1 && !is_portfolio(&args[0]) && is_portfolio(&args[1]) {
                    let ax = args.remove(0);
                    args.push(Value::CharArray(runmat_value::CharArray::new_row("Parent")));
                    args.push(ax);
                }
                if args.is_empty() || !is_portfolio(&args[0]) {
                    return Err(invalid(format!("{}: the first input must be a Portfolio object", $name)));
                }
                let object = args.remove(0);
                let port = Port::read(runtime, &object).await?;
                $handler(Call { runtime, port, args }).await
            }
        )*
        /// Methods registered on the class (`p.method(...)`).
        pub(crate) const METHODS: [&str; [$($name),*].len()] = [$($name),*];
    };
}

methods! {
    set_asset_list_builtin => "setAssetList", setters::set_asset_list;
    set_init_port_builtin => "setInitPort", setters::set_init_port;
    set_default_constraints_builtin => "setDefaultConstraints", setters::set_default_constraints;
    get_asset_moments_builtin => "getAssetMoments", setters::get_asset_moments;
    set_asset_moments_builtin => "setAssetMoments", setters::set_asset_moments;
    estimate_asset_moments_builtin => "estimateAssetMoments", estimate::estimate_asset_moments;
    set_costs_builtin => "setCosts", setters::set_costs;
    add_equality_builtin => "addEquality", setters::add_equality;
    add_group_ratio_builtin => "addGroupRatio", setters::add_group_ratio;
    add_groups_builtin => "addGroups", setters::add_groups;
    add_inequality_builtin => "addInequality", setters::add_inequality;
    get_bounds_builtin => "getBounds", setters::get_bounds;
    get_budget_builtin => "getBudget", setters::get_budget;
    get_costs_builtin => "getCosts", setters::get_costs;
    get_equality_builtin => "getEquality", setters::get_equality;
    get_group_ratio_builtin => "getGroupRatio", setters::get_group_ratio;
    get_groups_builtin => "getGroups", setters::get_groups;
    get_inequality_builtin => "getInequality", setters::get_inequality;
    get_one_way_turnover_builtin => "getOneWayTurnover", setters::get_one_way_turnover;
    set_groups_builtin => "setGroups", setters::set_groups;
    set_inequality_builtin => "setInequality", setters::set_inequality;
    set_bounds_builtin => "setBounds", setters::set_bounds;
    set_budget_builtin => "setBudget", setters::set_budget;
    set_conditional_budget_builtin => "setConditionalBudget", setters::set_conditional_budget;
    set_equality_builtin => "setEquality", setters::set_equality;
    set_group_ratio_builtin => "setGroupRatio", setters::set_group_ratio;
    set_one_way_turnover_builtin => "setOneWayTurnover", setters::set_one_way_turnover;
    set_turnover_builtin => "setTurnover", setters::set_turnover;
    set_tracking_port_builtin => "setTrackingPort", setters::set_tracking_port;
    set_tracking_error_builtin => "setTrackingError", setters::set_tracking_error;
    set_min_max_num_assets_builtin => "setMinMaxNumAssets", setters::set_min_max_num_assets;
    check_feasibility_builtin => "checkFeasibility", estimate::check_feasibility;
    estimate_bounds_builtin => "estimateBounds", estimate::estimate_bounds;
    estimate_frontier_builtin => "estimateFrontier", frontier::estimate_frontier;
    estimate_frontier_by_return_builtin => "estimateFrontierByReturn", frontier::estimate_frontier_by_return;
    estimate_frontier_by_risk_builtin => "estimateFrontierByRisk", frontier::estimate_frontier_by_risk;
    estimate_frontier_limits_builtin => "estimateFrontierLimits", frontier::estimate_frontier_limits;
    plot_frontier_builtin => "plotFrontier", plot::plot_frontier;
    estimate_max_sharpe_ratio_builtin => "estimateMaxSharpeRatio", frontier::estimate_max_sharpe_ratio;
    estimate_port_moments_builtin => "estimatePortMoments", estimate::estimate_port_moments;
    estimate_port_return_builtin => "estimatePortReturn", estimate::estimate_port_return;
    estimate_port_risk_builtin => "estimatePortRisk", estimate::estimate_port_risk;
    estimate_custom_objective_portfolio_builtin => "estimateCustomObjectivePortfolio", frontier::estimate_custom_objective_portfolio;
    set_solver_builtin => "setSolver", setters::set_solver;
    set_solver_minlp_builtin => "setSolverMINLP", setters::set_solver_minlp;
}

/// One method call: the receiver's state and the remaining arguments.
struct Call<'a> {
    pub runtime: &'a RuntimeContext,
    pub port: Port,
    pub args: Vec<Value>,
}

#[runtime_builtin(
    name = "Portfolio",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::finance::portfolio"
)]
async fn portfolio_builtin(
    runtime: Option<RuntimeContext>,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = require_runtime(runtime.as_ref())?;
    validate_call(PORTFOLIO, rest.len())?;
    let mut args = gather(rest, runtime).await?;
    let mut port = if args.first().is_some_and(is_portfolio) {
        let object = args.remove(0);
        Port::read(runtime, &object).await?
    } else {
        Port::new()
    };
    normalize::apply_name_value(runtime, &mut port, &args).await?;
    port.build(runtime).await
}

/// Objective and constraint callbacks that `estimateCustomObjectivePortfolio`
/// hands to `fmincon` when the problem has variables beyond the weights.
#[runtime_builtin(
    name = "__runmat_portfolio_objective",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::finance::portfolio"
)]
async fn portfolio_objective_builtin(
    runtime: Option<RuntimeContext>,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = require_runtime(runtime.as_ref())?;
    let args = gather(rest, runtime).await?;
    frontier::custom_objective_callback(runtime, args).await
}

#[runtime_builtin(
    name = "__runmat_portfolio_nonlcon",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::finance::portfolio"
)]
async fn portfolio_nonlcon_builtin(
    runtime: Option<RuntimeContext>,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let runtime = require_runtime(runtime.as_ref())?;
    let args = gather(rest, runtime).await?;
    frontier::custom_constraint_callback(args)
}

pub(crate) fn is_portfolio(value: &Value) -> bool {
    matches!(value, Value::Object(object) if object.class_name().is(runmat_types::standard::PORTFOLIO))
}

fn require_runtime(runtime: Option<&RuntimeContext>) -> BuiltinResult<&RuntimeContext> {
    runtime.ok_or_else(|| invalid("Portfolio requires an execution context"))
}

async fn gather(
    args: crate::call::BuiltinArguments,
    runtime: &RuntimeContext,
) -> BuiltinResult<Vec<Value>> {
    Ok(
        crate::dispatcher::gather_builtin_arguments_async(args, Some(runtime))
            .await?
            .into_iter()
            .collect(),
    )
}

/// Call a public builtin and keep its first output.
async fn call(runtime: &RuntimeContext, name: &str, args: &[Value]) -> BuiltinResult<Value> {
    Ok(crate::call_builtin_async_in_context(runtime, name, args)
        .await?
        .value()
        .clone())
}

/// Call a public builtin for `outputs` results.
async fn call_n(
    runtime: &RuntimeContext,
    name: &str,
    args: &[Value],
    outputs: usize,
) -> BuiltinResult<Vec<Value>> {
    Ok(
        crate::call_builtin_sequence_async_with_outputs_in_context(runtime, name, args, outputs)
            .await?
            .as_slice()
            .to_vec(),
    )
}

/// Return the requested prefix of a method's outputs.
fn outputs(values: Vec<Value>) -> Value {
    let requested = crate::output_context::requested_output_count().unwrap_or(1);
    if requested <= 1 {
        return values.into_iter().next().unwrap_or_else(state::empty);
    }
    Value::output_list(values.into_iter().take(requested).collect::<Vec<_>>())
}

fn warn(identifier: &'static str, message: &str) -> BuiltinResult<()> {
    crate::warnings::emit(crate::warnings::WarningRequest {
        builtin: PORTFOLIO,
        identifier,
        message,
        show_identifier: false,
    })
}

fn invalid(message: impl Into<String>) -> RuntimeError {
    let message = message.into();
    crate::build_runtime_error(format!("{PORTFOLIO}: {message}"))
        .with_builtin(PORTFOLIO)
        .with_identifier("RunMat:Portfolio:InvalidInput")
        .build()
}

#[cfg(test)]
#[path = "portfolio/tests.rs"]
mod tests;
