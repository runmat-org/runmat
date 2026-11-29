//! `plotFrontier`: the efficient frontier on the shared plotting builtins.

use runmat_value::Value;

use super::frontier::{port_return, port_risk};
use super::solver::{Model, Solver};
use super::state::{self, char_value, column};
use super::{call, invalid, outputs, Call};
use crate::BuiltinResult;

/// `[prsk, pret, h] = plotFrontier(ax, obj, ...)` with `NumPorts`, port
/// weights, or risks and returns, and an optional `Parent` axes.
pub(super) async fn plot_frontier(call_args: Call<'_>) -> BuiltinResult<Value> {
    let runtime = call_args.runtime;
    let port = &call_args.port;
    let mut args = call_args.args.clone();
    let mut parent = None;
    if let Some(pos) = args.iter().position(|v| {
        state::text(v)
            .ok()
            .flatten()
            .is_some_and(|t| t.eq_ignore_ascii_case("Parent"))
    }) {
        if pos + 1 >= args.len() {
            return Err(invalid("Parent requires an Axes object"));
        }
        parent = Some(args[pos + 1].clone());
        args.drain(pos..pos + 2);
    }
    if port.asset_covar.is_none() || port.asset_mean.is_none() {
        return Err(invalid("plotFrontier requires AssetMean and AssetCovar"));
    }
    let n = port.n()?;
    let (mut risks, mut returns) = match args.len() {
        0 | 1 => {
            let numeric = args
                .first()
                .map(|v| state::matrix(v, "NumPorts"))
                .transpose()?
                .flatten();
            let ports: Vec<Vec<f64>> = match numeric {
                Some(m)
                    if m.rows == n
                        && (n > 1 || m.cols > 1 || args.len() == 1 && m.data.len() > 1) =>
                {
                    (0..m.cols).map(|c| m.col(c).to_vec()).collect()
                }
                other => {
                    let count = other.map_or(10.0, |m| m.data[0]);
                    if count < 1.0 || count.fract() != 0.0 {
                        return Err(invalid("NumPorts must be a positive integer"));
                    }
                    frontier_ports(&call_args, count as usize).await?
                }
            };
            (
                ports.iter().map(|x| port_risk(port, x)).collect::<Vec<_>>(),
                ports
                    .iter()
                    .map(|x| port_return(port, x))
                    .collect::<Vec<_>>(),
            )
        }
        2 => {
            let r = state::vector(&args[0], "PortfolioRisks")?.unwrap_or_default();
            let m = state::vector(&args[1], "PortfolioReturns")?.unwrap_or_default();
            if r.len() != m.len() {
                return Err(invalid(
                    "PortfolioRisks and PortfolioReturns must have the same size",
                ));
            }
            (r, m)
        }
        _ => return Err(invalid("plotFrontier: too many input arguments")),
    };
    // Sort by risk so the curve is drawn in order.
    let mut order: Vec<usize> = (0..risks.len()).collect();
    order.sort_by(|a, b| risks[*a].total_cmp(&risks[*b]));
    risks = order.iter().map(|&i| risks[i]).collect();
    returns = order.iter().map(|&i| returns[i]).collect();

    let with_axes = |rest: Vec<Value>| -> Vec<Value> {
        let mut v = Vec::with_capacity(rest.len() + 1);
        if let Some(ax) = &parent {
            v.push(ax.clone());
        }
        v.extend(rest);
        v
    };
    let line = call(
        runtime,
        "plot",
        &with_axes(vec![
            column(&risks)?,
            column(&returns)?,
            char_value("LineWidth"),
            Value::Num(2.0),
            char_value("DisplayName"),
            char_value("Efficient Frontier"),
        ]),
    )
    .await?;
    let title = match &port.name {
        Some(name) => name.clone(),
        None => char_value("Efficient Frontier"),
    };
    call(runtime, "title", &with_axes(vec![title])).await?;
    call(
        runtime,
        "xlabel",
        &with_axes(vec![char_value("Standard Deviation of Portfolio Returns")]),
    )
    .await?;
    call(
        runtime,
        "ylabel",
        &with_axes(vec![char_value("Mean of Portfolio Returns")]),
    )
    .await?;
    let mut handles = vec![line];
    if let Some(x0) = &port.init_port {
        let ax = match &parent {
            Some(ax) => ax.clone(),
            None => call(runtime, "gca", &[]).await?,
        };
        // `ishold(ax)` is `NextPlot == "add"`.
        let next = call(runtime, "get", &[ax.clone(), char_value("NextPlot")]).await?;
        let was_held = super::state::text(&next)?.is_some_and(|t| t.eq_ignore_ascii_case("add"));
        call(runtime, "hold", &[ax.clone(), char_value("on")]).await?;
        let (r0, m0) = (port_risk(port, x0), port_return(port, x0));
        let marker = call(
            runtime,
            "scatter",
            &[
                ax.clone(),
                Value::Num(r0),
                Value::Num(m0),
                char_value("filled"),
                char_value("DisplayName"),
                char_value("Initial Portfolio"),
            ],
        )
        .await?;
        call(
            runtime,
            "text",
            &[
                ax.clone(),
                Value::Num(r0),
                Value::Num(m0),
                char_value("  Initial Portfolio"),
            ],
        )
        .await?;
        if !was_held {
            call(runtime, "hold", &[ax, char_value("off")]).await?;
        }
        handles.push(marker);
    }
    let h = if handles.len() == 1 {
        handles.remove(0)
    } else {
        call(runtime, "vertcat", &handles).await?
    };
    Ok(outputs(vec![column(&risks)?, column(&returns)?, h]))
}

async fn frontier_ports(call_args: &Call<'_>, count: usize) -> BuiltinResult<Vec<Vec<f64>>> {
    let model = Model::build(&call_args.port, false)?;
    let s = Solver {
        runtime: call_args.runtime,
        port: &call_args.port,
    };
    if count == 1 {
        return Ok(vec![s.min_risk(&model).await?]);
    }
    let limits = s.limits(&model).await?;
    let lo = port_return(&call_args.port, &limits.min);
    let hi = port_return(&call_args.port, &limits.max);
    let targets: Vec<f64> = (0..count)
        .map(|k| lo + (hi - lo) * k as f64 / (count - 1) as f64)
        .collect();
    let mut ports = s.by_return(&model, &limits, &targets).await?;
    ports[0] = limits.min.clone();
    ports[count - 1] = limits.max.clone();
    Ok(ports)
}
