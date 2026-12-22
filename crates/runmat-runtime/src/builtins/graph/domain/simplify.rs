use super::algorithms::{edge_key, tensor_value};
use super::parsing::{numeric_f64_vector, scalar_text};
use super::*;
use crate::builtins::table::{
    parse_data_variable_selector, table_from_columns, table_variable_names_from_object,
    table_variables,
};
const NAME: &str = "simplify";

#[derive(Clone, Copy, PartialEq)]
enum Method {
    First,
    Last,
    Min,
    Max,
    Sum,
    Mean,
}

#[runtime_builtin(
    name = "simplify",
    binding_variant = "default",
    builtin_path = "crate::builtins::graph",
    context = true
)]
pub(super) async fn simplify_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    source: Value,
    rest: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    if matches!(source, Value::Symbolic(_) | Value::SymbolicArray(_)) {
        return crate::builtins::math::symbolic::sym::algebra::simplify(&source, &rest);
    }
    use Method::*;
    let requested = crate::output_count::current_output_count();
    if requested.is_some_and(|n| n > 3) || rest.len() > 4 {
        return Err(graph_error(
            NAME,
            "Expected a graph, up to four options and at most three outputs",
        ));
    }
    let mut method = None;
    let mut loops = None;
    let mut selector = None;
    let mut args = rest.iter();
    while let Some(arg) = args.next() {
        let token = scalar_text(arg)
            .map_err(|e| graph_error(NAME, e))?
            .ok_or_else(|| graph_error(NAME, "Expected a method, self-loop flag or option name"))?
            .to_ascii_lowercase();
        match token.as_str() {
            "first" | "last" | "min" | "max" | "sum" | "mean"
                if method.is_none() && loops.is_none() =>
            {
                method = Some(match token.as_str() {
                    "first" => First,
                    "last" => Last,
                    "min" => Min,
                    "max" => Max,
                    "sum" => Sum,
                    _ => Mean,
                });
            }
            "keepselfloops" | "omitselfloops" if loops.is_none() => {
                loops = Some(token == "keepselfloops")
            }
            "pickvariable" | "aggregationvariables" => {
                let pick = token == "pickvariable";
                if !matches!(
                    (pick, method),
                    (true, Some(Min | Max)) | (false, Some(Sum | Mean))
                ) {
                    return Err(graph_error(NAME,"PickVariable requires min or max. AggregationVariables requires sum or mean."));
                }
                selector = Some(
                    args.next()
                        .ok_or_else(|| graph_error(NAME, "Missing edge variable selector"))?,
                );
                if args.next().is_some() {
                    return Err(graph_error(
                        NAME,
                        "Unexpected argument after variable selector",
                    ));
                }
            }
            _ => return Err(graph_error(NAME, "Invalid or duplicate simplify option")),
        }
    }
    let method = method.unwrap_or(First);
    let mut graph = super::admission::graph_data_async(&source, NAME).await?;
    let Value::Object(obj) = &source else {
        return Err(graph_error(NAME, "Expected a graph"));
    };
    let (Some(Value::Object(edges)), Some(nodes)) = (obj.property("Edges"), obj.property("Nodes"))
    else {
        return Err(graph_error(NAME, "Expected graph tables"));
    };
    let names = table_variable_names_from_object(edges)?;
    let pick = matches!(method, Min | Max);
    let selected = match selector {
        Some(value) if pick => {
            crate::builtins::table::parse_variable_selector_for_object(Some(value), edges, &names)?
        }
        Some(value) => parse_data_variable_selector(runtime.as_ref(), value, edges, &names).await?,
        None if matches!(method, First | Last) => Vec::new(),
        None => vec!["Weight".to_owned()],
    };
    if pick && selected.len() != 1 {
        return Err(graph_error(NAME, "PickVariable requires one column"));
    }
    let vars = table_variables(edges)?;
    let column = |name: &str| -> BuiltinResult<Vec<f64>> {
        let v = vars
            .fields
            .get(name)
            .ok_or_else(|| graph_error(NAME, format!("Missing edge variable {name}")))?;
        let data = numeric_f64_vector(v, NAME)?;
        if name == "EndNodes" || data.len() != graph.edges.len() {
            return Err(graph_error(NAME, "Expected one numeric value per edge"));
        }
        Ok(data)
    };
    let scores = if pick {
        Some(column(&selected[0])?)
    } else {
        None
    };
    let mut groups = std::collections::BTreeMap::new();
    for (row, e) in graph.edges.iter().enumerate() {
        if e.source != e.target || loops.unwrap_or(false) {
            groups
                .entry(edge_key(e.source, e.target, graph.directed))
                .or_insert_with(Vec::new)
                .push(row);
        }
    }
    let mut map = vec![0.; graph.edges.len()];
    let mut counts = Vec::with_capacity(groups.len());
    let mut rows = Vec::with_capacity(groups.len());
    for (i, group) in groups.values().enumerate() {
        let mut best = group[0];
        for &row in group {
            map[row] = (i + 1) as f64;
            if let Some(values) = &scores {
                if (method == Min && values[row] < values[best])
                    || (method == Max && values[row] > values[best])
                {
                    best = row;
                }
            } else if method == Last {
                best = row;
            }
        }
        counts.push(group.len() as f64);
        rows.push(best);
    }
    let result = if matches!(method, Sum | Mean) {
        let mut keys = vec!["EndNodes".to_string()];
        let mut columns = Vec::new();
        for key in selected {
            let data = column(&key)?;
            let reduced = groups
                .values()
                .map(|group| {
                    let sum = group.iter().map(|&row| data[row]).sum::<f64>();
                    if method == Mean {
                        sum / group.len() as f64
                    } else {
                        sum
                    }
                })
                .collect();
            keys.push(key);
            columns.push(tensor_value(reduced, vec![groups.len(), 1], NAME)?);
        }
        graph.edges = rows.iter().map(|&i| graph.edges[i].clone()).collect();
        columns.insert(0, super::construction::endpoints(&graph)?);
        super::construction::graph_with_tables(
            graph.directed,
            graph.node_count,
            table_from_columns(keys, columns)?,
            nodes.clone(),
        )?
    } else {
        super::construction::project_graph(&source, graph, rows, None, NAME)?
    };
    let Some(n) = requested else {
        return Ok(result);
    };
    let mut out = Vec::with_capacity(n);
    if n >= 1 {
        out.push(result);
    }
    if n >= 2 {
        let len = map.len();
        out.push(tensor_value(map, vec![len, 1], NAME)?);
    }
    if n >= 3 {
        out.push(tensor_value(counts, vec![groups.len(), 1], NAME)?);
    }
    Ok(Value::output_list(out))
}
