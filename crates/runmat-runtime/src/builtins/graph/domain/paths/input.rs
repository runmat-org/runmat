//! Selected graph fields consumed by path queries. Text and array inputs are
//! borrowed; only the decoded edges and the name index need control backing.

use super::super::construction::infer_node_count_from_nodes;
use super::super::parsing::{
    is_vector_shape, node_index_from_f64, node_index_from_integer, node_index_from_tensor,
    validate_weights,
};
use super::super::{
    graph_error, BuiltinResult, Edge, ObjectInstance, Value, DIGRAPH_CLASS, GRAPH_CLASS,
    NUM_NODES_PROPERTY,
};
use super::{PathGraph, PathWorkspace};
use crate::context::{host_allocation::HostControlVec, RuntimeContext};
use runmat_value::{CharArray, NumericScalar, Utf16CodeUnit};
use std::cmp::Ordering;

pub(in crate::builtins::graph::domain) enum SelectedInput<'a> {
    Borrowed(&'a Value),
    Readback(Value),
}

impl<'a> SelectedInput<'a> {
    pub(in crate::builtins::graph::domain) async fn select(
        value: &'a Value,
        runtime: Option<&RuntimeContext>,
        workspace: &PathWorkspace<'_>,
    ) -> BuiltinResult<Self> {
        workspace.check()?;
        let selected = if matches!(value, Value::GpuTensor(_)) {
            Self::Readback(
                crate::dispatcher::gather_if_needed_in_context_async(value, runtime).await?,
            )
        } else {
            Self::Borrowed(value)
        };
        workspace.check()?;
        Ok(selected)
    }

    pub(in crate::builtins::graph::domain) fn value(&self) -> &Value {
        match self {
            Self::Borrowed(value) => value,
            Self::Readback(value) => value,
        }
    }
}

#[derive(Clone, Copy)]
pub(in crate::builtins::graph::domain) enum GraphName<'a> {
    Utf8(&'a str),
    Utf16(&'a [Utf16CodeUnit]),
}

impl<'a> GraphName<'a> {
    fn char_row(
        chars: &'a CharArray,
        row: usize,
        trim: bool,
        name: &'static str,
    ) -> BuiltinResult<Self> {
        let start = row
            .checked_mul(chars.cols)
            .ok_or_else(|| graph_error(name, "invalid character row shape"))?;
        let end = start
            .checked_add(chars.cols)
            .ok_or_else(|| graph_error(name, "invalid character row shape"))?;
        let units = chars
            .data()
            .get(start..end)
            .ok_or_else(|| graph_error(name, "invalid character row"))?;
        let mut seen = 0;
        let mut last = 0;
        for ch in char::decode_utf16(units.iter().map(|unit| unit.raw())) {
            let ch = ch.map_err(|_| graph_error(name, "graph names require valid UTF-16"))?;
            seen += ch.len_utf16();
            if !trim || !ch.is_whitespace() {
                last = seen;
            }
        }
        Ok(Self::Utf16(&units[..last]))
    }

    pub(in crate::builtins::graph::domain) fn scalar(
        value: &'a Value,
        name: &'static str,
    ) -> BuiltinResult<Option<Self>> {
        match value {
            Value::String(text) => Ok(text.as_str().map(Self::Utf8)),
            Value::StringArray(text) if text.data().len() == 1 => {
                Ok(text.data()[0].as_str().map(Self::Utf8))
            }
            Value::CharArray(chars) if chars.rows == 1 => {
                Self::char_row(chars, 0, false, name).map(Some)
            }
            _ => Ok(None),
        }
    }

    fn cmp(self, other: Self) -> Ordering {
        match (self, other) {
            (Self::Utf16(a), Self::Utf16(b)) => a
                .iter()
                .map(|unit| unit.raw())
                .cmp(b.iter().map(|unit| unit.raw())),
            (Self::Utf8(a), Self::Utf8(b)) => a.encode_utf16().cmp(b.encode_utf16()),
            (Self::Utf8(a), Self::Utf16(b)) => {
                a.encode_utf16().cmp(b.iter().map(|unit| unit.raw()))
            }
            (Self::Utf16(a), Self::Utf8(b)) => {
                a.iter().map(|unit| unit.raw()).cmp(b.encode_utf16())
            }
        }
    }

    pub(in crate::builtins::graph::domain) fn matches(
        self,
        expected: &str,
        normalize: bool,
    ) -> bool {
        fn equal(chars: impl Iterator<Item = char>, expected: &str, normalize: bool) -> bool {
            if normalize {
                chars
                    .filter(|ch| *ch != '_' && *ch != '-' && !ch.is_whitespace())
                    .flat_map(char::to_lowercase)
                    .eq(expected.chars())
            } else {
                chars.map(|ch| ch.to_ascii_lowercase()).eq(expected.chars())
            }
        }
        match self {
            Self::Utf8(text) => equal(text.chars(), expected, normalize),
            Self::Utf16(units) => equal(
                char::decode_utf16(units.iter().map(|unit| unit.raw())).filter_map(Result::ok),
                expected,
                normalize,
            ),
        }
    }
}

pub(in crate::builtins::graph::domain) struct GraphInputs<'a> {
    object: &'a ObjectInstance,
    directed: bool,
    count: Option<SelectedInput<'a>>,
    names: Option<SelectedInput<'a>>,
    endpoints: Option<SelectedInput<'a>>,
    weights: Option<SelectedInput<'a>>,
}

impl<'a> GraphInputs<'a> {
    pub(in crate::builtins::graph::domain) async fn select(
        value: &'a Value,
        runtime: Option<&RuntimeContext>,
        workspace: &PathWorkspace<'_>,
    ) -> BuiltinResult<Self> {
        let name = workspace.name;
        let Value::Object(object) = value else {
            return Err(graph_error(name, "expected graph or digraph"));
        };
        let directed = object.is_class(DIGRAPH_CLASS);
        if !directed && !object.is_class(GRAPH_CLASS) {
            return Err(graph_error(name, "expected graph or digraph"));
        }
        // Resolve table authority before performing any selected readback.
        let names = graph_field(object, "Nodes", "Name", name)?;
        let endpoints = graph_field(object, "Edges", "EndNodes", name)?;
        let weights = if endpoints.is_some() {
            graph_field(object, "Edges", "Weight", name)?
        } else {
            None
        };
        let count = object.property(NUM_NODES_PROPERTY);
        for (field, value) in [
            ("NumNodes", count),
            ("Nodes.Name", names),
            ("Edges.EndNodes", endpoints),
            ("Edges.Weight", weights),
        ] {
            if let Some(value) = value.filter(|value| !matches!(value, Value::GpuTensor(_))) {
                match field {
                    "NumNodes" => {
                        count_scalar(value, name)?;
                    }
                    "Nodes.Name" => {
                        name_len(value, name)?;
                    }
                    "Edges.EndNodes" => {
                        endpoint_rows(value, name)?;
                    }
                    _ => {
                        numeric_len(value).ok_or_else(|| {
                            graph_error(name, "edge weights must be a real vector")
                        })?;
                    }
                }
            }
        }
        async fn select_optional<'a>(
            value: Option<&'a Value>,
            runtime: Option<&RuntimeContext>,
            workspace: &PathWorkspace<'_>,
        ) -> BuiltinResult<Option<SelectedInput<'a>>> {
            match value {
                Some(value) => SelectedInput::select(value, runtime, workspace)
                    .await
                    .map(Some),
                None => Ok(None),
            }
        }
        Ok(Self {
            object,
            directed,
            count: select_optional(count, runtime, workspace).await?,
            names: select_optional(names, runtime, workspace).await?,
            endpoints: select_optional(endpoints, runtime, workspace).await?,
            weights: select_optional(weights, runtime, workspace).await?,
        })
    }

    pub(in crate::builtins::graph::domain) fn decode<'s>(
        &'s self,
        workspace: &PathWorkspace<'_>,
    ) -> BuiltinResult<GraphPathInputs<'s>> {
        let name = workspace.name;
        let count = match &self.count {
            Some(count) => count_scalar(count.value(), name)?,
            None => infer_node_count_from_nodes(self.object, name)?,
        };
        let names = self.names.as_ref().map(|input| input.value());
        let names = if let Some(names) = names {
            if name_len(names, name)? != count {
                return Err(graph_error(
                    name,
                    "Nodes.Name length does not match the node count",
                ));
            }
            let mut index = workspace.vec(count)?;
            for node in 0..count {
                workspace.check_at(node)?;
                workspace.push(&mut index, name_at(names, node, name)?)?;
            }
            Some(index)
        } else {
            None
        };

        let endpoints = self.endpoints.as_ref().map(|inputs| inputs.value());
        let rows = endpoints
            .map(|endpoints| endpoint_rows(endpoints, name))
            .transpose()?
            .unwrap_or(0);
        let weights = self.weights.as_ref().map(|inputs| inputs.value());
        if let Some(weights) = weights {
            if numeric_len(weights) != Some(rows) {
                return Err(graph_error(name, "weights must have one value per edge"));
            }
        }
        let mut edges = workspace.vec(rows)?;
        let mut order = workspace.vec(if matches!(endpoints, Some(Value::StringArray(_))) {
            count
        } else {
            0
        })?;
        if let Some(Value::StringArray(_)) = endpoints {
            let names = names
                .as_ref()
                .ok_or_else(|| graph_error(name, "string EndNodes require Nodes.Name values"))?;
            for node in 0..count {
                workspace.check_at(node)?;
                workspace.push(&mut order, node)?;
            }
            order.sort_unstable_by(|&a, &b| names[a].cmp(names[b]).then_with(|| a.cmp(&b)));
            workspace.check()?;
        }
        for row in 0..rows {
            workspace.check_at(row)?;
            let node = |at| match endpoints {
                Some(Value::Tensor(endpoints)) => {
                    node_index_from_tensor(endpoints, at, count, name)
                }
                Some(Value::StringArray(endpoints)) => {
                    let target = endpoints
                        .data()
                        .get(at)
                        .and_then(|value| value.as_str())
                        .map(GraphName::Utf8)
                        .ok_or_else(|| graph_error(name, "edge node names must be nonmissing"))?;
                    let names = names
                        .as_ref()
                        .ok_or_else(|| graph_error(name, "missing node names"))?;
                    let upper = order.partition_point(|&node| names[node].cmp(target).is_le());
                    upper
                        .checked_sub(1)
                        .map(|index| order[index])
                        .filter(|&node| names[node].cmp(target).is_eq())
                        .ok_or_else(|| graph_error(name, "edge refers to an unknown node name"))
                }
                _ => Err(graph_error(name, "missing edge endpoints")),
            };
            let weight = match weights {
                Some(weights) => exact_double(
                    numeric_at(weights, row)
                        .ok_or_else(|| graph_error(name, "invalid edge weight"))?,
                    name,
                )?,
                None => 1.0,
            };
            validate_weights(&[weight], name)?;
            let target = row
                .checked_add(rows)
                .ok_or_else(|| graph_error(name, "edge endpoint dimensions overflow"))?;
            workspace.push(
                &mut edges,
                Edge {
                    source: node(row)?,
                    target: node(target)?,
                    weight,
                },
            )?;
        }
        Ok(GraphPathInputs {
            count,
            directed: self.directed,
            names,
            edges,
        })
    }
}

pub(in crate::builtins::graph::domain) struct GraphPathInputs<'a> {
    count: usize,
    directed: bool,
    names: Option<HostControlVec<GraphName<'a>>>,
    edges: HostControlVec<Edge>,
}

impl<'a> GraphPathInputs<'a> {
    pub(in crate::builtins::graph::domain) fn graph(&self) -> PathGraph<'_> {
        PathGraph {
            count: self.count,
            directed: self.directed,
            edges: &self.edges,
        }
    }

    pub(in crate::builtins::graph::domain) fn name(&self, node: usize) -> Option<GraphName<'a>> {
        self.names.as_ref()?.get(node).copied()
    }

    pub(in crate::builtins::graph::domain) fn start(
        &self,
        source: &Value,
        workspace: &PathWorkspace<'_>,
    ) -> BuiltinResult<(usize, bool)> {
        let name = workspace.name;
        if let Some(source) = GraphName::scalar(source, name)? {
            let names = self.names.as_ref().ok_or_else(|| {
                graph_error(name, "string node references require named graph nodes")
            })?;
            for (node, &candidate) in names.iter().enumerate() {
                workspace.check_at(node)?;
                if candidate.cmp(source).is_eq() {
                    return Ok((node, true));
                }
            }
            return Err(graph_error(name, "unknown source node name"));
        }
        let source = node_scalar(source, name)?;
        match source.into_int_value() {
            Some(integer) => node_index_from_integer(&integer, self.count, name),
            None => node_index_from_f64(source.materialize_f64(), self.count, name),
        }
        .map(|node| (node, false))
    }
}

fn graph_field<'a>(
    object: &'a ObjectInstance,
    table: &str,
    field: &str,
    name: &'static str,
) -> BuiltinResult<Option<&'a Value>> {
    let Some(Value::Object(table_value)) = object.property(table) else {
        return Ok(None);
    };
    let variables = crate::builtins::table::table_variables_ref(table_value)
        .map_err(|error| graph_error(name, format!("invalid {table} table: {error}")))?;
    Ok(variables.and_then(|variables| variables.fields.get(field)))
}

fn name_len(value: &Value, name: &'static str) -> BuiltinResult<usize> {
    match value {
        Value::String(_) => Ok(1),
        Value::StringArray(value) if is_vector_shape(&value.shape) => Ok(value.data().len()),
        Value::CharArray(value) => Ok(value.rows),
        Value::Cell(value) if is_vector_shape(&value.shape) => Ok(value.data().len()),
        _ => Err(graph_error(
            name,
            "expected a string, character or cell array of node names",
        )),
    }
}

fn name_at<'a>(value: &'a Value, node: usize, name: &'static str) -> BuiltinResult<GraphName<'a>> {
    let label = match value {
        Value::String(value) => value.as_str().map(GraphName::Utf8),
        Value::StringArray(value) => value.data()[node].as_str().map(GraphName::Utf8),
        Value::CharArray(value) => return GraphName::char_row(value, node, value.rows != 1, name),
        Value::Cell(value) => GraphName::scalar(&value.data()[node], name)?,
        _ => None,
    };
    label.ok_or_else(|| graph_error(name, "graph node names must be nonmissing text"))
}

fn endpoint_rows(value: &Value, name: &'static str) -> BuiltinResult<usize> {
    match value {
        Value::Tensor(value) if value.shape().len() == 2 && value.shape()[1] == 2 => {
            Ok(value.shape()[0])
        }
        Value::StringArray(value)
            if value.shape.len() == 2
                && value.cols == 2
                && value.shape[0] == value.rows
                && value.shape[1] == 2 =>
        {
            Ok(value.rows)
        }
        _ => Err(graph_error(
            name,
            "Edges.EndNodes must be an m-by-2 numeric or string array",
        )),
    }
}

fn numeric_len(value: &Value) -> Option<usize> {
    match value {
        Value::Num(_) | Value::Int(_) | Value::Bool(_) => Some(1),
        Value::Tensor(value) if is_vector_shape(value.shape()) => Some(value.len()),
        Value::LogicalArray(value) if is_vector_shape(&value.shape) => Some(value.len()),
        _ => None,
    }
}

fn numeric_at(value: &Value, index: usize) -> Option<NumericScalar> {
    match value {
        Value::Num(value) if index == 0 => Some(NumericScalar::F64(*value)),
        Value::Int(value) if index == 0 => Some(value.clone().into()),
        Value::Bool(value) if index == 0 => Some(NumericScalar::F64(f64::from(u8::from(*value)))),
        Value::Tensor(value) => value.numeric_value_at(index),
        Value::LogicalArray(value) => value
            .data
            .get(index)
            .map(|&value| NumericScalar::F64(f64::from(u8::from(value != 0)))),
        _ => None,
    }
}

fn count_scalar(value: &Value, name: &'static str) -> BuiltinResult<usize> {
    let count = node_scalar(value, name)?;
    if let Some(integer) = count.into_int_value() {
        return super::super::parsing::parse_nonnegative_integer(&integer, name);
    }
    let count = count.materialize_f64();
    if count.is_finite()
        && count >= 0.0
        && count.fract() == 0.0
        && count <= usize::MAX as f64
        && !(usize::BITS == 64 && count == usize::MAX as f64)
    {
        Ok(count as usize)
    } else {
        Err(graph_error(
            name,
            "expected a nonnegative integer node count",
        ))
    }
}

fn node_scalar(value: &Value, name: &'static str) -> BuiltinResult<NumericScalar> {
    if numeric_len(value) == Some(1) {
        if let Some(value) = numeric_at(value, 0) {
            return Ok(value);
        }
    }
    Err(graph_error(name, "expected a scalar node index or name"))
}

pub(in crate::builtins::graph::domain) fn radius(
    value: &Value,
    name: &'static str,
) -> BuiltinResult<f64> {
    if numeric_len(value) != Some(1) {
        return Err(graph_error(name, "radius must be a real numeric scalar"));
    }
    let limit = exact_double(
        numeric_at(value, 0).ok_or_else(|| graph_error(name, "invalid radius"))?,
        name,
    )?;
    if limit.is_nan() {
        return Err(graph_error(name, "radius must not be NaN"));
    }
    Ok(limit)
}

fn exact_double(value: NumericScalar, name: &'static str) -> BuiltinResult<f64> {
    if let Some(integer) = value.into_int_value() {
        if !crate::builtins::common::validation::integer_is_exact_f64(&integer) {
            return Err(graph_error(
                name,
                "integer weight or radius is not exactly representable as double",
            ));
        }
    }
    Ok(value.materialize_f64())
}
