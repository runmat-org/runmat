//! Predictor layouts: numeric matrices and tables with continuous and
//! categorical predictors, encoded column by column.
//!
//! Continuous columns hold their values. Categorical columns hold the
//! zero-based level code (NaN for a missing value). Levels come from the
//! predictor data (`X`, or `CustomSyntheticData` when there is no `X`). A
//! query level not present in that data takes the code one past the last
//! level.

use runmat_value::{Tensor, Value};

use super::{call, invalid};
use crate::builtins::table::{
    is_table_value, select_rows, table_from_columns, table_variable_names_from_object,
    table_variables,
};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Continuous,
    Categorical,
}

/// One predictor layout shared by X, synthetic data and query points.
#[derive(Clone, Debug)]
pub(super) struct Schema {
    pub names: Vec<String>,
    pub kinds: Vec<Kind>,
    pub table: bool,
    /// Single precision per column (matrix: all columns share it).
    pub single: Vec<bool>,
    /// Level labels of categorical columns.
    pub levels: Vec<Vec<String>>,
    /// Numeric value of each level for matrix columns.
    pub level_values: Vec<Vec<f64>>,
    /// Table variable that supplies each categorical level, and the row of
    /// that variable holding each level.
    pub sources: Vec<Option<Value>>,
    pub level_rows: Vec<Vec<usize>>,
}

impl Schema {
    pub(super) fn len(&self) -> usize {
        self.kinds.len()
    }

    pub(super) fn has_categorical(&self) -> bool {
        self.kinds.contains(&Kind::Categorical)
    }

    pub(super) fn categorical_indices(&self) -> Vec<usize> {
        (0..self.len())
            .filter(|&column| self.kinds[column] == Kind::Categorical)
            .collect()
    }

    /// Label of a level code; codes past the last level are query-only.
    pub(super) fn level_label(&self, column: usize, code: f64) -> String {
        let levels = &self.levels[column];
        let index = code as usize;
        levels
            .get(index)
            .cloned()
            .unwrap_or_else(|| "<other>".to_string())
    }
}

/// Encoded observations, column-major.
#[derive(Clone, Debug)]
pub(super) struct Block {
    pub rows: usize,
    pub columns: Vec<Vec<f64>>,
}

impl Block {
    pub(super) fn row(&self, row: usize) -> Vec<f64> {
        self.columns.iter().map(|column| column[row]).collect()
    }

    pub(super) fn select(&self, rows: &[usize]) -> Block {
        Block {
            rows: rows.len(),
            columns: self
                .columns
                .iter()
                .map(|column| rows.iter().map(|&row| column[row]).collect())
                .collect(),
        }
    }

    pub(super) fn complete_rows(&self) -> Vec<usize> {
        (0..self.rows)
            .filter(|&row| self.columns.iter().all(|column| !column[row].is_nan()))
            .collect()
    }
}

/// How `CategoricalPredictors` was given.
pub(super) enum CategoricalSpec {
    /// Infer from the data: table variable types; matrices are continuous.
    Infer,
    /// One flag per predictor.
    Flags(Vec<bool>),
}

/// Admit the predictor data that defines the layout and encode its rows.
pub(super) async fn admit(
    runtime: &RuntimeContext,
    data: &Value,
    spec: &CategoricalSpec,
    label: &str,
) -> BuiltinResult<(Schema, Block)> {
    reject_sparse(data, label)?;
    if is_table_value(data) {
        return admit_table(runtime, data, spec, label).await;
    }
    let (rows, cols, values, single) = numeric_matrix(runtime, data, label).await?;
    let flags = match spec {
        CategoricalSpec::Infer => vec![false; cols],
        CategoricalSpec::Flags(flags) => {
            if flags.len() != cols {
                return Err(invalid(format!(
                    "CategoricalPredictors does not match the {cols} predictors of {label}"
                )));
            }
            flags.clone()
        }
    };
    let mut schema = Schema {
        names: (1..=cols).map(|index| format!("x{index}")).collect(),
        kinds: Vec::with_capacity(cols),
        table: false,
        single: vec![single; cols],
        levels: vec![Vec::new(); cols],
        level_values: vec![Vec::new(); cols],
        sources: vec![None; cols],
        level_rows: vec![Vec::new(); cols],
    };
    let mut columns = Vec::with_capacity(cols);
    for (column, categorical) in flags.into_iter().enumerate() {
        let data = values[column * rows..(column + 1) * rows].to_vec();
        if categorical {
            let mut levels: Vec<f64> = data.iter().copied().filter(|v| !v.is_nan()).collect();
            levels.sort_by(f64::total_cmp);
            levels.dedup();
            let codes = data
                .iter()
                .map(|value| level_code(&levels, *value))
                .collect();
            schema.levels[column] = levels.iter().map(|value| format_level(*value)).collect();
            schema.level_values[column] = levels;
            schema.kinds.push(Kind::Categorical);
            columns.push(codes);
        } else {
            schema.kinds.push(Kind::Continuous);
            columns.push(data);
        }
    }
    Ok((schema, Block { rows, columns }))
}

async fn admit_table(
    runtime: &RuntimeContext,
    data: &Value,
    spec: &CategoricalSpec,
    label: &str,
) -> BuiltinResult<(Schema, Block)> {
    let Value::Object(object) = data else {
        unreachable!("admitted table")
    };
    let names = table_variable_names_from_object(object)?;
    let variables = table_variables(object)?;
    let count = names.len();
    if let CategoricalSpec::Flags(flags) = spec {
        if flags.len() != count {
            return Err(invalid(format!(
                "CategoricalPredictors does not match the {count} predictors of {label}"
            )));
        }
    }
    let mut schema = Schema {
        names: names.clone(),
        kinds: Vec::with_capacity(count),
        table: true,
        single: vec![false; count],
        levels: vec![Vec::new(); count],
        level_values: vec![Vec::new(); count],
        sources: vec![None; count],
        level_rows: vec![Vec::new(); count],
    };
    let mut columns = Vec::with_capacity(count);
    let mut rows = None;
    for (column, name) in names.iter().enumerate() {
        let variable = variables
            .fields
            .get(name)
            .ok_or_else(|| invalid(format!("{label} has no variable '{name}'")))?;
        let forced = matches!(spec, CategoricalSpec::Flags(flags) if flags[column]);
        let categorical = forced || is_categorical_type(variable)?;
        let encoded = if categorical {
            let keys = level_keys(runtime, variable).await?;
            let mut levels: Vec<String> = keys.iter().flatten().cloned().collect();
            levels.sort();
            levels.dedup();
            let level_rows = levels
                .iter()
                .map(|level| {
                    keys.iter()
                        .position(|key| key.as_deref() == Some(level.as_str()))
                        .expect("level occurs")
                })
                .collect();
            let codes = keys
                .iter()
                .map(|key| match key {
                    Some(key) => levels
                        .iter()
                        .position(|level| level == key)
                        .map_or(f64::NAN, |code| code as f64),
                    None => f64::NAN,
                })
                .collect::<Vec<_>>();
            schema.level_values[column] = numeric_levels(variable, &levels);
            schema.levels[column] = levels;
            schema.level_rows[column] = level_rows;
            schema.sources[column] = Some(variable.clone());
            schema.kinds.push(Kind::Categorical);
            codes
        } else {
            let (n, cols, values, single) = numeric_matrix(runtime, variable, label).await?;
            if cols != 1 {
                return Err(invalid(format!(
                    "{label} variable '{name}' must have one column"
                )));
            }
            let _ = n;
            schema.single[column] = single;
            schema.kinds.push(Kind::Continuous);
            values
        };
        if *rows.get_or_insert(encoded.len()) != encoded.len() {
            return Err(invalid(format!("{label} variables differ in height")));
        }
        columns.push(encoded);
    }
    Ok((
        schema,
        Block {
            rows: rows.unwrap_or(0),
            columns,
        },
    ))
}

/// Encode data in an admitted layout (custom data of the same form, or a
/// query point). Levels outside the layout take the code past the last level
/// when `allow_new_levels` is set.
pub(super) async fn encode(
    runtime: &RuntimeContext,
    schema: &Schema,
    data: &Value,
    label: &str,
    allow_new_levels: bool,
) -> BuiltinResult<Block> {
    reject_sparse(data, label)?;
    let unknown = |column: usize| -> BuiltinResult<f64> {
        if allow_new_levels {
            Ok(schema.levels[column].len() as f64)
        } else {
            Err(invalid(format!(
                "{label} has a category of predictor '{}' that the predictor data does not have",
                schema.names[column]
            )))
        }
    };
    if schema.table {
        if !is_table_value(data) {
            return Err(invalid(format!(
                "{label} must be a table like the predictor data"
            )));
        }
        let Value::Object(object) = data else {
            unreachable!("admitted table")
        };
        let names = table_variable_names_from_object(object)?;
        if names != schema.names {
            return Err(invalid(format!(
                "{label} must have the predictor variables of the predictor data, in the same order"
            )));
        }
        let variables = table_variables(object)?;
        let mut columns = Vec::with_capacity(schema.len());
        for (column, name) in names.iter().enumerate() {
            let variable = variables.fields.get(name).expect("named variable");
            let encoded = match schema.kinds[column] {
                Kind::Continuous => numeric_matrix(runtime, variable, label).await?.2,
                Kind::Categorical => {
                    let mut codes = Vec::new();
                    for key in level_keys(runtime, variable).await? {
                        codes.push(match key {
                            None => f64::NAN,
                            Some(key) => match schema.levels[column].iter().position(|l| *l == key)
                            {
                                Some(code) => code as f64,
                                None => unknown(column)?,
                            },
                        });
                    }
                    codes
                }
            };
            columns.push(encoded);
        }
        let rows = columns.first().map_or(0, Vec::len);
        return Ok(Block { rows, columns });
    }
    if is_table_value(data) {
        return Err(invalid(format!(
            "{label} must be a numeric matrix like the predictor data"
        )));
    }
    let (rows, cols, values, _) = numeric_matrix(runtime, data, label).await?;
    if cols != schema.len() {
        return Err(invalid(format!(
            "{label} must have {} columns, one per predictor",
            schema.len()
        )));
    }
    let mut columns = Vec::with_capacity(cols);
    for column in 0..cols {
        let data = &values[column * rows..(column + 1) * rows];
        columns.push(match schema.kinds[column] {
            Kind::Continuous => data.to_vec(),
            Kind::Categorical => {
                let mut codes = Vec::with_capacity(rows);
                for value in data {
                    codes.push(if value.is_nan() {
                        f64::NAN
                    } else {
                        match schema.level_values[column].iter().position(|l| l == value) {
                            Some(code) => code as f64,
                            None => unknown(column)?,
                        }
                    });
                }
                codes
            }
        });
    }
    Ok(Block { rows, columns })
}

/// Rebuild data in the layout's form from encoded rows.
pub(super) async fn decode(
    runtime: &RuntimeContext,
    schema: &Schema,
    block: &Block,
) -> BuiltinResult<Value> {
    if !schema.table {
        let mut data = Vec::with_capacity(block.rows * schema.len());
        for (column, values) in block.columns.iter().enumerate() {
            match schema.kinds[column] {
                Kind::Continuous => data.extend_from_slice(values),
                Kind::Categorical => data.extend(values.iter().map(|code| {
                    schema.level_values[column]
                        .get(*code as usize)
                        .copied()
                        .unwrap_or(f64::NAN)
                })),
            }
        }
        let tensor =
            Value::Tensor(Tensor::new(data, vec![block.rows, schema.len()]).map_err(invalid)?);
        return if schema.single.first().copied().unwrap_or(false) {
            call(runtime, "single", &[tensor]).await
        } else {
            Ok(tensor)
        };
    }
    let mut variables = Vec::with_capacity(schema.len());
    for (column, values) in block.columns.iter().enumerate() {
        variables.push(match schema.kinds[column] {
            Kind::Continuous => {
                let tensor = Value::Tensor(
                    Tensor::new(values.clone(), vec![block.rows, 1]).map_err(invalid)?,
                );
                if schema.single[column] {
                    call(runtime, "single", &[tensor]).await?
                } else {
                    tensor
                }
            }
            Kind::Categorical => {
                let rows = values
                    .iter()
                    .map(|code| schema.level_rows[column][*code as usize])
                    .collect::<Vec<_>>();
                let source = schema.sources[column].as_ref().expect("table source");
                select_rows(source, &rows)?
            }
        });
    }
    table_from_columns(schema.names.clone(), variables)
}

/// Resolve `CategoricalPredictors` against the predictor names.
pub(super) async fn categorical_spec(
    runtime: &RuntimeContext,
    value: Option<&Value>,
    names: &[String],
) -> BuiltinResult<CategoricalSpec> {
    let Some(value) = value else {
        return Ok(CategoricalSpec::Infer);
    };
    let count = names.len();
    if let Some(text) = text_scalar(value) {
        if text.eq_ignore_ascii_case("all") {
            return Ok(CategoricalSpec::Flags(vec![true; count]));
        }
    }
    match value {
        Value::Bool(_) | Value::LogicalArray(_) => {
            let (_, _, flags, _) = numeric_matrix(runtime, value, "CategoricalPredictors").await?;
            if flags.len() != count {
                return Err(invalid(format!(
                    "a logical CategoricalPredictors must have {count} elements"
                )));
            }
            Ok(CategoricalSpec::Flags(
                flags.iter().map(|v| *v != 0.0).collect(),
            ))
        }
        Value::Num(_) | Value::Int(_) | Value::Tensor(_) => {
            let (_, _, indices, _) =
                numeric_matrix(runtime, value, "CategoricalPredictors").await?;
            let mut flags = vec![false; count];
            for index in indices {
                if !(index.fract() == 0.0 && index >= 1.0 && index as usize <= count) {
                    return Err(invalid(format!(
                        "CategoricalPredictors indices must be integers from 1 to {count}"
                    )));
                }
                flags[index as usize - 1] = true;
            }
            Ok(CategoricalSpec::Flags(flags))
        }
        _ => {
            let keys = level_keys(runtime, value).await?;
            let mut flags = vec![false; count];
            for key in keys {
                let key = key.unwrap_or_default();
                let key = key.trim_end();
                let index = names.iter().position(|name| name == key).ok_or_else(|| {
                    invalid(format!(
                        "CategoricalPredictors names an unknown predictor '{key}'"
                    ))
                })?;
                flags[index] = true;
            }
            Ok(CategoricalSpec::Flags(flags))
        }
    }
}

/// The text of each element (one per row for char matrices); None for missing.
pub(super) async fn level_keys(
    runtime: &RuntimeContext,
    value: &Value,
) -> BuiltinResult<Vec<Option<String>>> {
    let strings = call(runtime, "string", std::slice::from_ref(value)).await?;
    match strings {
        Value::String(element) => Ok(vec![element.as_str().map(str::to_string)]),
        Value::StringArray(array) => Ok(array
            .data()
            .iter()
            .map(|element| element.as_str().map(str::to_string))
            .collect()),
        _ => Err(invalid("labels must convert to text")),
    }
}

fn is_categorical_type(value: &Value) -> BuiltinResult<bool> {
    Ok(match value {
        Value::Bool(_)
        | Value::LogicalArray(_)
        | Value::String(_)
        | Value::StringArray(_)
        | Value::CharArray(_)
        | Value::Cell(_) => true,
        Value::Object(object) if object.class_name().display_name() == "categorical" => {
            if matches!(object.properties().get("Ordinal"), Some(Value::Bool(true))) {
                return Err(invalid("ordinal categorical predictors are not supported"));
            }
            true
        }
        _ => false,
    })
}

fn numeric_levels(variable: &Value, levels: &[String]) -> Vec<f64> {
    match variable {
        Value::Bool(_) | Value::LogicalArray(_) => levels
            .iter()
            .map(|level| if level == "true" { 1.0 } else { 0.0 })
            .collect(),
        _ => levels
            .iter()
            .map(|level| level.parse().unwrap_or(f64::NAN))
            .collect(),
    }
}

fn level_code(levels: &[f64], value: f64) -> f64 {
    if value.is_nan() {
        return f64::NAN;
    }
    levels
        .iter()
        .position(|level| *level == value)
        .map_or(f64::NAN, |code| code as f64)
}

fn format_level(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        format!("{}", value as i64)
    } else {
        format!("{value}")
    }
}

fn text_scalar(value: &Value) -> Option<String> {
    match value {
        Value::String(element) => element.as_str().map(str::to_string),
        Value::CharArray(_) => crate::builtins::common::random_args::keyword_of(value).ok()?,
        _ => None,
    }
}

fn reject_sparse(value: &Value, label: &str) -> BuiltinResult<()> {
    if matches!(value, Value::SparseTensor(_)) {
        return Err(invalid(format!("{label} must not be sparse")));
    }
    Ok(())
}

/// Read a real numeric or logical matrix as doubles (column-major).
pub(super) async fn numeric_matrix(
    runtime: &RuntimeContext,
    value: &Value,
    label: &str,
) -> BuiltinResult<(usize, usize, Vec<f64>, bool)> {
    let class = call(runtime, "class", std::slice::from_ref(value)).await?;
    let single =
        crate::builtins::common::random_args::keyword_of(&class)?.as_deref() == Some("single");
    match value {
        Value::Num(_)
        | Value::Int(_)
        | Value::Bool(_)
        | Value::Tensor(_)
        | Value::LogicalArray(_) => {}
        _ => {
            return Err(invalid(format!(
                "{label} must be a real numeric matrix or a table"
            )))
        }
    }
    let doubled = call(runtime, "double", std::slice::from_ref(value)).await?;
    match doubled {
        Value::Num(number) => Ok((1, 1, vec![number], single)),
        Value::Tensor(tensor) => {
            let shape = tensor.shape();
            if shape.len() > 2 {
                return Err(invalid(format!("{label} must be a 2-D matrix")));
            }
            let rows = shape.first().copied().unwrap_or(0);
            let cols = shape.get(1).copied().unwrap_or(1);
            let data = tensor
                .as_f64_slice()
                .map(<[f64]>::to_vec)
                .ok_or_else(|| invalid(format!("{label} has no host double data")))?;
            Ok((rows, cols, data, single))
        }
        _ => Err(invalid(format!("{label} must be a real numeric matrix"))),
    }
}
