//! The `Portfolio` class: its documented properties, the hidden solver
//! settings, and the conversion between an object and the typed state that
//! the methods edit.

use runmat_types::standard;
use runmat_value::{CellArray, StructValue, Tensor, Value};

use super::{call, invalid};
use crate::class_registry::model_class::{ModelClass, ModelDisplay};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// Public properties in the order MATLAB displays them.
pub(super) const DISPLAYED: [&str; 34] = [
    "BuyCost",
    "SellCost",
    "RiskFreeRate",
    "AssetMean",
    "AssetCovar",
    "TrackingError",
    "TrackingPort",
    "Turnover",
    "BuyTurnover",
    "SellTurnover",
    "Name",
    "NumAssets",
    "AssetList",
    "InitPort",
    "AInequality",
    "bInequality",
    "AEquality",
    "bEquality",
    "LowerBound",
    "UpperBound",
    "LowerBudget",
    "UpperBudget",
    "GroupMatrix",
    "LowerGroup",
    "UpperGroup",
    "GroupA",
    "GroupB",
    "LowerRatio",
    "UpperRatio",
    "MinNumAssets",
    "MaxNumAssets",
    "ConditionalBudgetThreshold",
    "ConditionalUpperBudget",
    "BoundType",
];

/// Hidden public properties: solver choices and asset-list defaults.
pub(super) const HIDDEN: [&str; 6] = [
    "solverType",
    "solverOptions",
    "solverTypeMINLP",
    "solverOptionsMINLP",
    "defaultforAssetList",
    "uppercaseAssetList",
];

pub(super) static CLASS: ModelClass = ModelClass {
    class: standard::PORTFOLIO,
    hidden: &HIDDEN,
    settable: true,
    methods: &super::METHODS,
    display: ModelDisplay::Properties,
};

/// Column-major real matrix.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub(super) fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }
    pub(super) fn at(&self, r: usize, c: usize) -> f64 {
        self.data[r + c * self.rows]
    }
    pub(super) fn set(&mut self, r: usize, c: usize, v: f64) {
        self.data[r + c * self.rows] = v;
    }
    pub(super) fn row(&self, r: usize) -> Vec<f64> {
        (0..self.cols).map(|c| self.at(r, c)).collect()
    }
    pub(super) fn col(&self, c: usize) -> &[f64] {
        &self.data[c * self.rows..(c + 1) * self.rows]
    }
    pub(super) fn from_cols(rows: usize, cols: &[Vec<f64>]) -> Self {
        let mut data = Vec::with_capacity(rows * cols.len());
        for col in cols {
            data.extend_from_slice(col);
        }
        Self {
            rows,
            cols: cols.len(),
            data,
        }
    }
    pub(super) fn value(&self) -> BuiltinResult<Value> {
        Ok(Value::Tensor(
            Tensor::new(self.data.clone(), vec![self.rows, self.cols]).map_err(invalid)?,
        ))
    }
    pub(super) fn vstack(&self, other: &Mat) -> Mat {
        let rows = self.rows + other.rows;
        let mut out = Mat::zeros(rows, self.cols);
        for c in 0..self.cols {
            for r in 0..self.rows {
                out.set(r, c, self.at(r, c));
            }
            for r in 0..other.rows {
                out.set(self.rows + r, c, other.at(r, c));
            }
        }
        out
    }
}

pub(super) fn column(values: &[f64]) -> BuiltinResult<Value> {
    Ok(Value::Tensor(
        Tensor::new(values.to_vec(), vec![values.len(), 1]).map_err(invalid)?,
    ))
}

pub(super) fn row_value(values: &[f64]) -> BuiltinResult<Value> {
    Ok(Value::Tensor(
        Tensor::new(values.to_vec(), vec![1, values.len()]).map_err(invalid)?,
    ))
}

pub(super) fn empty() -> Value {
    Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty tensor"))
}

pub(super) fn is_empty(value: &Value) -> bool {
    match value {
        Value::Tensor(t) => t.len() == 0,
        Value::LogicalArray(a) => a.data.is_empty(),
        Value::Cell(c) => c.data().is_empty(),
        Value::CharArray(c) => c.rows * c.cols == 0,
        Value::StringArray(s) => s.data().is_empty(),
        _ => false,
    }
}

/// Typed Portfolio state. `None` is an unset (empty) property.
#[derive(Clone, Debug)]
pub(super) struct Port {
    pub name: Option<Value>,
    pub num_assets: Option<usize>,
    pub asset_list: Option<Vec<String>>,
    pub init_port: Option<Vec<f64>>,
    pub asset_mean: Option<Vec<f64>>,
    pub asset_covar: Option<Mat>,
    pub risk_free_rate: Option<f64>,
    pub buy_cost: Option<Vec<f64>>,
    pub sell_cost: Option<Vec<f64>>,
    pub a_inequality: Option<Mat>,
    pub b_inequality: Option<Vec<f64>>,
    pub a_equality: Option<Mat>,
    pub b_equality: Option<Vec<f64>>,
    pub lower_bound: Option<Vec<f64>>,
    pub upper_bound: Option<Vec<f64>>,
    pub lower_budget: Option<f64>,
    pub upper_budget: Option<f64>,
    pub group_matrix: Option<Mat>,
    pub lower_group: Option<Vec<f64>>,
    pub upper_group: Option<Vec<f64>>,
    pub group_a: Option<Mat>,
    pub group_b: Option<Mat>,
    pub lower_ratio: Option<Vec<f64>>,
    pub upper_ratio: Option<Vec<f64>>,
    pub tracking_error: Option<f64>,
    pub tracking_port: Option<Vec<f64>>,
    pub turnover: Option<f64>,
    pub buy_turnover: Option<f64>,
    pub sell_turnover: Option<f64>,
    pub min_num_assets: Option<f64>,
    pub max_num_assets: Option<f64>,
    pub cond_threshold: Option<Vec<f64>>,
    pub cond_upper_budget: Option<f64>,
    /// `true` marks a conditional (semicontinuous) asset.
    pub bound_type: Option<Vec<bool>>,
    pub solver_type: String,
    pub solver_options: Value,
    pub solver_type_minlp: String,
    pub solver_options_minlp: Value,
    pub default_asset_prefix: String,
    pub uppercase_asset_list: bool,
}

impl Port {
    pub(super) fn new() -> Self {
        Self {
            solver_type: "quadprog".into(),
            solver_options: empty(),
            solver_type_minlp: "OuterApproximation".into(),
            solver_options_minlp: super::solver::default_minlp_options(),
            default_asset_prefix: "Asset".into(),
            uppercase_asset_list: false,
            name: None,
            num_assets: None,
            asset_list: None,
            init_port: None,
            asset_mean: None,
            asset_covar: None,
            risk_free_rate: None,
            buy_cost: None,
            sell_cost: None,
            a_inequality: None,
            b_inequality: None,
            a_equality: None,
            b_equality: None,
            lower_bound: None,
            upper_bound: None,
            lower_budget: None,
            upper_budget: None,
            group_matrix: None,
            lower_group: None,
            upper_group: None,
            group_a: None,
            group_b: None,
            lower_ratio: None,
            upper_ratio: None,
            tracking_error: None,
            tracking_port: None,
            turnover: None,
            buy_turnover: None,
            sell_turnover: None,
            min_num_assets: None,
            max_num_assets: None,
            cond_threshold: None,
            cond_upper_budget: None,
            bound_type: None,
        }
    }

    /// Asset count, failing when no property establishes it.
    pub(super) fn n(&self) -> BuiltinResult<usize> {
        self.num_assets.ok_or_else(|| {
            invalid("NumAssets is not set; set the asset moments or NumAssets first")
        })
    }

    pub(super) fn has_bounds_conditional(&self) -> bool {
        self.bound_type
            .as_ref()
            .is_some_and(|types| types.iter().any(|c| *c))
    }

    pub(super) fn init(&self, n: usize) -> Vec<f64> {
        self.init_port.clone().unwrap_or_else(|| vec![0.0; n])
    }

    pub(super) fn has_costs(&self) -> bool {
        let nonzero =
            |v: &Option<Vec<f64>>| v.as_ref().is_some_and(|v| v.iter().any(|c| *c != 0.0));
        nonzero(&self.buy_cost) || nonzero(&self.sell_cost)
    }

    pub(super) async fn read(runtime: &RuntimeContext, object: &Value) -> BuiltinResult<Self> {
        let Value::Object(instance) = object else {
            return Err(invalid("expected a Portfolio object"));
        };
        if !instance.class_name().is(standard::PORTFOLIO) {
            return Err(invalid("expected a Portfolio object"));
        }
        let get = |name: &str| -> BuiltinResult<Value> {
            instance
                .property(name)
                .cloned()
                .ok_or_else(|| invalid(format!("the Portfolio object has no {name} property")))
        };
        let mut port = Port::new();
        port.name = Some(get("Name")?).filter(|v| !is_empty(v));
        port.num_assets = scalar(&get("NumAssets")?, "NumAssets")?.map(|v| v as usize);
        port.asset_list = texts(runtime, &get("AssetList")?).await?;
        port.init_port = vector(&get("InitPort")?, "InitPort")?;
        port.asset_mean = vector(&get("AssetMean")?, "AssetMean")?;
        port.asset_covar = matrix(&get("AssetCovar")?, "AssetCovar")?;
        port.risk_free_rate = scalar(&get("RiskFreeRate")?, "RiskFreeRate")?;
        port.buy_cost = vector(&get("BuyCost")?, "BuyCost")?;
        port.sell_cost = vector(&get("SellCost")?, "SellCost")?;
        port.a_inequality = matrix(&get("AInequality")?, "AInequality")?;
        port.b_inequality = vector(&get("bInequality")?, "bInequality")?;
        port.a_equality = matrix(&get("AEquality")?, "AEquality")?;
        port.b_equality = vector(&get("bEquality")?, "bEquality")?;
        port.lower_bound = vector(&get("LowerBound")?, "LowerBound")?;
        port.upper_bound = vector(&get("UpperBound")?, "UpperBound")?;
        port.lower_budget = scalar(&get("LowerBudget")?, "LowerBudget")?;
        port.upper_budget = scalar(&get("UpperBudget")?, "UpperBudget")?;
        port.group_matrix = matrix(&get("GroupMatrix")?, "GroupMatrix")?;
        port.lower_group = vector(&get("LowerGroup")?, "LowerGroup")?;
        port.upper_group = vector(&get("UpperGroup")?, "UpperGroup")?;
        port.group_a = matrix(&get("GroupA")?, "GroupA")?;
        port.group_b = matrix(&get("GroupB")?, "GroupB")?;
        port.lower_ratio = vector(&get("LowerRatio")?, "LowerRatio")?;
        port.upper_ratio = vector(&get("UpperRatio")?, "UpperRatio")?;
        port.tracking_error = scalar(&get("TrackingError")?, "TrackingError")?;
        port.tracking_port = vector(&get("TrackingPort")?, "TrackingPort")?;
        port.turnover = scalar(&get("Turnover")?, "Turnover")?;
        port.buy_turnover = scalar(&get("BuyTurnover")?, "BuyTurnover")?;
        port.sell_turnover = scalar(&get("SellTurnover")?, "SellTurnover")?;
        port.min_num_assets = scalar(&get("MinNumAssets")?, "MinNumAssets")?;
        port.max_num_assets = scalar(&get("MaxNumAssets")?, "MaxNumAssets")?;
        port.cond_threshold = vector(
            &get("ConditionalBudgetThreshold")?,
            "ConditionalBudgetThreshold",
        )?;
        port.cond_upper_budget = scalar(&get("ConditionalUpperBudget")?, "ConditionalUpperBudget")?;
        port.bound_type = bound_types(runtime, &get("BoundType")?).await?;
        port.solver_type = text(&get("solverType")?)?.unwrap_or_else(|| "quadprog".into());
        port.solver_options = get("solverOptions")?;
        port.solver_type_minlp =
            text(&get("solverTypeMINLP")?)?.unwrap_or_else(|| "OuterApproximation".into());
        port.solver_options_minlp = get("solverOptionsMINLP")?;
        port.default_asset_prefix =
            text(&get("defaultforAssetList")?)?.unwrap_or_else(|| "Asset".into());
        port.uppercase_asset_list = matches!(get("uppercaseAssetList")?, Value::Bool(true));
        Ok(port)
    }

    pub(super) async fn build(&self, runtime: &RuntimeContext) -> BuiltinResult<Value> {
        let opt_col = |v: &Option<Vec<f64>>| -> BuiltinResult<Value> {
            v.as_ref().map_or_else(|| Ok(empty()), |v| column(v))
        };
        let opt_mat = |m: &Option<Mat>| -> BuiltinResult<Value> {
            m.as_ref().map_or_else(|| Ok(empty()), Mat::value)
        };
        let opt_num = |v: Option<f64>| v.map_or_else(empty, Value::Num);
        let asset_list = match &self.asset_list {
            None => empty(),
            Some(names) => Value::Cell(
                CellArray::new(
                    names
                        .iter()
                        .map(|name| Value::CharArray(runmat_value::CharArray::new_row(name)))
                        .collect(),
                    1,
                    names.len(),
                )
                .map_err(invalid)?,
            ),
        };
        let bound_type = match &self.bound_type {
            None => empty(),
            Some(types) => {
                let labels: Vec<Value> = types
                    .iter()
                    .map(|c| {
                        Value::CharArray(runmat_value::CharArray::new_row(if *c {
                            "conditional"
                        } else {
                            "simple"
                        }))
                    })
                    .collect();
                let count = labels.len();
                let cells = Value::Cell(CellArray::new(labels, count, 1).map_err(invalid)?);
                let levels = Value::Cell(
                    CellArray::new(
                        vec![
                            Value::CharArray(runmat_value::CharArray::new_row("simple")),
                            Value::CharArray(runmat_value::CharArray::new_row("conditional")),
                        ],
                        1,
                        2,
                    )
                    .map_err(invalid)?,
                );
                call(runtime, "categorical", &[cells, levels]).await?
            }
        };
        let fields: Vec<(&str, Value)> = vec![
            ("BuyCost", opt_col(&self.buy_cost)?),
            ("SellCost", opt_col(&self.sell_cost)?),
            ("RiskFreeRate", opt_num(self.risk_free_rate)),
            ("AssetMean", opt_col(&self.asset_mean)?),
            ("AssetCovar", opt_mat(&self.asset_covar)?),
            ("TrackingError", opt_num(self.tracking_error)),
            ("TrackingPort", opt_col(&self.tracking_port)?),
            ("Turnover", opt_num(self.turnover)),
            ("BuyTurnover", opt_num(self.buy_turnover)),
            ("SellTurnover", opt_num(self.sell_turnover)),
            ("Name", self.name.clone().unwrap_or_else(empty)),
            ("NumAssets", opt_num(self.num_assets.map(|n| n as f64))),
            ("AssetList", asset_list),
            ("InitPort", opt_col(&self.init_port)?),
            ("AInequality", opt_mat(&self.a_inequality)?),
            ("bInequality", opt_col(&self.b_inequality)?),
            ("AEquality", opt_mat(&self.a_equality)?),
            ("bEquality", opt_col(&self.b_equality)?),
            ("LowerBound", opt_col(&self.lower_bound)?),
            ("UpperBound", opt_col(&self.upper_bound)?),
            ("LowerBudget", opt_num(self.lower_budget)),
            ("UpperBudget", opt_num(self.upper_budget)),
            ("GroupMatrix", opt_mat(&self.group_matrix)?),
            ("LowerGroup", opt_col(&self.lower_group)?),
            ("UpperGroup", opt_col(&self.upper_group)?),
            ("GroupA", opt_mat(&self.group_a)?),
            ("GroupB", opt_mat(&self.group_b)?),
            ("LowerRatio", opt_col(&self.lower_ratio)?),
            ("UpperRatio", opt_col(&self.upper_ratio)?),
            ("MinNumAssets", opt_num(self.min_num_assets)),
            ("MaxNumAssets", opt_num(self.max_num_assets)),
            ("ConditionalBudgetThreshold", opt_col(&self.cond_threshold)?),
            ("ConditionalUpperBudget", opt_num(self.cond_upper_budget)),
            ("BoundType", bound_type),
            ("solverType", char_value(&self.solver_type)),
            ("solverOptions", self.solver_options.clone()),
            ("solverTypeMINLP", char_value(&self.solver_type_minlp)),
            ("solverOptionsMINLP", self.solver_options_minlp.clone()),
            (
                "defaultforAssetList",
                char_value(&self.default_asset_prefix),
            ),
            ("uppercaseAssetList", Value::Bool(self.uppercase_asset_list)),
        ];
        let borrowed: Vec<(&str, &Value)> = fields.iter().map(|(n, v)| (*n, v)).collect();
        CLASS.construct(Some(runtime), &borrowed)
    }
}

pub(super) fn char_value(text: &str) -> Value {
    Value::CharArray(runmat_value::CharArray::new_row(text))
}

pub(super) fn struct_value(fields: Vec<(&str, Value)>) -> Value {
    Value::Struct(StructValue::from_fields_unbounded(
        fields.into_iter().map(|(k, v)| (k.to_string(), v)),
    ))
}

/// Real numeric data of a value as a column-major matrix.
pub(super) fn numeric(value: &Value, label: &str) -> BuiltinResult<Option<Mat>> {
    let m = numeric_with_missing(value, label)?;
    if m.as_ref()
        .is_some_and(|m| m.data.iter().any(|v| v.is_nan()))
    {
        return Err(invalid(format!("{label} must not contain NaN values")));
    }
    Ok(m)
}

/// Real numeric data where NaN marks a missing value (asset returns).
pub(super) fn numeric_with_missing(value: &Value, label: &str) -> BuiltinResult<Option<Mat>> {
    if is_empty(value) {
        return Ok(None);
    }
    let bad = || invalid(format!("{label} must be real numeric"));
    let (rows, cols, data) = match value {
        Value::Num(v) => (1, 1, vec![*v]),
        Value::Bool(_) | Value::Int(_) | Value::LogicalArray(_) | Value::Tensor(_) => {
            let t = crate::builtins::common::tensor::value_to_tensor(value).map_err(|_| bad())?;
            let shape = t.shape().to_vec();
            if shape.len() > 2 {
                return Err(invalid(format!("{label} must be a vector or matrix")));
            }
            let data = t.as_f64_slice().map(<[f64]>::to_vec).ok_or_else(bad)?;
            (
                shape.first().copied().unwrap_or(1),
                shape.get(1).copied().unwrap_or(1),
                data,
            )
        }
        _ => return Err(bad()),
    };
    Ok(Some(Mat { rows, cols, data }))
}

pub(super) fn matrix(value: &Value, label: &str) -> BuiltinResult<Option<Mat>> {
    numeric(value, label)
}

pub(super) fn vector(value: &Value, label: &str) -> BuiltinResult<Option<Vec<f64>>> {
    match numeric(value, label)? {
        None => Ok(None),
        Some(m) if m.rows == 1 || m.cols == 1 => Ok(Some(m.data)),
        Some(_) => Err(invalid(format!("{label} must be a vector"))),
    }
}

pub(super) fn scalar(value: &Value, label: &str) -> BuiltinResult<Option<f64>> {
    match numeric(value, label)? {
        None => Ok(None),
        Some(m) if m.data.len() == 1 => Ok(Some(m.data[0])),
        Some(_) => Err(invalid(format!("{label} must be a scalar"))),
    }
}

pub(super) fn text(value: &Value) -> BuiltinResult<Option<String>> {
    if is_empty(value) {
        return Ok(None);
    }
    crate::builtins::strings::core::compat::scalar_text(value, "Portfolio").map(Some)
}

/// A list of text values: char row, cellstr or string array. Character
/// matrices and categorical arrays go through `cellstr` first.
pub(super) fn text_list(value: &Value) -> BuiltinResult<Option<Vec<String>>> {
    if is_empty(value) {
        return Ok(None);
    }
    match value {
        Value::Cell(cells) => {
            let mut out = Vec::with_capacity(cells.data().len());
            for cell in cells.data().iter() {
                if is_empty(cell) {
                    continue;
                }
                out.push(text(cell)?.ok_or_else(|| invalid("asset names must be text"))?);
            }
            Ok(if out.is_empty() { None } else { Some(out) })
        }
        Value::StringArray(array) => Ok(Some(
            array
                .data()
                .iter()
                .map(|s| s.as_str().unwrap_or_default().to_string())
                .collect(),
        )),
        other => Ok(Some(vec![text(other)?.unwrap_or_default()])),
    }
}

async fn bound_types(runtime: &RuntimeContext, value: &Value) -> BuiltinResult<Option<Vec<bool>>> {
    if is_empty(value) {
        return Ok(None);
    }
    let labels = texts(runtime, value).await?.unwrap_or_default();
    labels
        .iter()
        .map(|label| parse_bound_type(label))
        .collect::<BuiltinResult<Vec<bool>>>()
        .map(Some)
}

pub(super) fn parse_bound_type(label: &str) -> BuiltinResult<bool> {
    match label.to_ascii_lowercase().as_str() {
        "simple" | "" => Ok(false),
        "conditional" => Ok(true),
        _ => Err(invalid(format!(
            "BoundType must be 'Simple' or 'Conditional', not '{label}'"
        ))),
    }
}

/// Text list from any text container, including character matrices and
/// categorical arrays (through `cellstr`).
pub(super) async fn texts(
    runtime: &RuntimeContext,
    value: &Value,
) -> BuiltinResult<Option<Vec<String>>> {
    match value {
        Value::Object(object) => {
            match crate::builtins::table::categorical_observation_labels(object) {
                Ok(labels) => Ok(Some(
                    labels.into_iter().map(Option::unwrap_or_default).collect(),
                )),
                Err(_) => text_list(&call(runtime, "cellstr", std::slice::from_ref(value)).await?),
            }
        }
        Value::CharArray(chars) if chars.rows > 1 => {
            text_list(&call(runtime, "cellstr", std::slice::from_ref(value)).await?)
        }
        other => text_list(other),
    }
}

/// A copy of a struct with one field replaced.
pub(super) fn struct_with(base: StructValue, key: &str, value: Value) -> StructValue {
    StructValue::from_fields_unbounded(base.field_names().map(|name| {
        let v = if name == key {
            value.clone()
        } else {
            base.fields.get(name).cloned().unwrap_or_else(empty)
        };
        (name.to_string(), v)
    }))
}
