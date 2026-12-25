//! Name-value admission for `lime` and `fit`.

use runmat_value::{StructValue, Tensor, Value};

use super::invalid;
use crate::builtins::common::random_args::keyword_of;
use crate::BuiltinResult;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModelType {
    Regression,
    Classification,
}

impl ModelType {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Regression => "regression",
            Self::Classification => "classification",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Locality {
    Global,
    Local,
}

impl Locality {
    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Local => "local",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SimpleKind {
    Linear,
    Tree,
}

/// The distance metric. `Default` resolves to euclidean for continuous data
/// and goodall3 for mixed data.
#[derive(Clone, Debug)]
pub(super) enum Distance {
    Default,
    Named(&'static str),
    Handle(Value),
}

const CONTINUOUS_METRICS: [&str; 9] = [
    "euclidean",
    "seuclidean",
    "mahalanobis",
    "cityblock",
    "minkowski",
    "chebychev",
    "cosine",
    "correlation",
    "spearman",
];
const MIXED_METRICS: [&str; 2] = ["goodall3", "ofd"];

/// Simple-model options that the object keeps and `fit` may override.
#[derive(Clone, Debug)]
pub(super) struct FitControls {
    pub distance: Distance,
    pub cov: Option<Value>,
    pub p: Option<f64>,
    pub scale: Option<Value>,
    pub kernel_width: f64,
    pub beta_tolerance: f64,
    pub simple: SimpleKind,
    pub num_neighbors: usize,
    pub num_synthetic: usize,
}

impl Default for FitControls {
    fn default() -> Self {
        Self {
            distance: Distance::Default,
            cov: None,
            p: None,
            scale: None,
            kernel_width: 0.75,
            beta_tolerance: 1e-4,
            simple: SimpleKind::Linear,
            num_neighbors: 1500,
            num_synthetic: 5000,
        }
    }
}

pub(super) struct ConstructArgs {
    pub blackbox: Value,
    pub x: Option<Value>,
    pub custom: Option<Value>,
    pub query: Option<Value>,
    pub num_important: Option<usize>,
    pub model_type: Option<ModelType>,
    pub locality: Locality,
    pub categorical: Option<Value>,
    pub controls: FitControls,
    pub num_synthetic_given: bool,
    pub num_neighbors_given: bool,
}

pub(super) struct FitArgs {
    pub query: Value,
    pub num_important: Option<usize>,
    pub controls: FitControls,
    pub num_neighbors_given: bool,
}

pub(super) fn parse_construct(mut args: Vec<Value>) -> BuiltinResult<ConstructArgs> {
    if args.is_empty() {
        return Err(invalid(
            "lime requires a black-box model or function handle",
        ));
    }
    let blackbox = args.remove(0);
    let mut x = None;
    if !args.is_empty() && name_of(&args[0])?.is_none() {
        x = Some(args.remove(0));
    }
    let mut parsed = ConstructArgs {
        blackbox,
        x,
        custom: None,
        query: None,
        num_important: None,
        model_type: None,
        locality: Locality::Global,
        categorical: None,
        controls: FitControls::default(),
        num_synthetic_given: false,
        num_neighbors_given: false,
    };
    for (name, value) in pairs(
        args,
        runmat_builtins::LIME_CATALOG_ENTRY.descriptor,
        1 + usize::from(parsed.x.is_some()),
    )? {
        match name.as_str() {
            "customsyntheticdata" => {
                if parsed.x.is_some() {
                    return Err(invalid("specify either X or CustomSyntheticData, not both"));
                }
                parsed.custom = Some(value)
            }
            "querypoint" => parsed.query = Some(value),
            "numimportantpredictors" => {
                parsed.num_important = Some(positive_integer(&value, "NumImportantPredictors")?)
            }
            "type" => {
                parsed.model_type = Some(match keyword(&value, "Type")?.as_str() {
                    "regression" => ModelType::Regression,
                    "classification" => ModelType::Classification,
                    _ => return Err(invalid("Type must be 'regression' or 'classification'")),
                })
            }
            "datalocality" => {
                parsed.locality = match keyword(&value, "DataLocality")?.as_str() {
                    "global" => Locality::Global,
                    "local" => Locality::Local,
                    _ => return Err(invalid("DataLocality must be 'global' or 'local'")),
                }
            }
            "categoricalpredictors" => parsed.categorical = Some(value),
            other => {
                if other == "numsyntheticdata" {
                    parsed.num_synthetic_given = true;
                }
                if other == "numneighbors" {
                    parsed.num_neighbors_given = true;
                }
                if !apply_control(&mut parsed.controls, other, &value)? {
                    return Err(unknown_name(&name));
                }
            }
        }
    }
    if parsed.query.is_some() != parsed.num_important.is_some() {
        return Err(invalid(
            "specify QueryPoint and NumImportantPredictors together to fit a simple model",
        ));
    }
    if parsed.custom.is_some() && parsed.num_synthetic_given {
        return Err(invalid(
            "NumSyntheticData does not apply when CustomSyntheticData is specified",
        ));
    }
    if parsed.custom.is_some() && parsed.locality == Locality::Local {
        return Err(invalid(
            "DataLocality must be 'global' when CustomSyntheticData is specified",
        ));
    }
    if parsed.num_neighbors_given && parsed.locality != Locality::Local {
        return Err(invalid(
            "NumNeighbors is valid only when DataLocality is 'local'",
        ));
    }
    check_metric_parameters(&parsed.controls)?;
    Ok(parsed)
}

pub(super) fn parse_fit(
    mut args: Vec<Value>,
    stored: FitControls,
    stored_important: Option<usize>,
) -> BuiltinResult<FitArgs> {
    if args.is_empty() {
        return Err(invalid("fit: specify a query point"));
    }
    let query = args.remove(0);
    let mut num_important = stored_important;
    let explicit_count = !args.is_empty() && name_of(&args[0])?.is_none();
    if explicit_count {
        num_important = Some(positive_integer(&args.remove(0), "numImportantPredictors")?);
    }
    let mut controls = stored;
    // Metric parameters belong to the metric they were given with; a new
    // Distance in this call starts without them.
    let mut num_neighbors_given = false;
    let pairs = pairs(
        args,
        runmat_builtins::FIT_CATALOG_ENTRY.descriptor,
        2 + usize::from(explicit_count),
    )?;
    if pairs.iter().any(|(name, _)| name == "distance") {
        controls.cov = None;
        controls.p = None;
        controls.scale = None;
    }
    for (name, value) in pairs {
        if name == "numneighbors" {
            num_neighbors_given = true;
        }
        if !apply_control(&mut controls, &name, &value)? {
            return Err(unknown_name(&name));
        }
    }
    if num_important.is_none() {
        return Err(invalid(
            "fit: specify numImportantPredictors (the lime object has no stored value)",
        ));
    }
    check_metric_parameters(&controls)?;
    Ok(FitArgs {
        query,
        num_important,
        controls,
        num_neighbors_given,
    })
}

fn apply_control(controls: &mut FitControls, name: &str, value: &Value) -> BuiltinResult<bool> {
    match name {
        "distance" => {
            controls.distance = match value {
                handle if handle.is_function_handle() => Distance::Handle(value.clone()),
                _ => {
                    let text = keyword(value, "Distance")?;
                    let found = CONTINUOUS_METRICS
                        .iter()
                        .chain(MIXED_METRICS.iter())
                        .find(|metric| **metric == text)
                        .ok_or_else(|| invalid(format!("unsupported Distance '{text}'")))?;
                    Distance::Named(found)
                }
            }
        }
        "cov" => controls.cov = Some(value.clone()),
        "p" => {
            let p = scalar(value, "P")?;
            if !(p.is_finite() && p > 0.0) {
                return Err(invalid("P must be a positive scalar"));
            }
            controls.p = Some(p)
        }
        "scale" => controls.scale = Some(value.clone()),
        "kernelwidth" => {
            let width = scalar(value, "KernelWidth")?;
            if !(width.is_finite() && width > 0.0) {
                return Err(invalid("KernelWidth must be a positive scalar"));
            }
            controls.kernel_width = width
        }
        "betatolerance" => {
            let tolerance = scalar(value, "BetaTolerance")?;
            if !(tolerance.is_finite() && tolerance >= 0.0) {
                return Err(invalid("BetaTolerance must be a nonnegative scalar"));
            }
            controls.beta_tolerance = tolerance
        }
        "simplemodeltype" => {
            controls.simple = match keyword(value, "SimpleModelType")?.as_str() {
                "linear" => SimpleKind::Linear,
                "tree" => SimpleKind::Tree,
                _ => return Err(invalid("SimpleModelType must be 'linear' or 'tree'")),
            }
        }
        "numneighbors" => controls.num_neighbors = positive_integer(value, "NumNeighbors")?,
        "numsyntheticdata" => controls.num_synthetic = positive_integer(value, "NumSyntheticData")?,
        _ => return Ok(false),
    }
    Ok(true)
}

fn check_metric_parameters(controls: &FitControls) -> BuiltinResult<()> {
    let metric = match &controls.distance {
        Distance::Named(name) => Some(*name),
        _ => None,
    };
    let pairs = [
        (controls.cov.is_some(), "Cov", "mahalanobis"),
        (controls.p.is_some(), "P", "minkowski"),
        (controls.scale.is_some(), "Scale", "seuclidean"),
    ];
    for (given, option, needed) in pairs {
        if given && metric != Some(needed) {
            return Err(invalid(format!(
                "{option} is valid only when Distance is '{needed}'"
            )));
        }
    }
    Ok(())
}

pub(super) fn is_mixed_metric(name: &str) -> bool {
    MIXED_METRICS.contains(&name)
}

fn pairs(
    args: Vec<Value>,
    descriptor: &runmat_builtins::BuiltinDescriptor,
    prefix: usize,
) -> BuiltinResult<Vec<(String, Value)>> {
    if descriptor.option_offsets(prefix, args.len()).is_none() {
        return Err(invalid("name-value arguments must come in pairs"));
    }
    let mut out = Vec::with_capacity(args.len() / 2);
    let mut iter = args.into_iter();
    while let (Some(name), Some(value)) = (iter.next(), iter.next()) {
        let name = name_of(&name)?.ok_or_else(|| invalid("expected an argument name"))?;
        out.push((name, value));
    }
    Ok(out)
}

fn name_of(value: &Value) -> BuiltinResult<Option<String>> {
    match value {
        Value::String(_) | Value::CharArray(_) => {
            Ok(keyword_of(value)?.map(|text| text.to_ascii_lowercase()))
        }
        Value::StringArray(array) if array.data().len() == 1 => {
            Ok(keyword_of(value)?.map(|text| text.to_ascii_lowercase()))
        }
        _ => Ok(None),
    }
}

fn unknown_name(name: &str) -> crate::RuntimeError {
    invalid(format!("unrecognized name-value argument '{name}'"))
}

fn keyword(value: &Value, label: &str) -> BuiltinResult<String> {
    name_of(value)?.ok_or_else(|| invalid(format!("{label} must be a character vector or string")))
}

pub(super) fn scalar(value: &Value, label: &str) -> BuiltinResult<f64> {
    match value {
        Value::Num(number) => Ok(*number),
        Value::Int(number) => Ok(number.to_f64()),
        Value::Tensor(tensor) if tensor.len() == 1 => tensor
            .as_f64_slice()
            .map(|values| values[0])
            .ok_or_else(|| invalid(format!("{label} must be a numeric scalar"))),
        _ => Err(invalid(format!("{label} must be a numeric scalar"))),
    }
}

pub(super) fn positive_integer(value: &Value, label: &str) -> BuiltinResult<usize> {
    let number = scalar(value, label)?;
    if !(number.is_finite() && number >= 1.0 && number.fract() == 0.0) {
        return Err(invalid(format!(
            "{label} must be a positive integer scalar"
        )));
    }
    Ok(number as usize)
}

const FIELDS: [&str; 9] = [
    "Distance",
    "Cov",
    "P",
    "Scale",
    "KernelWidth",
    "BetaTolerance",
    "SimpleModelType",
    "NumNeighbors",
    "NumSyntheticData",
];

impl FitControls {
    pub(super) fn to_value(&self) -> Value {
        let empty = || Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("empty"));
        let mut builder = runmat_value::UnboundedStructValueBuilder::new();
        builder.insert(
            FIELDS[0],
            match &self.distance {
                Distance::Default => Value::string(String::new()),
                Distance::Named(name) => Value::string((*name).to_string()),
                Distance::Handle(handle) => handle.clone(),
            },
        );
        builder.insert(FIELDS[1], self.cov.clone().unwrap_or_else(empty));
        builder.insert(FIELDS[2], self.p.map(Value::Num).unwrap_or_else(empty));
        builder.insert(FIELDS[3], self.scale.clone().unwrap_or_else(empty));
        builder.insert(FIELDS[4], Value::Num(self.kernel_width));
        builder.insert(FIELDS[5], Value::Num(self.beta_tolerance));
        builder.insert(
            FIELDS[6],
            Value::string(
                match self.simple {
                    SimpleKind::Linear => "linear",
                    SimpleKind::Tree => "tree",
                }
                .to_string(),
            ),
        );
        builder.insert(FIELDS[7], Value::Num(self.num_neighbors as f64));
        builder.insert(FIELDS[8], Value::Num(self.num_synthetic as f64));
        Value::Struct(builder.finish())
    }

    pub(super) fn from_value(value: &Value) -> BuiltinResult<Self> {
        let Value::Struct(fields) = value else {
            return Err(invalid(
                "the lime object has no stored simple-model options",
            ));
        };
        let get = |name: &str| -> BuiltinResult<&Value> {
            field(fields, name)
                .ok_or_else(|| invalid(format!("the lime object has no stored {name}")))
        };
        let is_empty = |value: &Value| matches!(value, Value::Tensor(tensor) if tensor.is_empty());
        let mut controls = FitControls::default();
        let distance = get(FIELDS[0])?;
        controls.distance = match distance {
            Value::String(text) if text.as_str() == Some("") => Distance::Default,
            Value::String(_) => {
                let text = keyword(distance, "Distance")?;
                let found = CONTINUOUS_METRICS
                    .iter()
                    .chain(MIXED_METRICS.iter())
                    .find(|metric| **metric == text)
                    .ok_or_else(|| invalid("stored Distance is not a supported metric"))?;
                Distance::Named(found)
            }
            other => Distance::Handle(other.clone()),
        };
        let cov = get(FIELDS[1])?;
        controls.cov = (!is_empty(cov)).then(|| cov.clone());
        let p = get(FIELDS[2])?;
        controls.p = if is_empty(p) {
            None
        } else {
            Some(scalar(p, "P")?)
        };
        let scale = get(FIELDS[3])?;
        controls.scale = (!is_empty(scale)).then(|| scale.clone());
        controls.kernel_width = scalar(get(FIELDS[4])?, "KernelWidth")?;
        controls.beta_tolerance = scalar(get(FIELDS[5])?, "BetaTolerance")?;
        controls.simple = match keyword(get(FIELDS[6])?, "SimpleModelType")?.as_str() {
            "tree" => SimpleKind::Tree,
            _ => SimpleKind::Linear,
        };
        controls.num_neighbors = positive_integer(get(FIELDS[7])?, "NumNeighbors")?;
        controls.num_synthetic = positive_integer(get(FIELDS[8])?, "NumSyntheticData")?;
        Ok(controls)
    }
}

pub(super) fn field<'a>(fields: &'a StructValue, name: &str) -> Option<&'a Value> {
    fields.fields.get(name)
}
