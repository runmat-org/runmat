use std::collections::BTreeSet;

use runmat_builtins::DeepLearningAxisLayout;
use runmat_value::{CellArray, LogicalArray, ObjectInstance, Value};

use super::{fail, unsupported};
use crate::builtins::deep_learning::{
    layer_helpers::{character_row, options::is_callable},
    logical_scalar, numeric_values, positive_usize, scalar_text,
};
use crate::BuiltinResult;

const FUNCTION: &str = "minibatchqueue";

#[derive(Clone)]
pub(super) struct Output {
    pub cast: String,
    pub dlarray: bool,
    pub format: String,
    pub environment: String,
}

pub(super) struct Options {
    pub batch_size: usize,
    pub discard: bool,
    pub processor: Option<Value>,
    pub environment: String,
    pub outputs: Vec<Output>,
}

fn text(value: &Value) -> BuiltinResult<String> {
    if matches!(value, Value::CharArray(chars) if chars.shape() == [0, 0]) {
        return Ok(String::new());
    }
    scalar_text(value, FUNCTION)
}

fn texts(value: &Value, count: usize, label: &str) -> BuiltinResult<Vec<String>> {
    let values = match value {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|value| {
                value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| fail(FUNCTION, label))
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(text)
            .collect::<BuiltinResult<Vec<_>>>()?,
        Value::Tensor(tensor) if tensor.is_empty() && label == "OutputCast" => vec![String::new()],
        _ => vec![text(value)?],
    };
    expand(values, count, label)
}

fn expand<T: Clone>(mut values: Vec<T>, count: usize, label: &str) -> BuiltinResult<Vec<T>> {
    if values.len() == 1 {
        values
            .try_reserve_exact(count.saturating_sub(1))
            .map_err(|error| fail(FUNCTION, error))?;
        values.resize(count, values[0].clone());
    }
    if values.len() != count {
        return Err(fail(
            FUNCTION,
            format!("{label} must have one entry or one per output"),
        ));
    }
    Ok(values)
}

fn bools(value: &Value, count: usize) -> BuiltinResult<Vec<bool>> {
    const NAME: &str = "OutputAsDlarray";
    let values = match value {
        Value::LogicalArray(array) => array.data.iter().map(|entry| *entry != 0).collect(),
        Value::Bool(flag) => vec![*flag],
        _ => numeric_values(value, FUNCTION, NAME)?
            .iter()
            .map(|entry| match *entry {
                0.0 => Ok(false),
                1.0 => Ok(true),
                _ => Err(fail(FUNCTION, "OutputAsDlarray requires logical flags")),
            })
            .collect::<BuiltinResult<Vec<_>>>()?,
    };
    expand(values, count, NAME)
}

pub(super) fn choice(value: &Value, label: &str, allowed: &[&str]) -> BuiltinResult<String> {
    let value = text(value)?.to_ascii_lowercase();
    if allowed.contains(&value.as_str()) {
        Ok(value)
    } else {
        Err(fail(FUNCTION, format!("invalid {label} value '{value}'")))
    }
}

const CASTS: &[&str] = &[
    "", "double", "single", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
    "uint64", "logical", "char",
];
const ENVIRONMENTS: &[&str] = &["auto", "cpu", "gpu"];

impl Options {
    pub(super) fn parse(
        count: usize,
        variables: Option<usize>,
        pairs: impl IntoIterator<Item = (String, Value)>,
    ) -> BuiltinResult<Self> {
        let mut out = Self {
            batch_size: 128,
            discard: false,
            processor: None,
            environment: "serial".into(),
            outputs: Vec::new(),
        };
        out.outputs
            .try_reserve_exact(count)
            .map_err(|error| fail(FUNCTION, error))?;
        out.outputs.resize_with(count, || Output {
            cast: "single".into(),
            dlarray: true,
            format: String::new(),
            environment: "auto".into(),
        });
        let mut seen = BTreeSet::new();
        for (name, value) in pairs {
            let name = name.to_ascii_lowercase();
            if !seen.insert(name.clone()) {
                return Err(fail(
                    FUNCTION,
                    format!("{name} is specified more than once"),
                ));
            }
            match name.as_str() {
                "minibatchsize" => {
                    out.batch_size = positive_usize(&value, FUNCTION, "MiniBatchSize")?
                }
                "partialminibatch" => {
                    out.discard =
                        choice(&value, "PartialMiniBatch", &["return", "discard"])? == "discard";
                }
                "minibatchfcn" if is_callable(&value) => {
                    out.processor = Some(
                        crate::canonicalize_callback_handle_for_semantic_resolution(value)?,
                    );
                }
                "minibatchfcn" => {
                    choice(&value, "MiniBatchFcn", &["collate"])?;
                }
                "preprocessingenvironment" => {
                    // 'background' prepares batches ahead of `next` in MATLAB;
                    // the batches are identical, so the queue prepares them
                    // when `next` runs. 'parallel' needs the process pool.
                    let environment = choice(
                        &value,
                        "PreprocessingEnvironment",
                        &["serial", "background", "parallel"],
                    )?;
                    if environment == "parallel" {
                        return Err(unsupported(
                            FUNCTION,
                            "parallel preprocessing is not implemented",
                        ));
                    }
                    out.environment = environment;
                }
                "dispatchinbackground" => {
                    if logical_scalar(&value, FUNCTION, "DispatchInBackground")? {
                        return Err(unsupported(
                            FUNCTION,
                            "parallel preprocessing is not implemented",
                        ));
                    }
                }
                "outputasdlarray" => {
                    for (out, flag) in out.outputs.iter_mut().zip(bools(&value, count)?) {
                        out.dlarray = flag;
                    }
                }
                "outputcast" | "minibatchformat" | "outputenvironment" => {
                    for (out, value) in
                        out.outputs
                            .iter_mut()
                            .zip(texts(&value, count, name_for(&name))?)
                    {
                        match name.as_str() {
                            "outputcast" if CASTS.contains(&value.as_str()) => out.cast = value,
                            "outputenvironment" if ENVIRONMENTS.contains(&value.as_str()) => {
                                out.environment = value
                            }
                            "minibatchformat" => {
                                DeepLearningAxisLayout::parse(&value, value.chars().count())
                                    .map_err(|error| fail(FUNCTION, error))?;
                                out.format = value;
                            }
                            _ => {
                                return Err(fail(
                                    FUNCTION,
                                    format!("invalid {name} value '{value}'"),
                                ))
                            }
                        }
                    }
                }
                _ => return Err(fail(FUNCTION, format!("unknown option '{name}'"))),
            }
        }
        if let Some(variables) = variables {
            if out.processor.is_none() && count != variables {
                return Err(fail(
                    FUNCTION,
                    format!("the source provides {variables} variables; a different number of outputs requires MiniBatchFcn"),
                ));
            }
        }
        if out
            .outputs
            .iter()
            .any(|output| !output.dlarray && !output.format.is_empty())
        {
            return Err(fail(
                FUNCTION,
                "MiniBatchFormat must be empty for non-dlarray outputs",
            ));
        }
        Ok(out)
    }

    pub(super) fn property_values(&self) -> BuiltinResult<Vec<(&'static str, Value)>> {
        let count = self.outputs.len();
        let cell = |field: fn(&Output) -> &str| {
            CellArray::new(
                self.outputs
                    .iter()
                    .map(|output| character_row(field(output)))
                    .collect(),
                1,
                count,
            )
            .map(Value::Cell)
            .map_err(|error| fail(FUNCTION, error))
        };
        Ok(vec![
            ("MiniBatchSize", Value::Num(self.batch_size as f64)),
            (
                "PartialMiniBatch",
                character_row(if self.discard { "discard" } else { "return" }),
            ),
            (
                "MiniBatchFcn",
                self.processor
                    .clone()
                    .unwrap_or_else(|| character_row("collate")),
            ),
            (
                "PreprocessingEnvironment",
                character_row(&self.environment),
            ),
            ("OutputCast", cell(|output| &output.cast)?),
            ("OutputEnvironment", cell(|output| &output.environment)?),
            ("MiniBatchFormat", cell(|output| &output.format)?),
            (
                "OutputAsDlarray",
                Value::LogicalArray(
                    LogicalArray::new(
                        self.outputs
                            .iter()
                            .map(|output| u8::from(output.dlarray))
                            .collect(),
                        vec![1, count],
                    )
                    .map_err(|error| fail(FUNCTION, error))?,
                ),
            ),
        ])
    }

    pub(super) fn from_object(object: &ObjectInstance, count: usize) -> BuiltinResult<Self> {
        let options = [
            "MiniBatchSize",
            "PartialMiniBatch",
            "MiniBatchFcn",
            "PreprocessingEnvironment",
            "OutputCast",
            "OutputEnvironment",
            "MiniBatchFormat",
            "OutputAsDlarray",
        ];
        let mut pairs = Vec::with_capacity(options.len());
        for key in options {
            let value = object
                .property(key)
                .ok_or_else(|| fail(FUNCTION, format!("queue is missing {key}")))?;
            pairs.push((key.to_string(), value.clone()));
        }
        Self::parse(count, None, pairs)
    }
}

fn name_for(name: &str) -> &'static str {
    match name {
        "outputcast" => "OutputCast",
        "minibatchformat" => "MiniBatchFormat",
        "outputenvironment" => "OutputEnvironment",
        _ => unreachable!("output option"),
    }
}
