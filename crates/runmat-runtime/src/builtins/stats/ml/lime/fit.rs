//! Construction and `fit`: synthetic data, black-box predictions, weights
//! and the simple model.

use runmat_value::{StringArray, Value};

use super::data::{self, numeric_matrix, Block, CategoricalSpec, Schema};
use super::object::{Fields, OPTIONS, PLOT_NAMES, PLOT_VALUES};
use super::options::{self, FitControls, Locality, ModelType};
use super::surrogate::{self, empty, Response};
use super::weights::{self, column, row};
use super::{call, invalid, synthetic};
use crate::builtins::table::{is_table_value, select_rows};
use crate::context::RuntimeContext;
use crate::BuiltinResult;

/// Everything `fit` needs, rebuilt from the object's properties.
struct State {
    blackbox: Value,
    model_type: ModelType,
    locality: Locality,
    x: Value,
    schema: Schema,
    reference: Block,
    synthetic: Option<(Value, Block, Value)>,
    categorical: Value,
}

pub(super) async fn construct(runtime: &RuntimeContext, args: Vec<Value>) -> BuiltinResult<Value> {
    let parsed = options::parse_construct(args)?;
    let blackbox = parsed.blackbox;
    let (model_type, model_x, model_categorical) = inspect_blackbox(&blackbox, parsed.model_type)?;
    let data = match (&parsed.x, &parsed.custom) {
        (Some(x), _) => x.clone(),
        (None, Some(custom)) => custom.clone(),
        (None, None) => model_x.ok_or_else(|| {
            invalid(if blackbox.is_function_handle() {
                "a function handle black box requires X or CustomSyntheticData"
            } else {
                "the model has no predictor data; specify X or CustomSyntheticData"
            })
        })?,
    };
    let label = if parsed.custom.is_some() {
        "CustomSyntheticData"
    } else {
        "X"
    };
    let categorical_input = parsed.categorical.clone().or(model_categorical);
    let (mut schema, mut block) =
        data::admit(runtime, &data, &CategoricalSpec::Infer, label).await?;
    if categorical_input.is_some() {
        let spec =
            data::categorical_spec(runtime, categorical_input.as_ref(), &schema.names).await?;
        (schema, block) = data::admit(runtime, &data, &spec, label).await?;
    }
    let complete = block.complete_rows();
    let mut x = if parsed.custom.is_some() {
        empty()
    } else {
        data.clone()
    };
    if complete.len() != block.rows {
        if parsed.custom.is_some() {
            return Err(invalid(
                "CustomSyntheticData must not contain missing values",
            ));
        }
        x = select_rows(&data, &complete)?;
        block = block.select(&complete);
    }
    if block.rows == 0 {
        return Err(invalid(format!("{label} has no complete observations")));
    }
    let categorical = categorical_property(&schema)?;
    let mut controls = parsed.controls;
    let synthetic = if parsed.custom.is_some() {
        let fitted = predict(runtime, &blackbox, &data, block.rows, model_type).await?;
        controls.num_synthetic = block.rows;
        Some((data.clone(), block.clone(), fitted))
    } else if parsed.locality == Locality::Global {
        let samples = synthetic::generate(runtime, &schema, &block, controls.num_synthetic).await?;
        let value = data::decode(runtime, &schema, &samples).await?;
        let fitted = predict(runtime, &blackbox, &value, samples.rows, model_type).await?;
        Some((value, samples, fitted))
    } else {
        None
    };
    let state = State {
        blackbox,
        model_type,
        locality: parsed.locality,
        x,
        schema,
        reference: block,
        synthetic,
        categorical,
    };
    let mut fields = base_fields(&state, &controls);
    if let (Some(query), Some(important)) = (parsed.query, parsed.num_important) {
        explain(runtime, &state, &mut fields, query, important, controls).await?;
    }
    fields.build(runtime)
}

pub(super) async fn refit(
    runtime: &RuntimeContext,
    results: Value,
    args: Vec<Value>,
) -> BuiltinResult<Value> {
    let stored = Fields::read(&results)?;
    let controls = FitControls::from_value(stored.get(OPTIONS))?;
    let stored_important = match stored.get("NumImportantPredictors") {
        Value::Num(n) => Some(*n as usize),
        _ => None,
    };
    let parsed = options::parse_fit(args, controls, stored_important)?;
    let model_type = match text(stored.get("Type")).as_str() {
        "classification" => ModelType::Classification,
        _ => ModelType::Regression,
    };
    let locality = match text(stored.get("DataLocality")).as_str() {
        "local" => Locality::Local,
        _ => Locality::Global,
    };
    if parsed.num_neighbors_given && locality != Locality::Local {
        return Err(invalid(
            "fit: NumNeighbors is valid only when DataLocality is 'local'",
        ));
    }
    let x = stored.get("X").clone();
    let synthetic_value = stored.get("SyntheticData").clone();
    let has_x = !is_empty(&x);
    let data = if has_x { &x } else { &synthetic_value };
    let categorical = stored.get("CategoricalPredictors").clone();
    let (names_schema, _) = data::admit(runtime, data, &CategoricalSpec::Infer, "X").await?;
    let spec = if is_empty(&categorical) {
        CategoricalSpec::Flags(vec![false; names_schema.len()])
    } else {
        let (_, _, indices, _) =
            numeric_matrix(runtime, &categorical, "CategoricalPredictors").await?;
        let mut flags = vec![false; names_schema.len()];
        for index in indices {
            flags[index as usize - 1] = true;
        }
        CategoricalSpec::Flags(flags)
    };
    let (schema, reference) = data::admit(runtime, data, &spec, "X").await?;
    let synthetic = if locality == Locality::Global {
        let block =
            data::encode(runtime, &schema, &synthetic_value, "SyntheticData", false).await?;
        Some((synthetic_value, block, stored.get("Fitted").clone()))
    } else {
        None
    };
    let state = State {
        blackbox: stored.get("BlackboxModel").clone(),
        model_type,
        locality,
        x,
        schema,
        reference,
        synthetic,
        categorical,
    };
    let mut fields = base_fields(&state, &parsed.controls);
    if locality == Locality::Global {
        let stored_count = stored.get("NumSyntheticData").clone();
        fields.set("NumSyntheticData", stored_count);
    }
    let important = parsed.num_important.expect("checked by parse_fit");
    explain(
        runtime,
        &state,
        &mut fields,
        parsed.query,
        important,
        parsed.controls,
    )
    .await?;
    fields.build(runtime)
}

fn base_fields(state: &State, controls: &FitControls) -> Fields {
    let mut fields = Fields::new();
    fields.set("BlackboxModel", state.blackbox.clone());
    fields.set("CategoricalPredictors", state.categorical.clone());
    fields.set("DataLocality", Value::from(state.locality.label()));
    fields.set("NumImportantPredictors", empty());
    fields.set(
        "NumSyntheticData",
        Value::Num(controls.num_synthetic as f64),
    );
    fields.set("QueryPoint", empty());
    fields.set("Type", Value::from(state.model_type.label()));
    fields.set("X", state.x.clone());
    fields.set("BlackboxFitted", empty());
    fields.set(
        "Fitted",
        state
            .synthetic
            .as_ref()
            .map_or_else(empty, |(_, _, fitted)| fitted.clone()),
    );
    fields.set("ImportantPredictors", empty());
    fields.set("SimpleModel", empty());
    fields.set("SimpleModelFitted", empty());
    fields.set(
        "SyntheticData",
        state
            .synthetic
            .as_ref()
            .map_or_else(empty, |(value, _, _)| value.clone()),
    );
    fields.set(OPTIONS, controls.to_value());
    fields.set(PLOT_NAMES, empty());
    fields.set(PLOT_VALUES, empty());
    fields
}

async fn explain(
    runtime: &RuntimeContext,
    state: &State,
    fields: &mut Fields,
    query: Value,
    important: usize,
    controls: FitControls,
) -> BuiltinResult<()> {
    let schema = &state.schema;
    if important > schema.len() {
        return Err(invalid(format!(
            "numImportantPredictors must be at most the number of predictors ({})",
            schema.len()
        )));
    }
    let encoded = data::encode(runtime, schema, &query, "queryPoint", true).await?;
    if encoded.rows != 1 {
        return Err(invalid(
            "queryPoint must be one observation (a row vector or a one-row table)",
        ));
    }
    let query_row = encoded.row(0);
    if query_row.iter().any(|value| value.is_nan()) {
        return Err(invalid("queryPoint must not contain missing values"));
    }
    let metric = weights::resolve(schema, &controls)?;
    let (synthetic_value, samples, fitted) = match (&state.synthetic, state.locality) {
        (Some(existing), Locality::Global) => existing.clone(),
        _ => {
            let neighbors = synthetic::neighbors(
                runtime,
                schema,
                &metric,
                &controls,
                &state.reference,
                &query_row,
                controls.num_neighbors,
            )
            .await?;
            let source = state.reference.select(&neighbors);
            let samples =
                synthetic::generate(runtime, schema, &source, controls.num_synthetic).await?;
            let value = data::decode(runtime, schema, &samples).await?;
            let fitted = predict(
                runtime,
                &state.blackbox,
                &value,
                samples.rows,
                state.model_type,
            )
            .await?;
            fields.set("NumSyntheticData", Value::Num(samples.rows as f64));
            (value, samples, fitted)
        }
    };
    let distances = weights::distances(
        runtime,
        schema,
        &metric,
        &controls,
        &state.reference,
        &samples,
        &query_row,
    )
    .await?;
    let sample_weights = weights::kernel(&distances, schema.len(), controls.kernel_width)?;
    let blackbox_fitted = predict(runtime, &state.blackbox, &query, 1, state.model_type).await?;
    let response = match state.model_type {
        ModelType::Regression => {
            Response::Numeric(numeric_matrix(runtime, &fitted, "Fitted").await?.2)
        }
        ModelType::Classification => Response::Labels {
            keys: data::level_keys(runtime, &fitted).await?,
            query: data::level_keys(runtime, &blackbox_fitted)
                .await?
                .into_iter()
                .next()
                .flatten(),
            value: fitted.clone(),
        },
    };
    let fitted_model = surrogate::fit(
        runtime,
        surrogate::Inputs {
            schema,
            samples: &samples,
            query: &query_row,
            weights: &sample_weights,
            response: &response,
            important,
            controls: &controls,
        },
    )
    .await?;
    let indices: Vec<f64> = fitted_model
        .important
        .iter()
        .map(|index| (*index + 1) as f64)
        .collect();
    fields.set("QueryPoint", query);
    fields.set("NumImportantPredictors", Value::Num(important as f64));
    fields.set("BlackboxFitted", blackbox_fitted);
    fields.set("Fitted", fitted);
    fields.set("SyntheticData", synthetic_value);
    fields.set("ImportantPredictors", column(&indices)?);
    fields.set("SimpleModel", fitted_model.model);
    fields.set("SimpleModelFitted", fitted_model.fitted);
    fields.set(OPTIONS, controls.to_value());
    fields.set(
        PLOT_NAMES,
        Value::StringArray(
            StringArray::new(
                fitted_model.plot_names.clone(),
                vec![fitted_model.plot_names.len(), 1],
            )
            .map_err(invalid)?,
        ),
    );
    fields.set(PLOT_VALUES, column(&fitted_model.plot_values)?);
    Ok(())
}

/// Black-box predictions: `predict` for model objects, the function otherwise.
async fn predict(
    runtime: &RuntimeContext,
    blackbox: &Value,
    data: &Value,
    rows: usize,
    model_type: ModelType,
) -> BuiltinResult<Value> {
    let result = if blackbox.is_function_handle() {
        call(runtime, "feval", &[blackbox.clone(), data.clone()]).await?
    } else {
        call(runtime, "predict", &[blackbox.clone(), data.clone()]).await?
    };
    let count = match model_type {
        ModelType::Regression => {
            let (r, c, values, _) = numeric_matrix(runtime, &result, "the black-box predictions")
                .await
                .map_err(|_| invalid("a regression black box must return numeric predictions"))?;
            if values.iter().any(|v| v.is_nan()) {
                return Err(invalid("the black-box predictions contain NaN values"));
            }
            if c != 1 && r != 1 {
                return Err(invalid(
                    "the black box must return one prediction per observation",
                ));
            }
            r * c
        }
        ModelType::Classification => data::level_keys(runtime, &result).await?.len(),
    };
    if count != rows {
        return Err(invalid(format!(
            "the black box returned {count} predictions for {rows} observations"
        )));
    }
    Ok(result)
}

/// The model type and any predictor data held by a model object.
fn inspect_blackbox(
    blackbox: &Value,
    requested: Option<ModelType>,
) -> BuiltinResult<(ModelType, Option<Value>, Option<Value>)> {
    if blackbox.is_function_handle() {
        let model_type = requested.ok_or_else(|| {
            invalid(
                "specify 'Type' ('regression' or 'classification') for a function handle black box",
            )
        })?;
        return Ok((model_type, None, None));
    }
    let Value::Object(object) = blackbox else {
        return Err(invalid(
            "the black box must be a regression or classification model object or a function handle",
        ));
    };
    let class = object.class_name().display_name().to_string();
    let model_type = if class.starts_with("Classification")
        || class.starts_with("CompactClassification")
    {
        ModelType::Classification
    } else if class.starts_with("Regression") || class.starts_with("CompactRegression") {
        ModelType::Regression
    } else {
        return Err(invalid(format!(
            "black-box models of class {class} are not supported; use a regression or classification model or a function handle"
        )));
    };
    if let Some(requested) = requested {
        if requested != model_type {
            return Err(invalid(format!(
                "Type '{}' does not match the {} model",
                requested.label(),
                model_type.label()
            )));
        }
    }
    let properties = object.properties();
    let x = properties.get("X").filter(|x| !is_empty(x)).cloned();
    let categorical = properties
        .get("CategoricalPredictors")
        .filter(|value| !is_empty(value))
        .cloned();
    if matches!(properties.get("NumResponses"), Some(Value::Num(n)) if *n > 1.0) {
        return Err(invalid(
            "models with more than one response are not supported",
        ));
    }
    if x.as_ref()
        .is_some_and(|x| matches!(x, Value::SparseTensor(_)))
    {
        return Err(invalid("models trained on sparse data are not supported"));
    }
    Ok((model_type, x, categorical))
}

fn categorical_property(schema: &Schema) -> BuiltinResult<Value> {
    let indices: Vec<f64> = schema
        .categorical_indices()
        .iter()
        .map(|index| (*index + 1) as f64)
        .collect();
    if indices.is_empty() {
        Ok(empty())
    } else {
        row(&indices)
    }
}

fn is_empty(value: &Value) -> bool {
    let empty = matches!(value, Value::Tensor(tensor) if tensor.len() == 0);
    empty && !is_table_value(value)
}

fn text(value: &Value) -> String {
    crate::builtins::common::random_args::keyword_of(value)
        .ok()
        .flatten()
        .unwrap_or_default()
}
