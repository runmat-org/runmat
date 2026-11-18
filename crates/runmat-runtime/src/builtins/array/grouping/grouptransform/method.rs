use super::{
    builtin, invalid, options::text, BuiltinResult, RootedValue, RootedValues, RuntimeContext,
    Value,
};
use crate::call::descriptor::RepeatableCallable;

#[derive(Clone, Copy)]
pub(super) enum Named {
    ZScore,
    Norm,
    Center,
    Rescale,
    MeanFill,
    LinearFill,
}

impl Named {
    fn from_value(value: &Value) -> Option<Self> {
        match text(value)?.to_ascii_lowercase().as_str() {
            "zscore" => Some(Self::ZScore),
            "norm" => Some(Self::Norm),
            "meancenter" => Some(Self::Center),
            "rescale" => Some(Self::Rescale),
            "meanfill" => Some(Self::MeanFill),
            "linearfill" => Some(Self::LinearFill),
            _ => None,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::ZScore => "zscore",
            Self::Norm => "norm",
            Self::Center => "meancenter",
            Self::Rescale => "rescale",
            Self::MeanFill => "meanfill",
            Self::LinearFill => "linearfill",
        }
    }

    async fn apply(
        self,
        runtime: Option<&RuntimeContext>,
        input: &Value,
    ) -> BuiltinResult<RootedValue> {
        let axis = Value::Num(1.0);
        match self {
            Self::ZScore | Self::Norm => {
                builtin(
                    runtime,
                    "normalize",
                    vec![input.clone(), axis, Value::string(self.name())],
                )
                .await
            }
            Self::Center => {
                builtin(
                    runtime,
                    "normalize",
                    vec![
                        input.clone(),
                        axis,
                        Value::string("center"),
                        Value::string("mean"),
                    ],
                )
                .await
            }
            Self::Rescale => builtin(runtime, "rescale", vec![input.clone()]).await,
            Self::LinearFill => {
                builtin(
                    runtime,
                    "fillmissing",
                    vec![input.clone(), Value::string("linear"), axis],
                )
                .await
            }
            Self::MeanFill => {
                let mean = builtin(
                    runtime,
                    "mean",
                    vec![input.clone(), axis.clone(), Value::string("omitmissing")],
                )
                .await?;
                builtin(
                    runtime,
                    "fillmissing",
                    vec![
                        input.clone(),
                        Value::string("constant"),
                        mean.value().clone(),
                        axis,
                    ],
                )
                .await
            }
        }
    }
}

pub(super) enum Method {
    Named(Named),
    Function(Box<RepeatableCallable>),
}

fn is_handle(value: &Value) -> bool {
    matches!(
        value,
        Value::FunctionHandle(_)
            | Value::ExternalFunctionHandle(_)
            | Value::MethodFunctionHandle(_)
            | Value::BoundFunctionHandle(_)
            | Value::Closure(_)
    )
}

impl Method {
    pub(super) fn is_control(value: &Value) -> bool {
        is_handle(value) || Named::from_value(value).is_some()
    }

    pub(super) fn select(runtime: Option<&RuntimeContext>, value: &Value) -> BuiltinResult<Self> {
        if let Some(named) = Named::from_value(value) {
            return Ok(Self::Named(named));
        }
        if is_handle(value) {
            let root = RootedValue::in_optional_context(value.clone(), runtime)?;
            return Ok(Self::Function(Box::new(
                RepeatableCallable::select_deferred_rooted(runtime, root)?,
            )));
        }
        Err(invalid("grouptransform: unknown transformation method"))
    }

    pub(super) fn name(&self) -> &str {
        match self {
            Self::Named(value) => value.name(),
            Self::Function(_) => "fun",
        }
    }

    pub(super) async fn apply(
        &self,
        runtime: Option<&RuntimeContext>,
        input: RootedValue,
    ) -> BuiltinResult<RootedValue> {
        match self {
            Self::Named(named) => named.apply(runtime, input.value()).await,
            Self::Function(callable) => {
                let arguments = RootedValues::new(vec![input.value().clone()])
                    .map_err(|cause| cause.into_runtime_error())?;
                callable
                    .invoke_retained(runtime, arguments.into(), 1)
                    .await?
                    .try_into_single()
            }
        }
    }
}
