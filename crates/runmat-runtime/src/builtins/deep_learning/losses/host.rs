use super::*;

pub(super) fn evaluate_crossentropy_terms(
    predictions: &[f64],
    targets: &[f64],
    mode: &ClassificationMode,
) -> BuiltinResult<Vec<f64>> {
    let function = "crossentropy";
    let eps = 1.0e-12;
    let mut out = Vec::with_capacity(predictions.len());
    for (prediction, target) in predictions.iter().zip(targets.iter()) {
        if !(0.0..=1.0).contains(target) {
            return Err(deep_learning_error(
                function,
                format!("{function}: targets must be probabilities in the range [0, 1]"),
            ));
        }
        let clipped = prediction.clamp(eps, 1.0 - eps);
        let loss = match mode {
            ClassificationMode::SingleLabel => -target * clipped.ln(),
            ClassificationMode::MultiLabel => {
                -target * clipped.ln() - (1.0 - target) * (1.0 - clipped).ln()
            }
        };
        if !loss.is_finite() {
            return Err(deep_learning_error(
                function,
                format!("{function}: loss produced a non-finite value"),
            ));
        }
        out.push(loss);
    }
    Ok(out)
}

/// The derivative of each cross-entropy term with respect to its prediction.
/// Predictions outside the clipping interval have a zero derivative, matching
/// the clipped forward value.
pub(super) fn crossentropy_term_derivatives(
    predictions: &[f64],
    targets: &[f64],
    mode: &ClassificationMode,
) -> Vec<f64> {
    let eps = 1.0e-12;
    predictions
        .iter()
        .zip(targets.iter())
        .map(|(prediction, target)| {
            if *prediction < eps || *prediction > 1.0 - eps {
                return 0.0;
            }
            match mode {
                ClassificationMode::SingleLabel => -target / prediction,
                ClassificationMode::MultiLabel => {
                    -target / prediction + (1.0 - target) / (1.0 - prediction)
                }
            }
        })
        .collect()
}

pub(super) fn is_crossentropy_option_name(value: &Value) -> bool {
    scalar_text(value, "crossentropy")
        .map(|name| OptionKey::from_name(&name).is_some())
        .unwrap_or(false)
}

pub(super) fn require_loss_payload_compatible(
    predictions: &LossPayload,
    targets: &LossPayload,
    data_format: Option<&Layout>,
) -> BuiltinResult<()> {
    let function = predictions.function;
    let trimmed = |shape: &[usize]| {
        let end = shape
            .iter()
            .rposition(|&extent| extent != 1)
            .map_or(0, |i| i + 1);
        shape[..end.max(2.min(shape.len()))].to_vec()
    };
    // Trailing singleton dimensions do not change an array's size.
    if trimmed(&predictions.shape) != trimmed(&targets.shape) {
        return Err(deep_learning_error(
            function,
            format!(
                "{function}: targets must match prediction shape {:?}, got {:?}",
                predictions.shape, targets.shape
            ),
        ));
    }
    let effective_format = predictions.format_or_default(data_format);
    if let (Some(pred_format), Some(target_format)) = (effective_format, targets.format.as_ref()) {
        if pred_format != target_format {
            return Err(deep_learning_error(
                function,
                format!("{function}: target dlarray format must match prediction format"),
            ));
        }
    }
    Ok(())
}

#[derive(Clone)]
pub(super) struct LossPayload {
    pub(super) data: Vec<f64>,
    pub(super) shape: Vec<usize>,
    pub(super) dtype: NumericDType,
    pub(super) format: Option<Layout>,
    pub(super) dlarray: bool,
    /// The loss function that parsed the payload, for error messages.
    pub(super) function: &'static str,
}

impl LossPayload {
    pub(super) fn parse(
        value: &Value,
        label: &'static str,
        function: &'static str,
    ) -> BuiltinResult<Self> {
        match value {
            Value::Num(n) if n.is_finite() => Ok(Self {
                data: vec![*n],
                shape: vec![1, 1],
                dtype: NumericDType::F64,
                format: None,
                dlarray: false,
                function,
            }),
            Value::Int(i) => Ok(Self {
                data: vec![i.to_f64()],
                shape: vec![1, 1],
                dtype: NumericDType::F64,
                format: None,
                dlarray: false,
                function,
            }),
            Value::Tensor(tensor) => {
                let output_dtype = match tensor.numeric_dtype() {
                    NumericDType::F64 => NumericDType::F64,
                    NumericDType::F32 => NumericDType::F32,
                    NumericDType::I8
                    | NumericDType::I16
                    | NumericDType::I32
                    | NumericDType::I64
                    | NumericDType::U8
                    | NumericDType::U16
                    | NumericDType::U32
                    | NumericDType::U64 => NumericDType::F64,
                };
                let data = tensor::tensor_values_f64(tensor);
                if data.iter().any(|value| !value.is_finite()) {
                    return Err(deep_learning_error(
                        function,
                        format!("{function}: {label} must contain finite numeric values"),
                    ));
                }
                Ok(Self {
                    data,
                    shape: tensor.shape().to_vec(),
                    dtype: output_dtype,
                    format: None,
                    dlarray: false,
                    function,
                })
            }
            Value::Object(object) if object.class_name().is(runmat_types::standard::DL_ARRAY) => {
                let data = object.properties().get("Data").ok_or_else(|| {
                    deep_learning_error(function, format!("{function}: dlarray is missing Data"))
                })?;
                let mut payload = Self::parse(data, label, function)?;
                let raw_format = object
                    .properties()
                    .get("Format")
                    .and_then(|value| scalar_text(value, function).ok())
                    .filter(|format| !format.is_empty());
                payload.format =
                    parse_loss_format(raw_format.as_deref(), &payload.shape, "DataFormat", function)?;
                payload.dlarray = true;
                Ok(payload)
            }
            Value::GpuTensor(_) => Err(deep_learning_error(
                function,
                format!("{function}: gpuArray inputs require provider kernels and are tracked by the GPU fast-path audit"),
            )),
            other => Err(deep_learning_error(
                function,
                format!("{function}: {label} must be a finite numeric array or dlarray, got {__vt_other}", __vt_other = crate::value_text!(other)),
            )),
        }
    }

    pub(super) fn materialize_scalar(&self, loss: f64) -> BuiltinResult<Value> {
        if self.dlarray {
            Ok(object(
                "dlarray",
                vec![
                    ("Data", Value::Num(loss)),
                    ("Format", Value::string(String::new())),
                    ("Labels", Value::string(String::new())),
                ],
            )?)
        } else {
            Ok(Value::Num(loss))
        }
    }

    pub(super) fn materialize_array(
        &self,
        data: Vec<f64>,
        keep_format: bool,
    ) -> BuiltinResult<Value> {
        let tensor = Tensor::new_with_dtype(data, self.shape.clone(), self.dtype)
            .map(Value::Tensor)
            .map_err(|err| deep_learning_error(self.function, err))?;
        if self.dlarray {
            let format = if keep_format {
                self.format.as_ref().map(Layout::labels).unwrap_or_default()
            } else {
                String::new()
            };
            Ok(object(
                "dlarray",
                vec![
                    ("Data", tensor),
                    ("Format", Value::string(format.clone())),
                    ("Labels", Value::string(format)),
                ],
            )?)
        } else {
            Ok(tensor)
        }
    }

    pub(super) fn format_or_default<'a>(
        &'a self,
        override_format: Option<&'a Layout>,
    ) -> Option<&'a Layout> {
        override_format.or(self.format.as_ref())
    }
}
