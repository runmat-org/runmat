//! Damping ratio and natural-frequency analysis for control models.

use num_complex::Complex64;
use runmat_builtins::{
    BuiltinErrorDescriptor, DAMP_ERROR_INTERNAL, DAMP_ERROR_INVALID_MODEL, DAMP_ERROR_OUTPUT_COUNT,
    DAMP_ERROR_UNSUPPORTED_MODEL,
};
use runmat_macros::runtime_builtin;
use runmat_value::{Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinFusionSpec, BuiltinGpuSpec, ConstantStrategy, GpuOpKind,
    ReductionNaN, ResidencyPolicy, ShapeRequirements,
};
use crate::builtins::control::tf_model::{
    control_error, output_complex_column, ss_poles_from_object_async, TfModel, TfSampleDomain, EPS,
    SS_CLASS, TF_CLASS,
};
use crate::BuiltinResult;

const BUILTIN_NAME: &str = "damp";

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::control::damp")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "damp",
    op_kind: GpuOpKind::Custom("control-damping"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::GatherImmediately,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "damp computes pole-derived control metadata on the host.",
};

#[runmat_macros::register_fusion_spec(builtin_path = "crate::builtins::control::damp")]
pub const FUSION_SPEC: BuiltinFusionSpec = BuiltinFusionSpec {
    name: "damp",
    shape: ShapeRequirements::Any,
    constant_strategy: ConstantStrategy::InlineLiteral,
    elementwise: None,
    reduction: None,
    emits_nan: true,
    notes: "damp is model analysis and is not fused.",
};

#[runtime_builtin(
    name = "damp",
    binding_variant = "default",
    builtin_path = "crate::builtins::control::damp"
)]
async fn damp_builtin(sys: Value) -> BuiltinResult<Value> {
    let output_count = crate::output_count::current_output_count();
    if output_count.is_some_and(|count| count > 3) {
        return Err(damp_error(
            &DAMP_ERROR_OUTPUT_COUNT,
            "damp: at most three outputs are supported",
        ));
    }
    let eval = DampingEval::from_value(sys).await?;
    match output_count {
        Some(0) => Ok(Value::output_list(Vec::new())),
        Some(1) => Ok(Value::output_list(vec![eval.wn_value()?])),
        Some(2) => Ok(Value::output_list(vec![
            eval.wn_value()?,
            eval.zeta_value()?,
        ])),
        Some(3) => Ok(Value::output_list(vec![
            eval.wn_value()?,
            eval.zeta_value()?,
            eval.poles_value()?,
        ])),
        Some(_) => unreachable!("output count validated before model analysis"),
        None => eval.wn_value(),
    }
}

#[derive(Clone, Debug)]
struct DampingEval {
    modes: Vec<DampingMode>,
}

#[derive(Clone, Copy, Debug)]
struct DampingMode {
    pole: Complex64,
    wn: f64,
    zeta: f64,
}

impl DampingEval {
    async fn from_value(value: Value) -> BuiltinResult<Self> {
        match value {
            Value::Object(object) if object.is_class(TF_CLASS) => {
                let model = TfModel::from_value_async(Value::Object(object), BUILTIN_NAME).await?;
                if model.sample_domain() == TfSampleDomain::DiscreteUnspecified {
                    return Err(damp_error(&DAMP_ERROR_UNSUPPORTED_MODEL,
                        "damp: discrete model requires a known positive sample time for physical natural frequency"));
                }
                Ok(Self::from_poles(model.poles()?, model.sample_time()))
            }
            Value::Object(object) if object.is_class(SS_CLASS) => {
                let (poles, sample_time) =
                    ss_poles_from_object_async(&object, BUILTIN_NAME).await?;
                Ok(Self::from_poles(poles, sample_time))
            }
            Value::Object(object) => Err(damp_error(
                &DAMP_ERROR_UNSUPPORTED_MODEL,
                format!(
                    "damp: unsupported model class '{}'; supported classes are tf and ss",
                    object.class_name()
                ),
            )),
            other => Err(damp_error(
                &DAMP_ERROR_INVALID_MODEL,
                format!(
                    "damp: expected a tf or ss object, got {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            )),
        }
    }

    fn from_poles(poles: Vec<Complex64>, sample_time: f64) -> Self {
        let mut modes = poles
            .into_iter()
            .map(|pole| {
                let is_zero = pole.re == 0.0 && pole.im == 0.0;
                let is_one = pole.re == 1.0 && pole.im == 0.0;
                let is_infinite = pole.re.is_infinite() || pole.im.is_infinite();
                if sample_time > 0.0 {
                    if is_zero {
                        return DampingMode {
                            pole,
                            wn: f64::INFINITY,
                            zeta: 1.0,
                        };
                    }
                    if is_one {
                        return DampingMode {
                            pole,
                            wn: 0.0,
                            zeta: -1.0,
                        };
                    }
                    if is_infinite {
                        return DampingMode {
                            pole,
                            wn: f64::INFINITY,
                            zeta: -1.0,
                        };
                    }
                } else if is_zero {
                    return DampingMode {
                        pole,
                        wn: 0.0,
                        zeta: -1.0,
                    };
                } else if is_infinite {
                    return DampingMode {
                        pole,
                        wn: f64::INFINITY,
                        zeta: -1.0,
                    };
                }
                let equivalent = if sample_time > 0.0 {
                    pole.ln() / sample_time
                } else {
                    pole
                };
                let wn = equivalent.norm();
                let zeta = if wn <= EPS {
                    f64::NAN
                } else {
                    -equivalent.re / wn
                };
                DampingMode { pole, wn, zeta }
            })
            .collect::<Vec<_>>();
        modes.sort_by(compare_modes);
        Self { modes }
    }

    fn wn_value(&self) -> BuiltinResult<Value> {
        real_column(self.modes.iter().map(|mode| mode.wn).collect())
    }

    fn zeta_value(&self) -> BuiltinResult<Value> {
        real_column(self.modes.iter().map(|mode| mode.zeta).collect())
    }

    fn poles_value(&self) -> BuiltinResult<Value> {
        output_complex_column(
            self.modes.iter().map(|mode| mode.pole).collect(),
            BUILTIN_NAME,
        )
    }
}

fn compare_modes(lhs: &DampingMode, rhs: &DampingMode) -> std::cmp::Ordering {
    lhs.wn
        .total_cmp(&rhs.wn)
        .then_with(|| lhs.zeta.total_cmp(&rhs.zeta))
        .then_with(|| lhs.pole.re.total_cmp(&rhs.pole.re))
        .then_with(|| lhs.pole.im.total_cmp(&rhs.pole.im))
}

fn real_column(data: Vec<f64>) -> BuiltinResult<Value> {
    let rows = data.len();
    Tensor::new(data, vec![rows, 1])
        .map(Value::Tensor)
        .map_err(|err| {
            damp_error(
                &DAMP_ERROR_INTERNAL,
                format!("damp: failed to build output tensor: {err}"),
            )
        })
}

fn damp_error(
    descriptor: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> crate::RuntimeError {
    control_error(
        BUILTIN_NAME,
        descriptor
            .identifier
            .expect("damp error descriptor identifier"),
        message,
    )
}

#[cfg(test)]
mod tests;
