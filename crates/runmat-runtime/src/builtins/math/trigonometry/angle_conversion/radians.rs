use super::super::inverse_helpers::{map_complex_tensor, map_real_tensor};
use crate::builtins::common::validation::{
    value_has_logical_class, value_has_native_integer_class,
};
use crate::builtins::common::{random_args::complex_tensor_into_value, tensor::tensor_into_value};
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult};
use num_complex::Complex64;
use runmat_builtins::AngleForm;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[derive(Clone, Copy)]
enum Angle {
    Cot,
    Csc,
    Sec,
    Sech,
    Coth,
    Cotd,
    Signed,
    Positive,
}

// Reduce in degrees first. Even the doubles immediately adjacent to a pole
// must retain their distance from it after conversion to radians.
fn degree_sin_cos(x: f64) -> (f64, f64) {
    if !x.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let phase = x % 360.0;
    let quadrant = (phase / 90.0).round();
    let offset = phase - quadrant * 90.0;
    let (s, c) = if offset.abs() == 45.0 {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        (h.copysign(offset), h)
    } else {
        offset.to_radians().sin_cos()
    };
    match quadrant as i32 {
        0 | -4 | 4 => (s, c),
        1 | -3 => (c, -s),
        2 | -2 if offset == 0.0 => (0.0, -1.0),
        2 | -2 => (-s, -c),
        _ => (-c, s),
    }
}

impl Angle {
    fn real(self, x: f64, pi: f64) -> f64 {
        let tau = 2. * pi;
        match self {
            Self::Cot => x.tan().recip(),
            Self::Csc => x.sin().recip(),
            Self::Sec => x.cos().recip(),
            Self::Coth => x.tanh().recip(),
            Self::Sech => {
                // 1/cosh(x) is still representable for some x where cosh overflows.
                let e = (-0.5 * x.abs()).exp();
                2.0 * e * e / (1.0 + (e * e).powi(2))
            }
            Self::Cotd => {
                let (s, c) = degree_sin_cos(x);
                c / s
            }
            Self::Signed => {
                let r = x % tau;
                if r > pi {
                    r - tau
                } else if r < -pi {
                    r + tau
                } else {
                    r
                }
            }
            Self::Positive => {
                let r = x.rem_euclid(tau);
                if r == 0. {
                    if x > 0. {
                        tau
                    } else {
                        0.
                    }
                } else {
                    r
                }
            }
        }
    }
    fn complex(self, (x, y): (f64, f64)) -> (f64, f64) {
        if y == 0. {
            return (self.real(x, std::f64::consts::PI), 0.);
        }
        // sech(z) = sec(iz) and coth(z) = i*cot(iz).
        let ((s, c), height) = match self {
            Self::Sech | Self::Coth => ((-y).sin_cos(), x),
            Self::Cotd => (degree_sin_cos(x), y.to_radians()),
            _ => (x.sin_cos(), y),
        };
        // Scale both trigonometric functions by 2*exp(-|height|) to avoid
        // overflowing sinh and cosh. exp_m1 keeps tiny imaginary parts.
        let e = (-0.5 * height.abs()).exp();
        let twice_decay = 2.0 * e * e;
        let ch = 1.0 + (e * e).powi(2);
        let sh = (-(-2.0 * height.abs()).exp_m1()).copysign(height);
        let sin = Complex64::new(s * ch, c * sh);
        let cos = Complex64::new(c * ch, -s * sh);
        let denominator = if matches!(self, Self::Sec | Self::Sech) {
            cos
        } else {
            sin
        };
        let scale = denominator.re.abs().max(denominator.im.abs());
        let normalized = denominator / scale;
        let z = if matches!(self, Self::Cot | Self::Cotd | Self::Coth) {
            // cos(z)*conj(sin(z)) contains ch²-sh². Evaluating that
            // difference directly loses the small real part for large heights.
            let norm = normalized.norm_sqr();
            Complex64::new(
                (s / scale) * c * twice_decay.powi(2) / norm / scale,
                -(sh / scale) * ch / norm / scale,
            )
        } else {
            (Complex64::new(twice_decay, 0.0) / normalized) / scale
        };
        if matches!(self, Self::Coth) {
            (-z.im, z.re)
        } else {
            (z.re, z.im)
        }
    }
    async fn apply(self, form: AngleForm, value: Value) -> BuiltinResult<Value> {
        let name = form.entry.identity.name;
        let outputs = crate::output_count::current_output_count().unwrap_or(1);
        let error = |descriptor: &runmat_builtins::BuiltinErrorDescriptor, message: String| {
            let mut builder = build_runtime_error(message).with_builtin(name);
            if let Some(identifier) = descriptor.identifier {
                builder = builder.with_identifier(identifier);
            }
            builder.build()
        };
        if !form.entry.descriptor.accepts_counts(1, outputs) {
            let descriptor = &form.entry.descriptor.errors[1];
            return Err(error(descriptor, descriptor.message.into()));
        }

        let real = |x| self.real(x, std::f64::consts::PI);
        let invalid = || {
            error(
                &form.entry.descriptor.errors[0],
                format!(
                    "{name}: expected dense {}floating-point angles",
                    if form.accepts_complex { "" } else { "real " }
                ),
            )
        };
        if value_has_native_integer_class(&value) || value_has_logical_class(&value) {
            return Err(invalid());
        }
        let input = gather_if_needed_async(&value).await?;
        // Only inspect numeric payloads. Invalid containers can hold deep
        // object graphs that need no traversal to reject an angle argument.
        if !matches!(
            input,
            Value::Num(_) | Value::Tensor(_) | Value::Complex(..) | Value::ComplexTensor(_)
        ) || !form.accepts_input(&crate::value_fact::value_fact(&input))
        {
            return Err(invalid());
        }
        Ok(match input {
            Value::Num(x) => Value::Num(real(x)),
            Value::Tensor(t) => tensor_into_value(map_real_tensor(t, name, real, |x| {
                self.real(x as f64, std::f32::consts::PI as f64) as f32
            })?),
            Value::Complex(x, y) => {
                let (r, i) = self.complex((x, y));
                Value::Complex(r, i)
            }
            Value::ComplexTensor(t) => complex_tensor_into_value(map_complex_tensor(
                t,
                name,
                |z| self.complex(z),
                |(x, y)| {
                    let (r, i) = self.complex((x as f64, y as f64));
                    (r as f32, i as f32)
                },
            )?),
            _ => return Err(invalid()),
        })
    }
}

#[runtime_builtin(
    name = "cot",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn cot_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Cot.apply(AngleForm::COT, x).await
}

#[runtime_builtin(
    name = "csc",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn csc_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Csc.apply(AngleForm::CSC, x).await
}

#[runtime_builtin(
    name = "sec",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn sec_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Sec.apply(AngleForm::SEC, x).await
}

#[runtime_builtin(
    name = "sech",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn sech_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Sech.apply(AngleForm::SECH, x).await
}

#[runtime_builtin(
    name = "coth",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn coth_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Coth.apply(AngleForm::COTH, x).await
}

#[runtime_builtin(
    name = "cotd",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn cotd_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Cotd.apply(AngleForm::COTD, x).await
}

#[runtime_builtin(
    name = "wrapToPi",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn wraptopi_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Signed.apply(AngleForm::WRAP_PI, x).await
}

#[runtime_builtin(
    name = "wrapTo2Pi",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn wrapto2pi_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Positive.apply(AngleForm::WRAP_TAU, x).await
}
