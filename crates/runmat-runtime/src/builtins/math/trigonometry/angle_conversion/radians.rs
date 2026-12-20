use super::super::inverse_helpers::{map_complex_tensor, map_real_tensor, reject_excess_outputs};
use crate::builtins::common::{random_args::complex_tensor_into_value, tensor::tensor_into_value};
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult};
use num_complex::Complex64;
use runmat_macros::runtime_builtin;
use runmat_value::Value;

#[derive(Clone, Copy)]
enum Angle {
    Cot,
    Csc,
    Signed,
    Positive,
}

impl Angle {
    fn real(self, x: f64, pi: f64) -> f64 {
        let tau = 2. * pi;
        match self {
            Self::Cot => x.tan().recip(),
            Self::Csc => x.sin().recip(),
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
        // Scale by exp(-|y|) before division so the hyperbolic terms cannot overflow.
        let (s, c) = x.sin_cos();
        let e = (-y.abs()).exp();
        let ch = 1. + e * e;
        let sh = (-(-2. * y.abs()).exp_m1()).copysign(y);
        let numerator = if matches!(self, Self::Cot) {
            Complex64::new(c * ch, -s * sh)
        } else {
            Complex64::new(2. * e, 0.)
        };
        let denominator = Complex64::new(s * ch, c * sh);
        let scale = denominator.re.abs().max(denominator.im.abs());
        let z = (numerator / scale) / (denominator / scale);
        (z.re, z.im)
    }
    async fn apply(self, name: &'static str, value: Value) -> BuiltinResult<Value> {
        reject_excess_outputs(name)?;
        let input = gather_if_needed_async(&value).await?;
        let real = |x| self.real(x, std::f64::consts::PI);
        let complex = matches!(self, Self::Cot | Self::Csc);
        Ok(match input {
            Value::Num(x) => Value::Num(real(x)),
            Value::Tensor(t) if t.integer_storage().is_none() => {
                tensor_into_value(map_real_tensor(t, name, real, |x| {
                    self.real(x as f64, std::f32::consts::PI as f64) as f32
                })?)
            }
            Value::Complex(x, y) if complex => {
                let (r, i) = self.complex((x, y));
                Value::Complex(r, i)
            }
            Value::ComplexTensor(t) if complex => complex_tensor_into_value(map_complex_tensor(
                t,
                name,
                |z| self.complex(z),
                |(x, y)| {
                    let (r, i) = self.complex((x as f64, y as f64));
                    (r as f32, i as f32)
                },
            )?),
            _ => {
                return Err(build_runtime_error(format!(
                    "{name}: expected dense {}floating-point angles",
                    if complex { "" } else { "real " }
                ))
                .with_identifier(format!("RunMat:{name}:InvalidInput"))
                .with_builtin(name)
                .build())
            }
        })
    }
}

#[runtime_builtin(
    name = "cot",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn cot_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Cot.apply("cot", x).await
}

#[runtime_builtin(
    name = "csc",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn csc_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Csc.apply("csc", x).await
}

#[runtime_builtin(
    name = "wrapToPi",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn wraptopi_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Signed.apply("wrapToPi", x).await
}

#[runtime_builtin(
    name = "wrapTo2Pi",
    binding_variant = "default",
    builtin_path = "crate::builtins::math::trigonometry::angle_conversion::radians"
)]
pub(crate) async fn wrapto2pi_builtin(x: Value) -> BuiltinResult<Value> {
    Angle::Positive.apply("wrapTo2Pi", x).await
}
