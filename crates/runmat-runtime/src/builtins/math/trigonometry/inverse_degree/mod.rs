//! Inverse angles and reciprocal functions share shape, type and device handling.
//!
//! These routes deliberately use the numerical host owner. Resident inputs
//! gather and publish through the original provider; no degree-specific
//! provider hook or profitable-placement estimate is claimed.
use num_complex::Complex64;
use runmat_accelerate_api::{GpuTensorHandle, GpuTensorStorage};
use runmat_builtins::{BuiltinErrorDescriptor, BuiltinExtensionDescriptor};
use runmat_value::{ComplexTensor, Tensor, Value};

use crate::builtins::common::{random_args::complex_tensor_into_value, tensor};
use crate::execution::RootedValueLease;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

mod asec;
mod acsc;
mod acot;
mod asech;
mod acsch;
mod acoth;
mod csch;
mod acosd;
mod acotd;
mod acscd;
mod asecd;
mod asind;
mod atand;

#[cfg(target_arch = "wasm32")]
pub(crate) use acosd::__runmat_wasm_register_builtin_acosd_builtin;
#[cfg(target_arch = "wasm32")]
pub(crate) use acotd::__runmat_wasm_register_builtin_acotd_builtin;
#[cfg(target_arch = "wasm32")]
pub(crate) use acscd::__runmat_wasm_register_builtin_acscd_builtin;
#[cfg(target_arch = "wasm32")]
pub(crate) use asecd::__runmat_wasm_register_builtin_asecd_builtin;
#[cfg(target_arch = "wasm32")]
pub(crate) use asind::__runmat_wasm_register_builtin_asind_builtin;
#[cfg(target_arch = "wasm32")]
pub(crate) use atand::__runmat_wasm_register_builtin_atand_builtin;

#[cfg(target_arch = "wasm32")]
pub(crate) use asec::__runmat_wasm_register_builtin_asec_builtin;

#[cfg(target_arch = "wasm32")]
pub(crate) use acsc::__runmat_wasm_register_builtin_acsc_builtin;

#[cfg(target_arch = "wasm32")]
pub(crate) use acot::__runmat_wasm_register_builtin_acot_builtin;

#[cfg(target_arch = "wasm32")]
pub(crate) use asech::__runmat_wasm_register_builtin_asech_builtin;

#[cfg(target_arch = "wasm32")]
pub(crate) use acsch::__runmat_wasm_register_builtin_acsch_builtin;

#[cfg(target_arch = "wasm32")]
pub(crate) use acoth::__runmat_wasm_register_builtin_acoth_builtin;

#[cfg(target_arch = "wasm32")]
pub(crate) use csch::__runmat_wasm_register_builtin_csch_builtin;

const RAD_TO_DEG: f64 = 180.0 / std::f64::consts::PI;

use runmat_builtins::InverseDegree as Function;

trait Evaluate {
    fn evaluate_real(self, input: f64) -> Complex64;
    fn evaluate(self, input: Complex64) -> Complex64;
}

pub(super) struct Spec {
    name: &'static str,
    function: Function,
    invalid_input: &'static BuiltinErrorDescriptor,
    internal: &'static BuiltinErrorDescriptor,
    integer: &'static BuiltinExtensionDescriptor,
    logical: &'static BuiltinExtensionDescriptor,
    character: &'static BuiltinExtensionDescriptor,
    gpu_complex: &'static BuiltinExtensionDescriptor,
}

// Keep subnormal results when sinh(x) would overflow before inversion.
fn csch_real(x: f64) -> f64 {
    if x.abs() < 20.0 {
        x.sinh().recip()
    } else {
        ((std::f64::consts::LN_2 - x.abs()).exp()).copysign(x)
    }
}

fn reciprocal(z: Complex64) -> Complex64 {
    let scale = z.re.abs().max(z.im.abs());
    if scale.is_infinite() {
        return Complex64::new(0.0f64.copysign(z.re), 0.0f64.copysign(-z.im));
    }
    let w = z / scale;
    w.conj() / w.norm_sqr() / scale
}

// acosh(1/x) without overflowing the reciprocal near zero.
fn inverse_magnitude(x: f64) -> f64 {
    ((1.0 - x) * (1.0 + x)).sqrt().ln_1p() - x.abs().ln()
}

impl Evaluate for Function {
    fn evaluate_real(self, input: f64) -> Complex64 {
        if input.is_nan() {
            return Complex64::new(f64::NAN, 0.0);
        }
        use std::f64::consts::{FRAC_PI_2, PI};
        let real = |v| Complex64::new(v, 0.);
        match self {
            Self::Csch => return real(csch_real(input)),
            Self::Arccot => {
                return real(if input == 0. {
                    FRAC_PI_2
                } else {
                    input.recip().atan()
                })
            }
            Self::Arcsec if input.abs() >= 1. => return real(input.recip().acos()),
            Self::Arcsec => {
                return Complex64::new(if input < 0. { PI } else { 0. }, -inverse_magnitude(input))
            }
            Self::Arccsc if input.abs() >= 1. => return real(input.recip().asin()),
            Self::Arccsc => {
                return Complex64::new(
                    FRAC_PI_2.copysign(input),
                    inverse_magnitude(input).copysign(-input),
                )
            }
            Self::Asech if input.abs() <= 1. => {
                return Complex64::new(inverse_magnitude(input), if input < 0. { PI } else { 0. })
            }
            Self::Asech => return Complex64::new(0., input.recip().acos()),
            Self::Acsch if input.abs() < 1. => {
                return real(((1. + input.hypot(1.)).ln() - input.abs().ln()).copysign(input))
            }
            Self::Acsch => return real(input.recip().asinh()),
            Self::Acoth if input.abs() < 1. => return Complex64::new(input.atanh(), FRAC_PI_2),
            Self::Acoth => return real(input.recip().atanh()),
            _ => {}
        }
        if matches!(self, Self::Acos | Self::Asec) {
            let cosine = if matches!(self, Self::Asec) {
                input.recip()
            } else {
                input
            };
            let (real, imaginary) = if (-1.0..=1.0).contains(&cosine) {
                (cosine.acos(), 0.0)
            } else if cosine > 1.0 {
                (0.0, -cosine.acosh())
            } else {
                (std::f64::consts::PI, -(-cosine).acosh())
            };
            return Complex64::new(real * RAD_TO_DEG, imaginary * RAD_TO_DEG);
        }
        if matches!(self, Self::Acsc) && input.abs() < 1.0 {
            return Complex64::new(input.recip(), 0.0).asin() * RAD_TO_DEG;
        }
        let real_radians = match self {
            Self::Asin if (-1.0..=1.0).contains(&input) => Some(input.asin()),
            Self::Atan => Some(input.atan()),
            Self::Acsc if input.abs() >= 1.0 => Some(input.recip().asin()),
            Self::Acot if input == 0.0 => Some(std::f64::consts::FRAC_PI_2),
            Self::Acot => Some(input.recip().atan()),
            _ => None,
        };
        real_radians.map_or_else(
            || self.evaluate(Complex64::new(input, 0.0)),
            |radians| Complex64::new(radians * RAD_TO_DEG, 0.0),
        )
    }

    fn evaluate(self, input: Complex64) -> Complex64 {
        if input.im == 0.0
            && matches!(
                self,
                Self::Arcsec
                    | Self::Arccsc
                    | Self::Arccot
                    | Self::Asech
                    | Self::Acsch
                    | Self::Acoth
                    | Self::Csch
            )
        {
            return self.evaluate_real(input.re);
        }
        let radians = match self {
            Self::Arcsec => return reciprocal(input).acos(),
            Self::Arccsc => return reciprocal(input).asin(),
            Self::Arccot => return reciprocal(input).atan(),
            Self::Asech => return reciprocal(input).acosh(),
            Self::Acsch => return reciprocal(input).asinh(),
            Self::Acoth => return reciprocal(input).atanh(),
            Self::Csch => return reciprocal(input.sinh()),
            Self::Asin => input.asin(),
            Self::Acos => input.acos(),
            Self::Atan => input.atan(),
            Self::Asec => (Complex64::new(1.0, 0.0) / input).acos(),
            Self::Acsc => (Complex64::new(1.0, 0.0) / input).asin(),
            Self::Acot if input == Complex64::new(0.0, 0.0) => {
                Complex64::new(std::f64::consts::FRAC_PI_2, 0.0)
            }
            Self::Acot => (Complex64::new(1.0, 0.0) / input).atan(),
        };
        radians * RAD_TO_DEG
    }
}

pub(super) async fn execute(spec: &'static Spec, value: Value) -> BuiltinResult<Value> {
    let _input = RootedValueLease::for_values(std::iter::once(&value))
        .map_err(|cause| cause.into_runtime_error())?;
    super::inverse_helpers::reject_excess_outputs(spec.name)?;
    super::inverse_helpers::ensure_input_extensions(
        &value,
        spec.name,
        spec.integer,
        spec.logical,
        spec.character,
    )?;
    crate::builtins::common::validation::ensure_runmat_real_integer_f64_boundary(
        &value,
        spec.integer,
        runmat_builtins::BuiltinCatalogIdentity { name: spec.name },
        spec.invalid_input,
        "X",
    )
    .await?;
    if crate::builtins::common::validation::is_typed_complex_integer(&value) {
        return Err(error(
            spec,
            spec.invalid_input,
            "complex integer input is unsupported",
        ));
    }
    // Avoid walking nested fields on invalid container arguments.
    if !matches!(
        value,
        Value::Num(_)
            | Value::Int(_)
            | Value::Complex(..)
            | Value::Tensor(_)
            | Value::ComplexTensor(_)
            | Value::GpuTensor(_)
            | Value::CharArray(_)
            | Value::Bool(_)
            | Value::LogicalArray(_)
    ) {
        return Err(error(
            spec,
            spec.invalid_input,
            "expected dense numeric input",
        ));
    }
    spec.function
        .input(&crate::value_fact::value_fact(&value))
        .map_err(|(_, reason)| error(spec, spec.invalid_input, reason))?;
    match value {
        Value::GpuTensor(handle) => gpu(spec, handle).await,
        other => host(spec, other),
    }
}

async fn gpu(spec: &'static Spec, handle: GpuTensorHandle) -> BuiltinResult<Value> {
    if runmat_accelerate_api::handle_storage(&handle) == GpuTensorStorage::ComplexInterleaved {
        return super::inverse_helpers::resident_complex::compute(handle, spec.name, |value| {
            host(spec, value)
        })
        .await;
    }
    super::inverse_helpers::real_fallback::compute(handle, spec.name, spec.gpu_complex, |tensor| {
        map_real(spec, tensor)
    })
    .await
}

fn host(spec: &Spec, value: Value) -> BuiltinResult<Value> {
    match value {
        Value::Complex(re, im) => {
            let result = spec.function.evaluate(Complex64::new(re, im));
            Ok(Value::Complex(result.re, result.im))
        }
        Value::ComplexTensor(tensor) => map_complex(spec, tensor),
        Value::CharArray(chars) => {
            let tensor = Tensor::new(
                chars
                    .data()
                    .iter()
                    .map(|character| u32::from(*character) as f64)
                    .collect(),
                vec![chars.rows, chars.cols],
            )
            .map_err(|detail| error(spec, spec.invalid_input, detail))?;
            map_real(spec, tensor)
        }
        Value::String(_) | Value::StringArray(_) => {
            Err(error(spec, spec.invalid_input, "expected numeric input"))
        }
        other => {
            let tensor = tensor::value_into_tensor_for(spec.name, other)
                .map_err(|detail| error(spec, spec.invalid_input, detail))?;
            map_real(spec, tensor)
        }
    }
}

fn map_real(spec: &Spec, tensor: Tensor) -> BuiltinResult<Value> {
    super::inverse_helpers::map_real_tensor_promoting(
        tensor,
        spec.name,
        |value| {
            let result = spec.function.evaluate_real(value);
            (result.re, result.im)
        },
        |value| {
            let result = spec.function.evaluate_real(f64::from(value));
            (result.re as f32, result.im as f32)
        },
    )
    .map_err(|cause| contextual_error(spec, spec.internal, cause))
}

fn map_complex(spec: &Spec, tensor: ComplexTensor) -> BuiltinResult<Value> {
    super::inverse_helpers::map_complex_tensor(
        tensor,
        spec.name,
        |(re, im)| {
            let result = spec.function.evaluate(Complex64::new(re, im));
            (result.re, result.im)
        },
        |(re, im)| {
            let result = spec
                .function
                .evaluate(Complex64::new(f64::from(re), f64::from(im)));
            (result.re as f32, result.im as f32)
        },
    )
    .map(complex_tensor_into_value)
    .map_err(|cause| contextual_error(spec, spec.internal, cause))
}

fn contextual_error(
    spec: &Spec,
    descriptor: &'static BuiltinErrorDescriptor,
    cause: RuntimeError,
) -> RuntimeError {
    let mut contextual = error(spec, descriptor, cause.message());
    contextual.source = Some(Box::new(cause));
    contextual
}

fn error(
    spec: &Spec,
    descriptor: &'static BuiltinErrorDescriptor,
    detail: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder =
        build_runtime_error(format!("{}: {detail}", descriptor.message)).with_builtin(spec.name);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_value::NumericDType;

    #[test]
    fn degree_contracts_match_execution_across_promotion_boundaries() {
        use crate::value_fact::value_fact;
        use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call};
        use runmat_types::{
            CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
            ValueKindFact,
        };
        use runmat_value::{IntValue, SparseTensor};
        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let sparse = SparseTensor::new(2, 1, vec![0, 1], vec![0], vec![1.]).unwrap();
        for name in [
            "acosd", "asind", "atand", "acotd", "asecd", "acscd", "asec", "acsc", "acot", "asech",
            "acsch", "acoth", "csch",
        ] {
            let entry = builtin_catalog_entry_by_name(name).unwrap();
            assert_eq!(entry.descriptor.signatures.len(), 1);
            {
                let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
                for value in [Value::Int(IntValue::I32(1)), Value::Bool(true)] {
                    let error = futures::executor::block_on(
                        crate::call_builtin_sequence_async_with_outputs(name, &[value], 1),
                    )
                    .err()
                    .expect("strict mode must reject extension input");
                    assert!(
                        error
                            .identifier()
                            .is_some_and(|id| id.starts_with("RunMat:compatibility:")),
                        "{name} {error:?}"
                    );
                }
            }
            for (args, valid) in [
                (vec![], false),
                (vec![Value::Num(1.), Value::Num(2.)], false),
                (vec![Value::Num(0.5)], true),
                (
                    vec![Value::Tensor(Tensor::new(vec![0.5], vec![1, 1]).unwrap())],
                    true,
                ),
                (
                    vec![Value::Tensor(
                        Tensor::from_f32(vec![0.5], vec![1, 1]).unwrap(),
                    )],
                    true,
                ),
                (vec![Value::Num(-1.)], true),
                (vec![Value::Num(2.)], true),
                (vec![Value::Complex(1., 0.5)], true),
                (vec![Value::Int(IntValue::I32(1))], true),
                (vec![Value::Bool(true)], true),
                (
                    vec![Value::Tensor(
                        Tensor::from_f32(vec![0.5, 2.], vec![1, 2]).unwrap(),
                    )],
                    true,
                ),
                (vec![Value::String("text".into())], false),
                (vec![Value::SparseTensor(sparse.clone())], false),
            ] {
                for n in 0..=2 {
                    let literals = match args.as_slice() {
                        [Value::Num(x)] => LiteralContext::new(vec![LiteralValue::Number(*x)]),
                        _ => LiteralContext::default(),
                    };
                    let request = CallRequest {
                        arguments: args.iter().map(value_fact).collect(),
                        literals,
                        outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
                    };
                    let inferred = infer_catalog_call(entry, &request);
                    let actual = futures::executor::block_on(
                        crate::call_builtin_sequence_async_with_outputs(name, &args, n),
                    );
                    let expected = valid && n <= 1;
                    assert_eq!(
                        inferred.diagnostics.is_empty(),
                        expected,
                        "{name} {args:?} {n} {:?}",
                        inferred.diagnostics
                    );
                    assert_eq!(
                        actual.is_ok(),
                        expected,
                        "{name} {args:?} {n} {:?}",
                        actual.as_ref().err()
                    );
                    if expected && n == 1 {
                        let result = actual.unwrap();
                        assert_eq!(result.value().len(), 1);
                        let observed = value_fact(result.value().iter().next().unwrap());
                        let [output] = inferred.outputs.as_slice() else {
                            panic!("unexpected {name} outputs")
                        };
                        if matches!(args[0], Value::Num(_) | Value::Complex(..))
                            || matches!(name, "atand" | "acotd" | "acot" | "acsch" | "csch")
                        {
                            assert_eq!(observed.kind, output.kind, "{name} {args:?}");
                        } else {
                            assert_eq!(output.kind, ValueKindFact::Unknown);
                        }
                        assert!(observed.shape.is_proven_equivalent(&output.shape), "{name}");
                        assert_eq!(observed.storage, output.storage, "{name}");
                    }
                }
            }
        }
    }

    #[test]
    fn canonical_scalars_and_complex_promotion() {
        for (spec, input, expected) in [
            (&asec::SPEC, 2., std::f64::consts::FRAC_PI_3),
            (&acsc::SPEC, 2., std::f64::consts::FRAC_PI_6),
            (&acot::SPEC, -1., -std::f64::consts::FRAC_PI_4),
            (&asech::SPEC, 0.5, 2.0f64.acosh()),
            (&acsch::SPEC, -0.5, -2.0f64.asinh()),
            (&acoth::SPEC, 2., 0.5f64.atanh()),
            (&csch::SPEC, 1., 1. / 1.0f64.sinh()),
            (&asind::SPEC, 1.0, 90.0),
            (&acosd::SPEC, 0.0, 90.0),
            (&atand::SPEC, 1.0, 45.0),
            (&asecd::SPEC, 1.0, 0.0),
            (&acscd::SPEC, 1.0, 90.0),
            (&acotd::SPEC, 0.0, 90.0),
        ] {
            let result = futures::executor::block_on(execute(spec, Value::Num(input))).unwrap();
            let Value::Num(actual) = result else {
                panic!("{} returned a non-real scalar", spec.name)
            };
            assert!((actual - expected).abs() < 1e-12, "{}", spec.name);
        }
        for (spec, input) in [
            (&asind::SPEC, 2.0),
            (&acosd::SPEC, 2.0),
            (&asecd::SPEC, 0.5),
            (&acscd::SPEC, 0.5),
        ] {
            let result = futures::executor::block_on(execute(spec, Value::Num(input))).unwrap();
            assert!(
                matches!(result, Value::Complex(_, _)),
                "{} must promote",
                spec.name
            );
        }
    }

    #[test]
    fn single_and_complex_array_shapes_are_preserved() {
        let input = Value::Tensor(Tensor::from_f32(vec![-1.0, 0.0, 1.0], vec![1, 3]).unwrap());
        let result = futures::executor::block_on(execute(&atand::SPEC, input)).unwrap();
        let Value::Tensor(result) = result else {
            panic!("single real array")
        };
        assert_eq!(result.shape(), &[1, 3]);
        assert_eq!(result.numeric_dtype(), NumericDType::F32);

        let input = Value::ComplexTensor(
            ComplexTensor::from_f32(vec![(1.0, 1.0), (0.0, -1.0)], vec![1, 2]).unwrap(),
        );
        let result = futures::executor::block_on(execute(&acotd::SPEC, input)).unwrap();
        let Value::ComplexTensor(result) = result else {
            panic!("single complex array")
        };
        assert_eq!(result.shape(), &[1, 2]);
        assert_eq!(result.numeric_dtype(), NumericDType::F32);
    }

    #[test]
    fn reciprocal_functions_cover_limits_complex_values_and_shapes() {
        use std::f64::consts::{FRAC_PI_2, PI};
        use Function::*;
        for (f, x, y) in [
            (Arcsec, 2., PI / 3.),
            (Arccsc, -2., -PI / 6.),
            (Arccot, 0., FRAC_PI_2),
            (Acsch, -1., -1f64.asinh()),
            (Asech, 0.5, 2f64.acosh()),
            (Acoth, 2., 0.5f64.atanh()),
            (Csch, 1., 1f64.sinh().recip()),
        ] {
            assert!((f.evaluate_real(x) - Complex64::new(y, 0.)).norm() < 1e-14);
            assert!(f.evaluate_real(f64::NAN).re.is_nan());
        }
        assert_eq!(Csch.evaluate_real(-0.).re, f64::NEG_INFINITY);
        assert_eq!(Csch.evaluate_real(f64::INFINITY).re, 0.);
        assert!(Csch.evaluate_real(720.).re > 0.);
        assert!(Acsch.evaluate_real(f64::from_bits(1)).re.is_finite());
        assert_eq!(Acoth.evaluate_real(1.).re, f64::INFINITY);
        assert_eq!(Asech.evaluate_real(-1.).im, PI);
        assert!(Arcsec.evaluate_real(0.5).im < 0.);
        let z = Complex64::new(1.5, -0.75);
        assert!((Csch.evaluate(z) * z.sinh() - 1.).norm() < 1e-12);
        for value in [
            Arcsec.evaluate(z).cos(),
            Arccsc.evaluate(z).sin(),
            Arccot.evaluate(z).tan(),
            Asech.evaluate(z).cosh(),
            Acsch.evaluate(z).sinh(),
            Acoth.evaluate(z).tanh(),
        ] {
            assert!((value * z - 1.).norm() < 1e-12);
        }
        for spec in [
            &asec::SPEC,
            &acsc::SPEC,
            &acot::SPEC,
            &asech::SPEC,
            &acsch::SPEC,
            &acoth::SPEC,
            &csch::SPEC,
        ] {
            for shape in [vec![2, 1, 3], vec![0, 3]] {
                let input = Value::Tensor(
                    Tensor::from_f32(vec![1.; shape.iter().product()], shape.clone()).unwrap(),
                );
                let Value::Tensor(t) = futures::executor::block_on(execute(spec, input)).unwrap()
                else {
                    panic!("{}", spec.name)
                };
                assert_eq!(t.shape(), shape.as_slice());
                assert_eq!(t.numeric_dtype(), NumericDType::F32);
            }
        }
    }
}
