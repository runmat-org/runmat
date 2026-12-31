use super::*;
use futures::executor::block_on;
use num_complex::Complex64;
use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call};
use runmat_types::{
    CallRequest, LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount,
};
use runmat_value::{ComplexTensor, NumericDType, Tensor};

const FAMILIES: [BesselFamily; 5] = [
    BesselFamily::I,
    BesselFamily::K,
    BesselFamily::Y,
    BesselFamily::H,
    BesselFamily::J,
];

fn evaluate(family: BesselFamily, order: Value, second: Value, tail: Vec<Value>) -> Value {
    block_on(run(
        family,
        None,
        order,
        second,
        crate::builtins::common::test_support::builtin_arguments(tail),
    ))
    .unwrap()
}

fn scalar(
    family: BesselFamily,
    order: f64,
    z: Value,
    kind: Option<f64>,
    scale: Option<f64>,
) -> Complex64 {
    let (second, mut tail) = match kind {
        Some(k) => (Value::Num(k), vec![z]),
        None => (z, Vec::new()),
    };
    tail.extend(scale.map(Value::Num));
    match evaluate(family, Value::Num(order), second, tail) {
        Value::Num(x) => Complex64::new(x, 0.0),
        Value::Complex(x, y) => Complex64::new(x, y),
        other => panic!("expected scalar, got {other:?}"),
    }
}

fn close(actual: Complex64, expected: Complex64) {
    assert!(
        (actual - expected).norm() <= 3e-12 * expected.norm().max(1.0),
        "{actual} vs {expected}"
    );
}

#[test]
fn unit_argument_and_hankel_kind() {
    use BesselFamily::*;
    for (family, real, imag) in [
        (I, 1.2660658777520082, 0.0),
        (K, 0.42102443824070834, 0.0),
        (Y, 0.08825696421567696, 0.0),
        (H, 0.7651976865579666, 0.08825696421567696),
    ] {
        let expected = Complex64::new(real, imag);
        close(scalar(family, 0.0, Value::Num(1.0), None, None), expected);
        if family == H {
            for kind in [1., 2.] {
                close(
                    scalar(H, 0.0, Value::Num(1.0), Some(kind), Some(0.0)),
                    if kind == 1.0 {
                        expected
                    } else {
                        expected.conj()
                    },
                );
            }
        }
    }
}

#[test]
fn half_order_closed_forms_cover_complex_scaling_and_reflection() {
    use BesselFamily::*;
    let z = Complex64::new(1.25, -0.75);
    let a = (Complex64::new(2.0 / std::f64::consts::PI, 0.0) / z).sqrt();
    let j = a * z.sin();
    let y = -a * z.cos();
    let iz = Complex64::new(-z.im, z.re);
    for (family, order, kind, expected, scale) in [
        (
            I,
            0.5,
            None,
            a * z.sinh(),
            Complex64::new((-z.re.abs()).exp(), 0.0),
        ),
        (
            I,
            -0.5,
            None,
            a * z.cosh(),
            Complex64::new((-z.re.abs()).exp(), 0.0),
        ),
        (
            K,
            -0.5,
            None,
            a * std::f64::consts::FRAC_PI_2 * (-z).exp(),
            z.exp(),
        ),
        (Y, 0.5, None, y, Complex64::new((-z.im.abs()).exp(), 0.0)),
        (Y, -0.5, None, j, Complex64::new((-z.im.abs()).exp(), 0.0)),
        (H, 0.5, Some(1.), j + Complex64::i() * y, (-iz).exp()),
        (H, 0.5, Some(2.), j - Complex64::i() * y, iz.exp()),
    ] {
        let arg = Value::Complex(z.re, z.im);
        close(scalar(family, order, arg.clone(), kind, None), expected);
        close(
            scalar(family, order, arg, kind, Some(1.0)),
            expected * scale,
        );
    }
}

#[test]
fn scaled_large_arguments_avoid_intermediate_overflow_and_underflow() {
    use BesselFamily::*;
    let x = 1000.0;
    let norm = (2.0 / (std::f64::consts::PI * x)).sqrt();
    close(
        scalar(I, 0.5, Value::Num(x), None, Some(1.0)),
        Complex64::new(norm / 2., 0.),
    );
    close(
        scalar(K, 0.5, Value::Num(x), None, Some(1.0)),
        Complex64::new(norm * std::f64::consts::FRAC_PI_2, 0.),
    );
    for (kind, sign) in [(1., 1.), (2., -1.)] {
        let result = scalar(H, 0.5, Value::Complex(0., x * sign), Some(kind), Some(1.0));
        assert!((result.norm() - norm).abs() < 1e-12);
    }
}

#[test]
fn negative_real_branch_and_origin_are_elementwise() {
    use BesselFamily::*;
    let x = Value::Num(-1.);
    let pi = std::f64::consts::PI;
    close(
        scalar(K, 0., x.clone(), None, None),
        Complex64::new(0.42102443824070834, -pi * 1.2660658777520082),
    );
    close(
        scalar(Y, 0., x.clone(), None, None),
        Complex64::new(0.08825696421567696, 2. * 0.7651976865579666),
    );
    close(
        scalar(I, 0.5, x, None, None),
        Complex64::new(0., (2. / pi).sqrt() * 1.0_f64.sinh()),
    );
    for (family, order, expected) in [
        (K, 0., f64::INFINITY),
        (Y, 0., f64::NEG_INFINITY),
        (Y, -1., f64::INFINITY),
        (Y, -0.5, 0.),
        (I, 0., 1.),
        (I, -0.5, f64::INFINITY),
    ] {
        let arg = Value::Tensor(Tensor::new(vec![0., 1., f64::NAN], vec![3, 1]).unwrap());
        let Value::Tensor(t) = evaluate(family, Value::Num(order), arg, vec![]) else {
            panic!("expected real tensor")
        };
        let values = t.as_f64_slice().unwrap();
        assert_eq!(values[0], expected);
        assert!(values[1].is_finite() && values[2].is_nan());
    }
    let h = scalar(H, 0., Value::Num(0.), None, None);
    assert!(h.re.is_nan() && h.im.is_nan());
}

#[test]
fn single_order_or_complex_argument_selects_single_storage() {
    for family in FAMILIES {
        let order = Value::Tensor(Tensor::from_f32(vec![0., 1.], vec![2, 1]).unwrap());
        let out = evaluate(family, order, Value::Num(1.), vec![]);
        let first = match out {
            Value::Tensor(t) => {
                assert_ne!(family, BesselFamily::H);
                assert_eq!(t.shape(), &[2, 1]);
                assert_eq!(t.numeric_dtype(), NumericDType::F32);
                t.as_f32_slice().unwrap()[0]
            }
            Value::ComplexTensor(t) => {
                assert_eq!(family, BesselFamily::H);
                assert_eq!(t.shape(), &[2, 1]);
                t.as_f32_slice().unwrap()[0].0
            }
            _ => panic!("expected single tensor"),
        };
        let expected = scalar(family, 0., Value::Num(1.), None, None);
        assert!((f64::from(first) - expected.re).abs() < 4e-6);
        let z = Value::ComplexTensor(
            ComplexTensor::from_f32(vec![(1., 0.5), (2., 0.)], vec![1, 2]).unwrap(),
        );
        let Value::ComplexTensor(out) = evaluate(family, Value::Num(0.), z, vec![]) else {
            panic!("expected complex single tensor")
        };
        assert_eq!(out.shape(), &[1, 2]);
        let v = out.as_f32_slice().unwrap()[0];
        let expected = scalar(family, 0., Value::Complex(1., 0.5), None, None);
        assert!((Complex64::new(v.0.into(), v.1.into()) - expected).norm() < 5e-6);
        let empty = Value::Tensor(Tensor::new(vec![], vec![0, 3]).unwrap());
        match evaluate(family, Value::Num(0.), empty, vec![]) {
            Value::Tensor(t) => assert_eq!(t.shape(), &[0, 3]),
            Value::ComplexTensor(t) => assert_eq!(t.shape(), &[0, 3]),
            _ => panic!("empty shape lost"),
        }
    }
}

#[test]
fn checker_and_runtime_agree_on_every_form_and_invalid_controls() {
    for family in FAMILIES {
        let name = family.entry().identity.name;
        let entry = builtin_catalog_entry_by_name(name).unwrap();
        let num = Value::Num;
        let row = Value::Tensor(Tensor::new(vec![1., 2.], vec![1, 2]).unwrap());
        let column = Value::Tensor(Tensor::new(vec![1., 2.], vec![2, 1]).unwrap());
        let mut covered = std::collections::BTreeSet::new();
        let mut forms = vec![
            (
                vec![
                    Value::Tensor(Tensor::from_f32(vec![0., 1.], vec![2, 1]).unwrap()),
                    num(1.),
                ],
                true,
            ),
            (vec![num(0.5), num(-1.)], true),
            (vec![num(0.), Value::Complex(1., 2.)], true),
            (vec![num(0.)], false),
            (vec![num(0.), num(1.)], true),
            (vec![num(0.), num(1.), num(1.)], true),
            (
                vec![num(0.), num(2.), num(1.), num(1.)],
                family == BesselFamily::H,
            ),
            (vec![num(0.), num(0.), num(1.)], family != BesselFamily::H),
            (vec![num(0.), num(1.), num(2.)], family == BesselFamily::H),
            (vec![num(0.), num(1.), num(1.), num(0.5)], false),
            (vec![num(0.), num(3.), num(3.)], false),
            (vec![num(0.), num(1.), num(1.), num(1.), num(1.)], false),
            (vec![Value::Complex(1., 1.), num(1.)], false),
            (vec![num(0.), Value::from("bad")], false),
            (vec![row.clone(), column], false),
            (vec![num(0.), row.clone()], true),
        ];
        if family == BesselFamily::H {
            forms.push((vec![num(0.), row, num(1.)], false));
        } else {
            forms.push((vec![num(0.), num(1.), row], false));
        }
        for (args, valid) in forms {
            for n in 0..=2 {
                let request = CallRequest {
                    arguments: args.iter().map(crate::value_fact::value_fact).collect(),
                    literals: LiteralContext::new(
                        args.iter()
                            .map(|value| match value {
                                Value::Num(n) => LiteralValue::Number(*n),
                                _ => LiteralValue::Unknown,
                            })
                            .collect(),
                    ),
                    outputs: OutputSelection::new(RequestedOutputCount::Exactly(n)),
                };
                let inferred = infer_catalog_call(entry, &request);
                let actual = block_on(crate::call_builtin_sequence_async_with_outputs(
                    name, &args, n,
                ));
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
                if expected {
                    let form = family.select(args.len()).unwrap();
                    covered.insert(form.signature.label);
                    let values = actual.unwrap();
                    assert_eq!(inferred.outputs.len(), n, "{name} {args:?}");
                    // A statement has no requested outputs. The dispatcher can
                    // still retain the implicit ans value for display.
                    if n == 0 {
                        assert!(values.value().len() <= 1);
                        continue;
                    }
                    assert_eq!(values.value().len(), n, "{name} {args:?}");
                    for (value, fact) in values.value().iter().zip(&inferred.outputs) {
                        let observed = crate::value_fact::value_fact(value);
                        assert!(
                            fact.shape.is_proven_equivalent(&observed.shape),
                            "{name} {args:?}: {:?} vs {:?}",
                            fact.shape,
                            observed.shape
                        );
                        if matches!(family, BesselFamily::Y | BesselFamily::K)
                            && matches!(args[form.argument], Value::Tensor(_))
                        {
                            // The checker has no signs for the elements of Z.
                            assert!(matches!(fact.kind, runmat_types::ValueKindFact::Unknown));
                        } else {
                            assert_eq!(observed.kind, fact.kind, "{name} {args:?}");
                        }
                    }
                }
            }
        }
        assert_eq!(covered.len(), entry.descriptor.signatures.len(), "{name}");
    }
}

#[test]
fn errors_identify_the_called_function_and_reject_integer_coercion() {
    use runmat_value::IntegerStorage;
    for family in FAMILIES {
        let integer =
            Value::Tensor(Tensor::new_integer(IntegerStorage::I16(vec![1]), vec![1, 1]).unwrap());
        for (order, second, rest, id) in [
            (integer.clone(), Value::Num(1.), vec![], "InvalidInput"),
            (Value::Num(0.), integer, vec![], "InvalidInput"),
            (
                Value::Num(0.),
                Value::Num(3.),
                vec![Value::Num(3.)],
                "InvalidArgument",
            ),
            (
                Value::Num(0.),
                Value::Num(f64::INFINITY),
                vec![],
                "NumericalFailure",
            ),
        ] {
            let error = block_on(run(
                family,
                None,
                order,
                second,
                crate::builtins::common::test_support::builtin_arguments(rest),
            ))
            .unwrap_err();
            let expected = format!("RunMat:{}:{id}", family.entry().identity.name);
            assert_eq!(error.identifier(), Some(expected.as_str()));
        }
    }
}

#[test]
fn same_size_inputs_pair_by_index_and_preserve_trailing_singletons() {
    for family in FAMILIES {
        let orders = Value::Tensor(Tensor::new(vec![0., 1.], vec![2, 1, 1]).unwrap());
        let arguments = Value::Tensor(Tensor::new(vec![1., 2.], vec![2, 1]).unwrap());
        let result = evaluate(family, orders, arguments, vec![]);
        let values = input::Argument::parse(&result).unwrap();
        assert_eq!(values.shape(), Some([2, 1, 1].as_slice()));
        for i in 0..2 {
            let (re, im) = values.get(i);
            close(
                Complex64::new(re, im),
                scalar(family, i as f64, Value::Num((i + 1) as f64), None, None),
            );
        }
    }
}
