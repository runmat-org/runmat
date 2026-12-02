use super::{evaluate, operand, Operand};
use runmat_value::{Binary16, Tensor, Value};

fn double(values: &[f64], shape: &[usize]) -> Operand {
    Operand::Double(values.to_vec(), shape.to_vec())
}

#[test]
fn double_result_is_rounded_once() {
    let epsilon = 2f64.powi(-30);
    let value = evaluate(vec![
        double(&[1.0 + epsilon], &[1, 1]),
        double(&[1.0 - epsilon], &[1, 1]),
        double(&[-1.0], &[1, 1]),
    ])
    .expect("fma");
    // (1+e)(1-e) - 1 = -e^2 exactly; the unfused form gives 0.
    assert_eq!(value, Value::Num(-(epsilon * epsilon)));
    assert_eq!((1.0 + epsilon) * (1.0 - epsilon) - 1.0, 0.0);
}

#[test]
fn single_operand_makes_the_result_single_and_fused() {
    let epsilon = 2f32.powi(-13);
    let value = evaluate(vec![
        Operand::Single(vec![1.0 + epsilon], vec![1, 1]),
        double(&[f64::from(1.0 - epsilon)], &[1, 1]),
        double(&[-1.0], &[1, 1]),
    ])
    .expect("fma");
    let Value::Tensor(tensor) = value else {
        panic!("single result is a tensor: {value:?}");
    };
    assert_eq!(tensor.as_f32_slice(), Some(&[-(epsilon * epsilon)][..]));
}

#[test]
fn operands_combine_by_implicit_expansion() {
    let value = evaluate(vec![
        double(&[1.0, 2.0, 3.0], &[3, 1]),
        double(&[10.0, 20.0], &[1, 2]),
        double(&[0.5], &[1, 1]),
    ])
    .expect("fma");
    let Value::Tensor(tensor) = value else {
        panic!("matrix result");
    };
    assert_eq!(tensor.shape(), &[3, 2]);
    assert_eq!(
        tensor.as_f64_slice(),
        Some(&[10.5, 20.5, 30.5, 20.5, 40.5, 60.5][..])
    );
    let error = evaluate(vec![
        double(&[1.0, 2.0], &[1, 2]),
        double(&[1.0, 2.0, 3.0], &[1, 3]),
        double(&[0.0], &[1, 1]),
    ])
    .expect_err("incompatible sizes");
    assert_eq!(error.identifier(), Some("RunMat:fma:SizeMismatch"));
}

#[test]
fn non_floating_operands_are_rejected() {
    for value in [
        Value::Bool(true),
        Value::Complex(1.0, 2.0),
        Value::Int(runmat_value::IntValue::I8(3)),
        Value::CharArray(runmat_value::CharArray::new_row("a")),
    ] {
        let error = operand(value, "A").expect_err("rejected");
        assert_eq!(error.identifier(), Some("RunMat:fma:InvalidInput"));
    }
    assert!(matches!(
        operand(
            Value::Tensor(Tensor::from_f32(vec![1.0], vec![1, 1]).unwrap()),
            "B"
        ),
        Ok(Operand::Single(..))
    ));
}

/// Round `n * 2^-48` to binary16 with ties to even, exactly.
fn exact_half(n: i128) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let magnitude = n.unsigned_abs();
    // Binade exponent e with 2^e <= |x| < 2^(e+1), in units of 2^-48.
    let e = (127 - magnitude.leading_zeros() as i32) - 48;
    let ulp_exponent = (e - 10).max(-24) + 48;
    let ulp = 1u128 << ulp_exponent;
    let (quotient, remainder) = (magnitude / ulp, magnitude % ulp);
    let half = ulp / 2;
    let rounded = if remainder > half || (remainder == half && quotient % 2 == 1) {
        quotient + 1
    } else {
        quotient
    };
    let value = rounded as f64 * 2f64.powi(ulp_exponent - 48);
    let value = if value >= 65536.0 {
        f64::INFINITY
    } else {
        value
    };
    if n < 0 {
        -value
    } else {
        value
    }
}

fn units(value: f64) -> i128 {
    // Every finite half value is an integer multiple of 2^-24.
    (value * 2f64.powi(24)) as i128
}

fn check(a: Binary16, b: Binary16, c: Binary16) {
    let (x, y, z) = (a.to_f64(), b.to_f64(), c.to_f64());
    let through_double = Binary16::from_f64(x.mul_add(y, z)).to_f64();
    let exact = exact_half(units(x) * units(y) + units(z) * (1i128 << 24));
    assert_eq!(
        through_double, exact,
        "fma(half({x}), half({y}), half({z}))"
    );
}

#[test]
fn half_through_double_matches_the_exactly_rounded_half_result() {
    let finite = |bits: u16| {
        let value = Binary16::from_bits(bits);
        value.is_finite().then_some(value)
    };
    // Products at half midpoints with the smallest addends, and subnormal
    // products with addends at every binade.
    let tiny = [0x0001u16, 0x8001, 0x0002, 0x03ff, 0x8400, 0x0400];
    for a in (0u16..0x7c00).step_by(7) {
        for b in [0x4200u16, 0x5155, 0x3c01, 0x3bff, 0x0001, 0x8003, 0x7bff] {
            for &c in &tiny {
                if let (Some(a), Some(b), Some(c)) = (finite(a), finite(b), finite(c)) {
                    check(a, b, c);
                }
            }
        }
    }
    // A deterministic pseudo-random sweep over all finite bit patterns.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) as u16
    };
    let mut checked = 0;
    while checked < 2_000_000 {
        if let (Some(a), Some(b), Some(c)) = (finite(next()), finite(next()), finite(next())) {
            check(a, b, c);
            checked += 1;
        }
    }
}
