//! Implement the documented absolute-or-relative distance test.
use runmat_value::NumericScalar;

#[derive(Clone, Copy)]
pub(super) struct Element(pub(super) NumericScalar, pub(super) f64);

#[derive(Clone, Copy)]
pub(super) struct Tolerance {
    pub(super) absolute: f64,
    pub(super) relative: f64,
}

impl Tolerance {
    pub(super) fn matches(self, a: Element, b: Element) -> bool {
        let (ar, ai, br, bi) = (a.0.materialize_f64(), a.1, b.0.materialize_f64(), b.1);
        if [ar, ai, br, bi].iter().any(|value| value.is_nan()) {
            return false;
        }
        if [ar, ai, br, bi].iter().any(|value| !value.is_finite()) {
            return ar == br && ai == bi;
        }
        if ai == 0.0 && bi == 0.0 && (integer(a.0).is_some() || integer(b.0).is_some()) {
            if let (Some(a), Some(b)) = (integral(a.0), integral(b.0)) {
                let magnitude = a.unsigned_abs().max(b.unsigned_abs());
                let limit =
                    (self.absolute as u128).max(relative_integer_limit(self.relative, magnitude));
                return a.abs_diff(b) <= limit;
            }
        }
        if self.absolute == f64::INFINITY {
            return true;
        }
        let real = real_difference(a.0, b.0);
        let imag = ai - bi;
        let distance = real.hypot(imag);
        if distance <= self.absolute {
            return true;
        }
        let magnitude = ar.hypot(ai).max(br.hypot(bi));
        if distance.is_finite() && magnitude.is_finite() {
            return distance <= self.relative * magnitude;
        }
        // All components are finite. Normalize before computing norms if
        // their difference or magnitude exceeds binary64's range.
        let scale = ar.abs().max(ai.abs()).max(br.abs()).max(bi.abs());
        let nr = if real.is_finite() {
            real / scale
        } else {
            ar / scale - br / scale
        };
        let ni = if imag.is_finite() {
            imag / scale
        } else {
            ai / scale - bi / scale
        };
        let size = (ar / scale)
            .hypot(ai / scale)
            .max((br / scale).hypot(bi / scale));
        nr.hypot(ni) <= (self.absolute / scale).max(self.relative * size)
    }
}

fn integer(value: NumericScalar) -> Option<i128> {
    value.into_int_value().map(|value| value.to_i128())
}

fn integral(value: NumericScalar) -> Option<i128> {
    integer(value).or_else(|| {
        let value = value.materialize_f64();
        (value.abs() <= TWO_TO_65 && value.fract() == 0.0).then_some(value as i128)
    })
}

const TWO_TO_65: f64 = 36_893_488_147_419_103_232.0;

fn real_difference(a: NumericScalar, b: NumericScalar) -> f64 {
    match (integer(a), integer(b)) {
        (Some(a), Some(b)) => (a - b) as f64,
        (Some(a), None) => integer_minus_binary64(a, b.materialize_f64()),
        (None, Some(b)) => -integer_minus_binary64(b, a.materialize_f64()),
        (None, None) => a.materialize_f64() - b.materialize_f64(),
    }
}

fn integer_minus_binary64(integer: i128, value: f64) -> f64 {
    if value.abs() <= TWO_TO_65 {
        // Subtract near wide integers before rounding their difference.
        (integer - value.trunc() as i128) as f64 - value.fract()
    } else {
        integer as f64 - value
    }
}

fn relative_integer_limit(relative: f64, magnitude: u128) -> u128 {
    // Compare an exact integer distance with floor(relative * magnitude).
    // The binary64 significand is at most 53 bits and magnitude at most 66,
    // so the integer numerator fits in u128 without a rounding conversion.
    let bits = relative.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as u32;
    let fraction = bits & ((1_u64 << 52) - 1);
    let (numerator, shift) = if exponent == 0 {
        (fraction, 1074)
    } else {
        ((1_u64 << 52) | fraction, 1075 - exponent)
    };
    (magnitude * u128::from(numerator))
        .checked_shr(shift)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_integer_and_complex_distance_keep_the_correct_boundary() {
        let exact = Tolerance {
            absolute: 0.0,
            relative: 0.0,
        };
        let one = Tolerance {
            absolute: 1.0,
            relative: 0.0,
        };
        let a = Element(NumericScalar::U64(u64::MAX), 0.0);
        let b = Element(NumericScalar::U64(u64::MAX - 1), 0.0);
        let c = Element(NumericScalar::F64(u64::MAX as f64), 0.0);
        assert!(!exact.matches(a, b) && !exact.matches(a, c));
        assert!(one.matches(a, b) && one.matches(a, c));
        assert_eq!(
            relative_integer_limit(0.5, u128::from(u64::MAX)),
            u128::from(u64::MAX / 2)
        );
        let tolerance = Tolerance {
            absolute: 0.0,
            relative: 0.5,
        };
        let huge = Element(NumericScalar::F64(1.5e308), 1.5e308);
        let near = Element(NumericScalar::F64(0.8e308), 0.8e308);
        let far = Element(NumericScalar::F64(-1.5e308), -1.5e308);
        assert!(tolerance.matches(huge, near));
        assert!(!tolerance.matches(huge, far));
        assert!(!one.matches(Element(NumericScalar::F64(f64::NAN), 0.0), near));
    }
}
