//! Value-sign evidence is orthogonal to numerical-domain and arithmetic receipts.
//! A caller must bind this facet to the exact selected ValueId and class before
//! passing it to another operation owner. It is not provider capability.

use runmat_types::NumericClass;
use runmat_value::{NumericScalar, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum FusionSignEvidence {
    /// Every represented real element is >= 0 (either signed zero included),
    /// positive infinity, or NaN. No assertion is made about NaN payloads.
    NonnegativeOrNaN { class: NumericClass },
}

impl FusionSignEvidence {
    pub fn class(self) -> NumericClass {
        match self {
            Self::NonnegativeOrNaN { class } => class,
        }
    }
}

/// Scan actual host storage. An opaque resident or absent value has no host
/// sign proof. The returned element count belongs in admission-work telemetry.
pub fn scan_represented_sign(value: &Value, class: NumericClass) -> Option<(bool, u64)> {
    let acceptable = |value: NumericScalar| match (class, value) {
        (NumericClass::Single, NumericScalar::F32(value)) => value.is_nan() || value >= 0.0,
        (NumericClass::Double, NumericScalar::F64(value)) => value.is_nan() || value >= 0.0,
        _ => false,
    };
    match value {
        Value::Num(value) if class == NumericClass::Double => {
            Some((value.is_nan() || *value >= 0.0, 1))
        }
        Value::Tensor(tensor) => {
            if tensor.is_empty() {
                return Some((false, 0));
            }
            let mut examined = 0_u64;
            for index in 0..tensor.len() {
                examined = examined.checked_add(1)?;
                if !tensor.numeric_value_at(index).is_some_and(acceptable) {
                    return Some((false, examined));
                }
            }
            Some((true, examined))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
