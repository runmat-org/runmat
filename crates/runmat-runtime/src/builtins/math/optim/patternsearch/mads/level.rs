//! Exact machine-lattice refinement identity without rounding a logarithm.
use super::super::invalid;
use crate::BuiltinResult;
use num_bigint::BigInt;
use num_traits::One;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Level(u16);
impl Level {
    /// Largest q=2^ell with the actual positive dyadic mesh*q*q<=1.
    /// The physical mesh is NOT rounded or snapped to this integer identity.
    pub fn for_mesh(mesh: f64) -> BuiltinResult<Self> {
        if !mesh.is_finite() || mesh <= 0.0 || mesh > 1.0 {
            return Err(invalid("MADS mesh must be finite positive and at most one"));
        }
        let bits = mesh.to_bits();
        let stored = ((bits >> 52) & 0x7ff) as i32;
        let fraction = bits & ((1u64 << 52) - 1);
        let (exponent, power) = if stored == 0 {
            (
                (63 - fraction.leading_zeros() as i32) - 1074,
                fraction.is_power_of_two(),
            )
        } else {
            (stored - 1023, fraction == 0)
        };
        let mut level = (-exponent) / 2;
        if exponent % 2 == 0 && !power {
            level -= 1;
        }
        Ok(Self(u16::try_from(level).map_err(|_| {
            invalid("MADS refinement exponent is invalid")
        })?))
    }
    pub fn bits(self) -> usize {
        usize::from(self.0)
    }
    pub fn integer(self) -> BigInt {
        BigInt::one() << self.bits()
    }
}

#[cfg(test)]
mod tests;
