//! Internal helpers shared by the MATLAB-compatible degree-trig builtins
//! (`sind`, `cosd`, `tand`).
//!
//! The reduction routine maps any finite angle (in degrees) into the
//! canonical half-open range `(-180.0, 180.0]`, using a sign convention
//! that makes the exact-value tables in each builtin straightforward to
//! consult. Non-finite inputs are propagated as `None` so callers can
//! emit `NaN` without further bookkeeping.

#[inline]
pub(super) fn reduce_degrees(angle: f64) -> Option<f64> {
    if !angle.is_finite() {
        return None;
    }
    let wrapped = angle.rem_euclid(360.0);
    let reduced = if wrapped > 180.0 {
        wrapped - 360.0
    } else {
        wrapped
    };
    Some(reduced)
}

#[cfg(test)]
mod tests;
