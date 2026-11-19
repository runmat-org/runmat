//! Parquet TIME values map to canonical duration days at the I/O boundary.

pub(super) const MILLIS_PER_DAY: i64 = 86_400_000;
pub(in crate::builtins::table) const MICROS_PER_DAY: i64 = 86_400_000_000;
pub(super) const NANOS_PER_DAY: i64 = 86_400_000_000_000;

pub(super) fn time_to_duration_days(ticks: i64, ticks_per_day: i64) -> Option<f64> {
    (0..ticks_per_day)
        .contains(&ticks)
        .then(|| ticks as f64 / ticks_per_day as f64)
}

/// R2026a uses local time-of-day microseconds for duration columns.
/// Bounds come from the Parquet logical type, not the physical INT64 range.
pub(in crate::builtins::table) fn duration_days_to_micros(
    days: f64,
) -> Result<Option<i64>, &'static str> {
    if days.is_nan() {
        return Ok(None);
    }
    if !(0.0..1.0).contains(&days) {
        return Err("a Parquet duration must be missing or in [0, 24 hours)");
    }
    let scale = MICROS_PER_DAY as f64;
    let scaled = days * scale;
    let nearest = scaled.round() as i64;
    // The canonical duration representation is double days. Preserve a tick
    // decoded through that exact representation if multiplication lands just
    // below an integer; otherwise discard the fractional microsecond.
    let ticks = if time_to_duration_days(nearest, MICROS_PER_DAY) == Some(days) {
        nearest
    } else {
        let whole = scaled.trunc();
        // Multiplication can round up to an integer. Compare its residual
        // before truncating so an unquantized value cannot cross the boundary.
        whole as i64 - i64::from(whole == scaled && days.mul_add(scale, -scaled) < 0.0)
    };
    if (0..MICROS_PER_DAY).contains(&ticks) {
        Ok(Some(ticks))
    } else {
        Err("a Parquet duration must be missing or in [0, 24 hours)")
    }
}
