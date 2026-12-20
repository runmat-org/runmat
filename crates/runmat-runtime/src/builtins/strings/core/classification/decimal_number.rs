//! Allocation-free lookup of General_Category=Nd.
//!
//! The build script derives these ranges from the same Unicode property
//! database used by the regular-expression engine.

include!(concat!(env!("OUT_DIR"), "/unicode_decimal_ranges.rs"));

pub(crate) fn is_decimal_digit(value: char) -> bool {
    let code = u32::from(value);
    let range = DECIMAL_NUMBER.partition_point(|&(start, _)| start <= code);
    range != 0 && code <= DECIMAL_NUMBER[range - 1].1
}

#[cfg(test)]
mod tests;
