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
mod tests {
    use super::*;

    #[test]
    fn decimal_digits_agree_with_unicode_regex_on_every_scalar() {
        let regex = regex::Regex::new(r"\A\d\z").unwrap();
        let mut utf8 = [0; 4];
        for ch in (0..=0x10FFFF).filter_map(char::from_u32) {
            assert_eq!(
                is_decimal_digit(ch),
                regex.is_match(ch.encode_utf8(&mut utf8)),
                "U+{:04X}",
                u32::from(ch),
            );
        }
    }
}
