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
