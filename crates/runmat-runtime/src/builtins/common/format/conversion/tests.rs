use super::*;

#[test]
fn conversion_grammar_is_exact_and_typed() {
    for symbol in "diuoxXbfFeEgGsc".chars() {
        assert!(FormatConversion::from_symbol(symbol).is_some());
    }
    for symbol in ['q', 'p', 'a', 'A', '%'] {
        assert!(FormatConversion::from_symbol(symbol).is_none());
    }
    assert_ne!(
        FormatConversion::from_symbol('x'),
        FormatConversion::from_symbol('X')
    );
    assert_ne!(
        FormatConversion::from_symbol('g'),
        FormatConversion::from_symbol('G')
    );
}
