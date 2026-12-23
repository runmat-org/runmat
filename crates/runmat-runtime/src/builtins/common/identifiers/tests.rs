use super::*;

#[test]
fn keyword_list_matches_current_core_language_keywords() {
    assert_eq!(MATLAB_KEYWORDS.len(), 20);
    assert!(is_matlab_keyword("classdef"));
    assert!(is_matlab_keyword("parfor"));
    assert!(!is_matlab_keyword("plot"));
}

#[test]
fn valid_varname_uses_namelengthmax() {
    assert!(is_valid_varname(&"a".repeat(MATLAB_NAME_LENGTH_MAX)));
    assert!(!is_valid_varname(&"a".repeat(MATLAB_NAME_LENGTH_MAX + 1)));
    assert!(!is_valid_varname("éclair"));
}
