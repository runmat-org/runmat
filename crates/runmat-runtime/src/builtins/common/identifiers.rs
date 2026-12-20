//! Shared MATLAB identifier and keyword compatibility helpers.

/// Current MATLAB maximum identifier length reported by `namelengthmax`.
pub const MATLAB_NAME_LENGTH_MAX: usize = 2048;

/// MATLAB reserved keywords accepted by `iskeyword` and rejected by `isvarname`.
pub const MATLAB_KEYWORDS: &[&str] = &[
    "break",
    "case",
    "catch",
    "classdef",
    "continue",
    "else",
    "elseif",
    "end",
    "for",
    "function",
    "global",
    "if",
    "otherwise",
    "parfor",
    "persistent",
    "return",
    "spmd",
    "switch",
    "try",
    "while",
];

pub fn is_matlab_keyword(name: &str) -> bool {
    MATLAB_KEYWORDS.contains(&name)
}

pub fn is_valid_varname(name: &str) -> bool {
    if name.chars().count() > MATLAB_NAME_LENGTH_MAX || is_matlab_keyword(name) {
        return false;
    }
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_alphabetic() {
        return false;
    }
    chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

#[cfg(test)]
mod tests;
