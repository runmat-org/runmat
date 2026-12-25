mod ast;
pub mod build_tool;
pub mod debugger;
mod error;
pub mod fea;
mod options;
mod parser;
mod span;

pub use ast::{
    Attr, BinOp, ClassMember, ClassNamedDecl, ClassParentSyntax, ClassPropertyDecl, Expr,
    FunctionArgDim, FunctionArgSizeSpec, FunctionArgValidationDecl, FunctionArgValidatorDecl,
    FunctionArgumentBlock, FunctionArgumentDeclaration, FunctionArgumentsBlockKind,
    FunctionInputDeclaration, FunctionInputDeclarations, ImportFromName, ImportFromNames, LValue,
    MultiAssignTarget, Program, ScriptSection, SpmdHeader, Stmt, UnOp,
};
pub use error::SyntaxError;
pub use options::{CompatMode, ParseProfile, ParserOptions};
pub use parser::{
    check_nesting, parse, parse_recovering_incomplete_members, parse_with_function_help,
    parse_with_function_help_profile, parse_with_options,
    parse_with_options_observing_line_comments, parse_with_profile,
    parse_with_profile_and_variables, FunctionHelpLine, ProgramSize, RecoveredProgram,
};
pub use runmat_types::{IntegerLiteral, IntegerLiteralClass};
pub use span::Span;

/// Whether the complete text is one binding identifier in the selected
/// source language. Whitespace, comments and additional tokens are not part
/// of a portable workspace name.
pub fn is_binding_identifier(name: &str, options: ParserOptions) -> bool {
    let tokens = runmat_lexer::tokenize_detailed(name);
    matches!(tokens.as_slice(), [token]
        if token.start == 0 && token.end == name.len()
            && token.token.can_be_identifier())
        && parse_with_options(name, options).is_ok()
}

#[cfg(test)]
mod binding_identifier_tests {
    use super::*;

    #[test]
    fn complete_binding_names_follow_selected_parser_and_keyword_rules() {
        for mode in [CompatMode::RunMat, CompatMode::Matlab, CompatMode::Strict] {
            let options = ParserOptions::new(mode);
            for name in ["value", "properties", "methods", "events", "enumeration"] {
                assert!(is_binding_identifier(name, options), "{name}");
            }
            for name in [
                "",
                "end",
                "global",
                "a.b",
                "a b",
                " a",
                "a ",
                "a%comment",
                "a\n",
            ] {
                assert!(!is_binding_identifier(name, options), "{name:?}");
            }
        }
    }
}
