mod anonymous_text;
mod assignment;
mod classdef;
mod command;
mod cursor;
mod expr;
mod function_help;
mod function_inputs;
mod stmt;

use runmat_lexer::Token;

use crate::{ParseProfile, ParserOptions, Program, ScriptSection, Span, Stmt, SyntaxError};
use function_help::FunctionHelpCollector;
pub use function_help::FunctionHelpLine;

#[derive(Clone)]
struct TokenInfo {
    token: Token,
    lexeme: String,
    position: usize,
    end: usize,
}

struct Parser {
    tokens: Vec<TokenInfo>,
    pos: usize,
    input: String,
    options: ParserOptions,
    at_matrix_element_boundary: bool,
    current_classdef_name: Option<String>,
    direct_instance_method: bool,
    superclass_constructor_output: Option<String>,
    sections: Vec<ScriptSection>,
    function_help: Option<FunctionHelpCollector>,
    /// Names the source assigns; their statements are never command syntax.
    assigned_names: std::collections::HashSet<String>,
    /// Editor recovery for `x.`; see [`parse_recovering_incomplete_members`].
    recover_incomplete_member_access: bool,
    /// Dots of `x.` member accesses accepted under editor recovery.
    incomplete_member_dots: Vec<Span>,
}

/// A program parsed with editor recovery, and the dots of the member accesses
/// it accepted without a member name (`x.` at the end of a statement).
#[derive(Debug)]
pub struct RecoveredProgram {
    pub program: Program,
    /// Each span covers one `.` whose member name has not been typed yet. The
    /// program holds the receiver alone in its place.
    pub incomplete_member_dots: Vec<Span>,
}

/// Parse for an editor. A member access whose name is missing (`plots.` at
/// the end of a line, or before `;`, `,` or a closing bracket) parses as its
/// receiver and is listed in `incomplete_member_dots`, so the rest of the
/// file still lowers and checks. Every other syntax error still fails. The
/// caller reports each listed dot as a syntax error of its own.
pub fn parse_recovering_incomplete_members(
    input: &str,
    profile: ParseProfile,
) -> Result<RecoveredProgram, SyntaxError> {
    let profile = profile.with_incomplete_member_recovery();
    let mut parser = prepare_parser(input, profile, |_, _| {}, None)?;
    let program = parser.parse_program()?;
    Ok(RecoveredProgram {
        program,
        incomplete_member_dots: std::mem::take(&mut parser.incomplete_member_dots),
    })
}

pub fn parse(input: &str) -> Result<Program, SyntaxError> {
    parse_with_options(input, ParserOptions::default())
}

pub fn parse_with_options(input: &str, options: ParserOptions) -> Result<Program, SyntaxError> {
    parse_with_profile(input, options.into())
}

/// Parse source under the compiler's explicitly selected syntax profile.
pub fn parse_with_profile(input: &str, profile: ParseProfile) -> Result<Program, SyntaxError> {
    parse_with_profile_observing_line_comments(input, profile, |_, _| {})
}

/// Parse one interactive submission. `workspace_variables` are the names the
/// workspace already holds: like names the source assigns, a statement that
/// starts with one of them is an expression, never command syntax, so after
/// `x = 5` in an earlier submission `x -1` subtracts
/// (www.mathworks.com/help/matlab/matlab_prog/command-vs-function-syntax.html).
pub fn parse_with_profile_and_variables<'a>(
    input: &str,
    profile: ParseProfile,
    workspace_variables: impl IntoIterator<Item = &'a str>,
) -> Result<Program, SyntaxError> {
    let mut parser = prepare_parser(input, profile, |_, _| {}, None)?;
    parser
        .assigned_names
        .extend(workspace_variables.into_iter().map(str::to_owned));
    parser.parse_program()
}

/// Pass genuine lexer line comments to a source tooling consumer during the
/// canonical parse. Strings, section markers and block comments stay separate.
pub fn parse_with_options_observing_line_comments(
    input: &str,
    options: ParserOptions,
    observe: impl FnMut(Span, &str),
) -> Result<Program, SyntaxError> {
    parse_with_profile_observing_line_comments(input, options.into(), observe)
}

fn parse_with_profile_observing_line_comments(
    input: &str,
    profile: ParseProfile,
    observe: impl FnMut(Span, &str),
) -> Result<Program, SyntaxError> {
    parse_recording(input, profile, observe, None).map(|(program, _)| program)
}

/// Parse one source and return its function H1 lines in declaration order.
/// Both spans index these exact source bytes; the comment span includes `%`.
pub fn parse_with_function_help(
    input: &str,
    options: ParserOptions,
) -> Result<(Program, Vec<FunctionHelpLine>), SyntaxError> {
    parse_with_function_help_profile(input, options.into())
}

/// Read help spans from the same authored syntax used by the selected compiler.
pub fn parse_with_function_help_profile(
    input: &str,
    profile: ParseProfile,
) -> Result<(Program, Vec<FunctionHelpLine>), SyntaxError> {
    let (program, help) = parse_recording(input, profile, |_, _| {}, Some(Default::default()))?;
    Ok((program, help))
}

fn parse_recording(
    input: &str,
    profile: ParseProfile,
    observe: impl FnMut(Span, &str),
    function_help: Option<FunctionHelpCollector>,
) -> Result<(Program, Vec<FunctionHelpLine>), SyntaxError> {
    let mut parser = prepare_parser(input, profile, observe, function_help)?;
    let program = parser.parse_program()?;
    let help = parser.function_help.map_or_else(Vec::new, |mut help| {
        help.lines
            .sort_unstable_by_key(|line| line.declaration.start);
        help.lines
    });
    Ok((program, help))
}

fn prepare_parser(
    input: &str,
    profile: ParseProfile,
    mut observe: impl FnMut(Span, &str),
    mut function_help: Option<FunctionHelpCollector>,
) -> Result<Parser, SyntaxError> {
    use runmat_lexer::tokenize_detailed;

    let toks = tokenize_detailed(input);
    let sections = script_sections(&toks, input.len());
    let mut tokens = Vec::new();
    let mut skip_newlines = false;

    for t in toks {
        if t.token == Token::LineComment {
            let span = Span {
                start: t.start,
                end: t.end,
            };
            observe(span, &t.lexeme);
            if let Some(help) = function_help.as_mut() {
                help.comments.push(span);
            }
        }
        if matches!(t.token, Token::Error) {
            return Err(SyntaxError {
                message: format!("Invalid token: '{}'", t.lexeme),
                position: t.start,
                found_token: Some(t.lexeme),
                expected: None,
            });
        }
        // Skip layout-only tokens from lexing.
        if matches!(
            t.token,
            Token::Ellipsis | Token::Section | Token::LineComment | Token::BlockComment
        ) {
            // After ellipsis, also drop any immediately following Newline tokens.
            // The lexer callback already consumed the first \n after `...`; any
            // additional blank lines should be treated as part of the continuation.
            skip_newlines = matches!(t.token, Token::Ellipsis);
            continue;
        }
        if skip_newlines && matches!(t.token, Token::Newline) {
            continue;
        }
        skip_newlines = false;
        tokens.push(TokenInfo {
            token: t.token,
            lexeme: t.lexeme,
            position: t.start,
            end: t.end,
        });
    }

    let assigned_names = command::assigned_names(&tokens);
    Ok(Parser {
        assigned_names,
        tokens,
        pos: 0,
        input: input.to_string(),
        options: profile.options,
        at_matrix_element_boundary: false,
        current_classdef_name: None,
        direct_instance_method: false,
        superclass_constructor_output: None,
        sections,
        function_help,
        recover_incomplete_member_access: profile.recover_incomplete_member_access,
        incomplete_member_dots: Vec::new(),
    })
}

impl Parser {
    fn parse_program(&mut self) -> Result<Program, SyntaxError> {
        let mut body = Vec::new();
        while self.pos < self.tokens.len() {
            if self.consume(&Token::Semicolon)
                || self.consume(&Token::Comma)
                || self.consume(&Token::Newline)
            {
                continue;
            }
            // A function file may omit every function terminator. Try sibling
            // declarations iteratively so a long file cannot exhaust the stack.
            // An explicit end requires the ordinary nested-function grammar.
            if body.is_empty()
                && self.peek_token() == Some(&Token::Function)
                && self.tokens[self.pos + 1..]
                    .iter()
                    .any(|t| matches!(t.token, Token::Function))
            {
                let start = self.pos;
                while self.peek_token() == Some(&Token::Function) {
                    match self.parse_function_decl(false, true) {
                        Ok(decl) => body.push(decl),
                        Err(_) => {
                            body.clear();
                            break;
                        }
                    }
                }
                if self.peek_token().is_none() && body.len() > 1 {
                    break;
                }
                self.pos = start;
                body.clear();
                self.incomplete_member_dots.clear();
                if let Some(help) = &mut self.function_help {
                    help.lines.clear();
                }
            }
            body.push(self.parse_stmt_with_semicolon()?);
        }
        Ok(Program {
            body,
            sections: std::mem::take(&mut self.sections),
        })
    }

    fn finalize_stmt(&self, stmt: Stmt, is_semicolon_terminated: bool) -> Stmt {
        match stmt {
            Stmt::ExprStmt(expr, _, span) => Stmt::ExprStmt(expr, is_semicolon_terminated, span),
            Stmt::Assign(name, expr, _, span) => {
                Stmt::Assign(name, expr, is_semicolon_terminated, span)
            }
            Stmt::MultiAssign(names, expr, _, span) => {
                Stmt::MultiAssign(names, expr, is_semicolon_terminated, span)
            }
            Stmt::AssignLValue(lv, expr, _, span) => {
                Stmt::AssignLValue(lv, expr, is_semicolon_terminated, span)
            }
            other => other,
        }
    }
}

fn script_sections(tokens: &[runmat_lexer::SpannedToken], source_len: usize) -> Vec<ScriptSection> {
    let markers: Vec<_> = tokens
        .iter()
        .filter(|token| matches!(token.token, Token::Section))
        .collect();
    markers
        .iter()
        .enumerate()
        .map(|(index, marker)| {
            let marker_text = marker.lexeme.trim_end_matches(['\r', '\n']);
            ScriptSection {
                ordinal: index as u32 + 1,
                title: marker_text
                    .strip_prefix("%%")
                    .unwrap_or(marker_text)
                    .trim()
                    .to_owned(),
                marker_span: Span {
                    start: marker.start,
                    end: marker.start + marker_text.len(),
                },
                body_span: Span {
                    start: marker.end,
                    end: markers.get(index + 1).map_or(source_len, |next| next.start),
                },
            }
        })
        .collect()
}
