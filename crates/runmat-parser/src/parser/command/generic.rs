//! MATLAB command syntax for any function name outside the verb table.
//!
//! The rules follow "Choose Command Syntax or Function Syntax"
//! (www.mathworks.com/help/matlab/matlab_prog/command-vs-function-syntax.html):
//! a statement `name word word...` is a call `name('word','word')` when the
//! name is followed by whitespace and then text that does not make it an
//! expression. `=` after the name is an assignment and `(` is function
//! syntax. A potential operator with whitespace before it and none after it
//! (`ls ./d`) starts command syntax; whitespace on both sides (`ls ./ d`) or
//! on neither (`ls./d`) makes an expression. A name assigned anywhere in the
//! source (assignment target, `for` variable, function input or output,
//! `global` or `persistent`) is a variable, so its statements stay
//! expressions.
//!
//! Arguments are the words of the rest of the statement, split at
//! whitespace and passed as character vectors. Single quotes group a word
//! that holds spaces (`disp 'hello world'`), with `''` for a quote. Double
//! quotes group too and stay in the word (`disp "string"` passes
//! `'"string"'`). A comma, semicolon, newline or `%` ends the statement, and
//! `...` continues it on the next line.

use std::collections::HashSet;

use runmat_lexer::Token;

use super::Parser;
use crate::{Expr, Span, Stmt, SyntaxError};

use super::super::TokenInfo;

/// Operators that can follow a name, longest first.
const OPERATORS: &[&str] = &[
    "==", "~=", "<=", ">=", "&&", "||", ".*", "./", ".\\", ".^", ".'", ".+", ".-", "+", "-", "*",
    "/", "\\", "^", "<", ">", "&", "|", ":",
];

pub(in crate::parser) struct GenericCommand {
    words: Vec<(String, usize, usize)>,
    end: usize,
}

impl Parser {
    /// The command form of the statement at the cursor under MATLAB's
    /// syntactic rule, for names outside the verb table.
    pub(in crate::parser) fn generic_command(&self) -> Option<GenericCommand> {
        if self.options.compat_mode == crate::CompatMode::Strict {
            return None;
        }
        let name = self.tokens.get(self.pos)?;
        if name.token != Token::Ident || self.assigned_names.contains(&name.lexeme) {
            return None;
        }
        let input = self.input.as_str();
        let rest = input.get(name.end..)?;
        let after_space = rest.trim_start_matches([' ', '\t']);
        if after_space.len() == rest.len() {
            return None;
        }
        let start = input.len() - after_space.len();
        let first = after_space.chars().next()?;
        if matches!(first, '\n' | '\r' | ';' | ',' | '%' | '(') || after_space.starts_with("...") {
            return None;
        }
        if first == '=' && !after_space.starts_with("==") {
            return None;
        }
        if let Some(operator) = OPERATORS.iter().find(|op| after_space.starts_with(**op)) {
            let next = after_space[operator.len()..].chars().next();
            if next.is_none_or(|ch| ch.is_whitespace()) {
                return None;
            }
        }
        let command = scan_words(input, start)?;
        if command.words.is_empty() {
            return None;
        }
        Some(command)
    }

    pub(in crate::parser) fn parse_generic_command_stmt(
        &mut self,
        command: GenericCommand,
    ) -> Result<Stmt, SyntaxError> {
        let name = self.tokens[self.pos].clone();
        while self
            .tokens
            .get(self.pos)
            .is_some_and(|token| token.position < command.end)
        {
            self.pos += 1;
        }
        let args = command
            .words
            .into_iter()
            .map(|(word, start, end)| {
                Expr::String(
                    format!("'{}'", word.replace('\'', "''")),
                    Span { start, end },
                )
            })
            .collect();
        let span = Span {
            start: name.position,
            end: command.end,
        };
        Ok(Stmt::ExprStmt(
            Expr::CommandCall(name.lexeme, args, span),
            false,
            span,
        ))
    }
}

/// Split the statement text from `start` into command words.
fn scan_words(input: &str, start: usize) -> Option<GenericCommand> {
    let bytes = input.as_bytes();
    let mut words = Vec::new();
    let mut index = start;
    loop {
        while index < bytes.len() && matches!(bytes[index], b' ' | b'\t') {
            index += 1;
        }
        if input[index..].starts_with("...") {
            // Continuation: the statement goes on after the end of the line.
            index = input[index..]
                .find('\n')
                .map_or(bytes.len(), |offset| index + offset + 1);
            continue;
        }
        if index >= bytes.len() || matches!(bytes[index], b'\n' | b'\r' | b';' | b',' | b'%') {
            return Some(GenericCommand { words, end: index });
        }
        let word_start = index;
        let mut word = String::new();
        while index < bytes.len() {
            let ch = input[index..].chars().next()?;
            match ch {
                ' ' | '\t' | '\n' | '\r' | ';' | ',' | '%' => break,
                '\'' => {
                    // A quoted run: spaces stay in the word, `''` is a quote.
                    index += 1;
                    loop {
                        let inner = input[index..].chars().next()?;
                        if inner == '\n' || inner == '\r' {
                            return None;
                        }
                        index += inner.len_utf8();
                        if inner == '\'' {
                            if input[index..].starts_with('\'') {
                                word.push('\'');
                                index += 1;
                                continue;
                            }
                            break;
                        }
                        word.push(inner);
                    }
                }
                '"' => {
                    word.push('"');
                    index += 1;
                    loop {
                        let inner = input[index..].chars().next()?;
                        if inner == '\n' || inner == '\r' {
                            return None;
                        }
                        index += inner.len_utf8();
                        word.push(inner);
                        if inner == '"' {
                            if input[index..].starts_with('"') {
                                word.push('"');
                                index += 1;
                                continue;
                            }
                            break;
                        }
                    }
                }
                _ => {
                    word.push(ch);
                    index += ch.len_utf8();
                }
            }
        }
        words.push((word, word_start, index));
    }
}

/// Names the source assigns: assignment targets (including indexed and
/// field targets and `[a, b] = ...` lists), `for` variables, function inputs
/// and outputs, and `global` and `persistent` names.
pub(in crate::parser) fn assigned_names(tokens: &[TokenInfo]) -> HashSet<String> {
    let mut names = HashSet::new();
    for (index, token) in tokens.iter().enumerate() {
        match token.token {
            Token::Assign => {
                let start = statement_start(tokens, index);
                match tokens.get(start).map(|token| &token.token) {
                    Some(Token::Ident) => {
                        names.insert(tokens[start].lexeme.clone());
                    }
                    Some(Token::LBracket) => {
                        for target in &tokens[start..index] {
                            if target.token == Token::Ident {
                                names.insert(target.lexeme.clone());
                            }
                        }
                    }
                    _ => {}
                }
                // `for k = ...` and `parfor k = ...`.
                if index >= 1 && tokens[index - 1].token == Token::Ident {
                    names.insert(tokens[index - 1].lexeme.clone());
                }
            }
            Token::Function | Token::Global | Token::Persistent => {
                let line: Vec<&TokenInfo> = tokens[index + 1..]
                    .iter()
                    .take_while(|token| !matches!(token.token, Token::Newline | Token::Semicolon))
                    .collect();
                // The function's own name is not a variable.
                let function_name = (token.token == Token::Function).then(|| {
                    line.iter()
                        .position(|token| token.token == Token::Assign)
                        .map_or(0, |assign| assign + 1)
                });
                for (position, word) in line.iter().enumerate() {
                    if word.token == Token::Ident && Some(position) != function_name {
                        names.insert(word.lexeme.clone());
                    }
                }
            }
            _ => {}
        }
    }
    names
}

/// The first token of the statement holding `index`.
fn statement_start(tokens: &[TokenInfo], index: usize) -> usize {
    let mut depth = 0usize;
    let mut cursor = index;
    while cursor > 0 {
        let previous = &tokens[cursor - 1].token;
        match previous {
            Token::RParen | Token::RBracket | Token::RBrace => depth += 1,
            Token::LParen | Token::LBracket | Token::LBrace => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
            }
            Token::Newline | Token::Semicolon => break,
            Token::Comma if depth == 0 => break,
            _ => {}
        }
        cursor -= 1;
    }
    cursor
}
