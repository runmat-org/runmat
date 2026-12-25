//! Limits on how large and how deeply nested a source may be, for a caller that compiles text
//! nobody has looked at. The compiler follows nesting on the thread's stack, and some shapes take
//! time that doubles with each level. Ordinary programs are not checked.

use runmat_lexer::Token;

use super::TokenInfo;
use crate::{ParserOptions, SyntaxError};

/// The length of a program's sources in bytes.
const MAX_SOURCE_BYTES: usize = 1 << 20;

/// Blocks inside blocks, and brackets inside brackets.
const MAX_NESTING: usize = 100;

/// Functions in a program's sources. The parser reads the ones of a file that have no `end` inside
/// each other.
const MAX_FUNCTIONS: usize = 500;

/// Operators one after another in one expression, with those of the brackets it holds.
const MAX_OPERATORS: usize = 1_000;

/// Signs and powers that each wait for the one after them, as in `2^-2^-2`.
const MAX_WAITING: usize = 200;

/// Cells and anonymous functions inside each other. A body is compiled twice, for a call with
/// and without an output, so each level doubles the work.
const MAX_DOUBLING: usize = 8;
const DOUBLING: &str = "cells and anonymous functions";

/// What is known of one open bracket, or of the statement outside every bracket.
#[derive(Default)]
struct Level {
    /// Operators in the element being read.
    operators: usize,
    /// The most operators of any element so far.
    most: usize,
    /// Signs and powers waiting for this bracket.
    waiting_outside: usize,
    /// Those, and the ones waiting in the element being read.
    waiting: usize,
    /// Cells and anonymous functions this bracket is inside, itself included.
    doubling_outside: usize,
    /// Those, and the ones of the element being read: a body runs to the end of its element.
    doubling: usize,
    /// `[` and `{` separate elements by spaces too.
    spaces_separate: bool,
}

impl Level {
    fn next_element(&mut self) {
        self.most = self.most.max(self.operators);
        self.operators = 0;
        self.waiting = self.waiting_outside;
        self.doubling = self.doubling_outside;
    }
}

/// Whether `source` is within the limits. Text that isn't valid code is left to the parser.
pub fn check_nesting(source: &str) -> Result<(), SyntaxError> {
    ProgramSize::default().add(source)
}

/// The size so far of a program whose sources are checked one after another.
#[derive(Default)]
pub struct ProgramSize {
    bytes: usize,
    functions: usize,
}

impl ProgramSize {
    /// [`check_nesting`] for the program's next source. Its length and its functions count
    /// together with the ones before.
    pub fn add(&mut self, source: &str) -> Result<(), SyntaxError> {
        check_length(source, MAX_SOURCE_BYTES - self.bytes)?;
        self.bytes += source.len();
        match super::prepare_parser(source, ParserOptions::default().into(), |_, _| {}, None) {
            Ok(parser) => check(&parser.tokens, &mut self.functions),
            Err(_) => Ok(()),
        }
    }
}

fn check_length(source: &str, left: usize) -> Result<(), SyntaxError> {
    if source.len() > left {
        return Err(SyntaxError {
            message: format!(
                "This function and the ones it uses are longer than {MAX_SOURCE_BYTES} bytes together. Move data into a file and read it."
            ),
            // The place where it becomes too long.
            position: (0..=left)
                .rev()
                .find(|at| source.is_char_boundary(*at))
                .unwrap_or(0),
            found_token: None,
            expected: None,
        });
    }
    Ok(())
}

fn check(tokens: &[TokenInfo], functions: &mut usize) -> Result<(), SyntaxError> {
    let mut levels = vec![Level::default()];
    let mut blocks = 0usize;
    for (at, token) in tokens.iter().enumerate() {
        let open = levels.len();
        let inside = open > 1;
        let level = levels.last_mut().expect("the statement's own level");
        if starts_element(level, tokens, at) {
            level.next_element();
        }
        match token.token {
            Token::LParen | Token::LBracket | Token::LBrace => {
                if open > MAX_NESTING {
                    return Err(too_deep(token, "brackets", MAX_NESTING));
                }
                let waiting = level.waiting;
                let doubling = level.doubling + usize::from(token.token == Token::LBrace);
                if doubling > MAX_DOUBLING {
                    return Err(too_deep(token, DOUBLING, MAX_DOUBLING));
                }
                levels.push(Level {
                    waiting_outside: waiting,
                    waiting,
                    doubling_outside: doubling,
                    doubling,
                    spaces_separate: token.token != Token::LParen,
                    ..Level::default()
                });
            }
            Token::RParen | Token::RBracket | Token::RBrace if inside => {
                level.next_element();
                let most = level.most;
                levels.pop();
                let outer = levels.last_mut().expect("the statement's own level");
                outer.operators += most + 1;
            }
            Token::Comma | Token::Semicolon | Token::Newline => level.next_element(),
            Token::If
            | Token::For
            | Token::ParFor
            | Token::Spmd
            | Token::While
            | Token::Switch
            | Token::Try
                if !inside && starts_statement(tokens, at) =>
            {
                blocks += 1;
                if blocks > MAX_NESTING {
                    return Err(too_deep(token, "blocks", MAX_NESTING));
                }
            }
            Token::End if !inside => blocks = blocks.saturating_sub(1),
            Token::Function if !inside && starts_statement(tokens, at) => {
                blocks = 0;
                *functions += 1;
                if *functions > MAX_FUNCTIONS {
                    return Err(too_deep(token, "functions", MAX_FUNCTIONS));
                }
            }
            Token::At
                if tokens
                    .get(at + 1)
                    .is_some_and(|next| next.token == Token::LParen) =>
            {
                level.operators += 1;
                level.doubling += 1;
                if level.doubling > MAX_DOUBLING {
                    return Err(too_deep(token, DOUBLING, MAX_DOUBLING));
                }
            }
            _ if is_operator(&token.token) => {
                level.operators += 1;
                if waits(tokens, at) {
                    level.waiting += 1;
                } else {
                    level.waiting = level.waiting_outside;
                }
                if level.waiting > MAX_WAITING {
                    return Err(too_deep(token, "operators", MAX_WAITING));
                }
            }
            _ => {}
        }
        let level = levels.last().expect("the statement's own level");
        if level.operators > MAX_OPERATORS {
            return Err(too_deep(token, "operators", MAX_OPERATORS));
        }
    }
    Ok(())
}

/// In `[a -b c']` each element starts after a space: a sign starts one when no space follows it.
fn starts_element(level: &Level, tokens: &[TokenInfo], at: usize) -> bool {
    if !level.spaces_separate || at == 0 || tokens[at - 1].end >= tokens[at].position {
        return false;
    }
    let before = &tokens[at - 1].token;
    let ends = !is_operator(before) || matches!(before, Token::Transpose | Token::Apostrophe);
    let starts = !is_operator(&tokens[at].token)
        || matches!(tokens[at].token, Token::At)
        || (matches!(tokens[at].token, Token::Plus | Token::Minus | Token::Tilde)
            && tokens
                .get(at + 1)
                .is_some_and(|next| next.position == tokens[at].end));
    ends && starts
}

/// Whether the operator at `at` is a power or a sign, whose operand is read before it ends.
fn waits(tokens: &[TokenInfo], at: usize) -> bool {
    match tokens[at].token {
        Token::Caret | Token::DotCaret => true,
        Token::Plus | Token::Minus | Token::Tilde => {
            at == 0
                || (is_operator(&tokens[at - 1].token)
                    && !matches!(tokens[at - 1].token, Token::Transpose | Token::Apostrophe))
        }
        _ => false,
    }
}

fn starts_statement(tokens: &[TokenInfo], at: usize) -> bool {
    at == 0
        || !matches!(
            tokens[at - 1].token,
            Token::Dot | Token::Ident | Token::Assign
        )
}

fn is_operator(token: &Token) -> bool {
    matches!(
        token,
        Token::Plus
            | Token::Minus
            | Token::Star
            | Token::Slash
            | Token::Backslash
            | Token::Caret
            | Token::DotStar
            | Token::DotSlash
            | Token::DotBackslash
            | Token::DotCaret
            | Token::And
            | Token::Or
            | Token::AndAnd
            | Token::OrOr
            | Token::Equal
            | Token::NotEqual
            | Token::Less
            | Token::LessEqual
            | Token::Greater
            | Token::GreaterEqual
            | Token::Tilde
            | Token::Colon
            | Token::Dot
            | Token::At
            | Token::Transpose
            | Token::Apostrophe
    )
}

fn too_deep(token: &TokenInfo, what: &str, limit: usize) -> SyntaxError {
    let message = match what {
        "operators" => format!(
            "This expression has more than {limit} operators in a row. Split it into several statements."
        ),
        "functions" => format!(
            "This function and the ones it uses are more than {limit} functions together."
        ),
        _ => format!("More than {limit} {what} are open here. Split this code into functions."),
    };
    SyntaxError {
        message,
        position: token.position,
        found_token: None,
        expected: None,
    }
}
