//! Preserve debugger command operands for the normal command-call lowering.

use super::{quote_command_string, Parser};
use crate::debugger::parse_debug_stop_request;
use crate::{Expr, SyntaxError};
use runmat_lexer::Token;
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DebuggerCommandForm {
    Stop,
    ClearEvent,
}

impl Parser {
    pub(super) fn debugger_command_form(&self) -> Option<DebuggerCommandForm> {
        let name = &self.tokens.get(self.pos)?.lexeme;
        let first = &self.tokens.get(self.pos + 1)?.lexeme;
        if !self.command_arg_has_required_separator(1) {
            return None;
        }
        if name.eq_ignore_ascii_case("dbclear") && first.eq_ignore_ascii_case("if") {
            Some(DebuggerCommandForm::ClearEvent)
        } else if name.eq_ignore_ascii_case("dbstop")
            && ["in", "at", "if"]
                .iter()
                .any(|keyword| first.eq_ignore_ascii_case(keyword))
        {
            Some(DebuggerCommandForm::Stop)
        } else {
            None
        }
    }

    pub(super) fn parse_debugger_args(
        &mut self,
        form: DebuggerCommandForm,
    ) -> Result<Vec<Expr>, SyntaxError> {
        let event = self.debugger_word_is_if();
        let mut args = vec![self.parse_debugger_word()];
        while !ends_command(self.peek_token()) {
            let condition = !event && self.debugger_word_is_if();
            args.push(self.parse_debugger_word());
            if condition {
                args.push(self.parse_debugger_condition()?);
                break;
            }
        }
        let text: Vec<_> = args.iter().map(debugger_operand_text).collect();
        let words: Vec<_> = text.iter().map(|text| text.as_ref()).collect();
        let command = match form {
            DebuggerCommandForm::Stop => "dbstop",
            DebuggerCommandForm::ClearEvent => "dbclear",
        };
        parse_debug_stop_request(&words, self.options)
            .map_err(|error| self.error(&format!("{command}: {error}")))?;
        Ok(args)
    }

    fn debugger_word_is_if(&self) -> bool {
        self.tokens
            .get(self.pos)
            .is_some_and(|word| word.lexeme.eq_ignore_ascii_case("if"))
    }

    fn parse_debugger_word(&mut self) -> Expr {
        let first = self.next().expect("debugger word at current token");
        let start = first.position;
        let mut end = first.end;
        if first.token == Token::Str {
            return Expr::String(first.lexeme, self.span_from(start, end));
        }
        // File markers, anonymous-function locations and error identifiers
        // are single command words despite touching multiple lexer tokens.
        while !ends_command(self.peek_token()) && self.tokens_adjacent(self.pos - 1, self.pos) {
            end = self.next().expect("contiguous debugger token").end;
        }
        Expr::String(
            quote_command_string(&self.input[start..end]),
            self.span_from(start, end),
        )
    }

    fn parse_debugger_condition(&mut self) -> Result<Expr, SyntaxError> {
        if ends_command(self.peek_token()) {
            return Err(self.error("dbstop if requires a condition expression"));
        }
        let start = self.tokens[self.pos].position;
        let mut end = start;
        let mut closing = Vec::new();
        while let Some(token) = self.peek_token() {
            if closing.is_empty() && ends_command(Some(token)) {
                break;
            }
            match token {
                Token::LParen => closing.push(Token::RParen),
                Token::LBracket => closing.push(Token::RBracket),
                Token::LBrace => closing.push(Token::RBrace),
                Token::RParen | Token::RBracket | Token::RBrace => {
                    if closing.pop().as_ref() != Some(token) {
                        return Err(self.error("unmatched delimiter in dbstop condition"));
                    }
                }
                _ => {}
            }
            end = self.next().expect("debugger condition token").end;
        }
        if !closing.is_empty() {
            return Err(self.error("unclosed delimiter in dbstop condition"));
        }
        Ok(Expr::String(
            quote_command_string(&self.input[start..end]),
            self.span_from(start, end),
        ))
    }
}

fn debugger_operand_text(operand: &Expr) -> Cow<'_, str> {
    let Expr::String(literal, _) = operand else {
        unreachable!("debugger operands are quoted command text")
    };
    let content = &literal[1..literal.len() - 1];
    if literal.starts_with('"') && content.contains('"') {
        Cow::Owned(content.replace("\"\"", "\""))
    } else if literal.starts_with('\'') && content.contains('\'') {
        Cow::Owned(content.replace("''", "'"))
    } else {
        Cow::Borrowed(content)
    }
}

fn ends_command(token: Option<&Token>) -> bool {
    matches!(
        token,
        None | Some(Token::Semicolon | Token::Comma | Token::Newline)
    )
}
