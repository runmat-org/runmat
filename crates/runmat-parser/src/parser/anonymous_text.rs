//! Normalized text of an anonymous function, as func2str and handle display
//! show it. MATLAB regenerates the text from the parsed function: `@(x) x + 1`
//! displays as `@(x)x+1`, and `@(x) [x 1]` as `@(x)[x,1]`.

use runmat_lexer::Token;

use super::{Parser, TokenInfo};

impl Parser {
    /// Text of tokens `first..end` (the `@` through the end of the body).
    /// Whitespace, comments and continuations between tokens are dropped.
    /// Inside `[]` or `{}`, a gap that separates two elements becomes `,` and
    /// a line break becomes `;`.
    pub(super) fn anonymous_function_text(&self, first: usize, end: usize) -> String {
        let tokens = &self.tokens[first..end.min(self.tokens.len())];
        let mut text = String::new();
        let mut groups: Vec<Token> = Vec::new();
        for (index, info) in tokens.iter().enumerate() {
            let in_elements = matches!(groups.last(), Some(Token::LBracket | Token::LBrace));
            if info.token == Token::Newline {
                if in_elements && !text.ends_with([';', '[', '{', ',']) {
                    text.push(';');
                }
                continue;
            }
            if let Some(previous) = index.checked_sub(1).map(|i| &tokens[i]) {
                let gap = info.position > previous.end;
                if gap
                    && in_elements
                    && previous.token != Token::Newline
                    && ends_value(&previous.token)
                    && starts_element(info, tokens.get(index + 1))
                {
                    text.push(',');
                }
            }
            match info.token {
                Token::LParen | Token::LBracket | Token::LBrace => groups.push(info.token.clone()),
                Token::RParen | Token::RBracket | Token::RBrace => {
                    groups.pop();
                }
                _ => {}
            }
            text.push_str(
                self.input
                    .get(info.position..info.end)
                    .unwrap_or(info.lexeme.as_str()),
            );
        }
        text
    }
}

fn ends_value(token: &Token) -> bool {
    matches!(
        token,
        Token::Ident
            | Token::Integer
            | Token::Float
            | Token::RadixInteger
            | Token::Str
            | Token::True
            | Token::False
            | Token::End
            | Token::RParen
            | Token::RBracket
            | Token::RBrace
            | Token::Apostrophe
            | Token::Transpose
    ) || token.can_be_identifier()
}

/// In a matrix, `x -1` is two elements and `x - 1` is one: a sign starts an
/// element only when it is attached to the operand after it.
fn starts_element(info: &TokenInfo, next: Option<&TokenInfo>) -> bool {
    match info.token {
        Token::Plus | Token::Minus => next.is_some_and(|next| next.position == info.end),
        Token::Ident
        | Token::Integer
        | Token::Float
        | Token::RadixInteger
        | Token::Str
        | Token::True
        | Token::False
        | Token::LParen
        | Token::LBracket
        | Token::LBrace
        | Token::At
        | Token::Tilde
        | Token::Question => true,
        _ => info.token.can_be_identifier(),
    }
}
