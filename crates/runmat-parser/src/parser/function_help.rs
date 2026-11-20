use runmat_lexer::Token;

use crate::Span;

use super::Parser;

/// The first adjacent help comment belonging to a parsed function declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FunctionHelpLine {
    pub declaration: Span,
    pub comment: Span,
}

#[derive(Default)]
pub(super) struct FunctionHelpCollector {
    pub(super) comments: Vec<Span>,
    pub(super) lines: Vec<FunctionHelpLine>,
}

impl Parser {
    pub(super) fn following_function_help_line(&self) -> Option<Span> {
        let help = self.function_help.as_ref()?;
        let anchor = self.last_token_end();
        let line_end = anchor + self.input.get(anchor..)?.find('\n')?;
        if self.tokens[self.pos..]
            .iter()
            .take_while(|token| token.position < line_end)
            .any(|token| !matches!(token.token, Token::Semicolon | Token::Comma))
        {
            return None;
        }
        let next_line = line_end + 1;
        let index = help
            .comments
            .partition_point(|comment| comment.start < next_line);
        let comment = *help.comments.get(index)?;
        // A blank line, section marker, block comment or executable token
        // between the declaration and this comment breaks adjacency.
        self.input
            .get(next_line..comment.start)?
            .bytes()
            .all(|byte| matches!(byte, b' ' | b'\t'))
            .then_some(comment)
    }

    pub(super) fn record_function_help_line(&mut self, declaration: Span, comment: Option<Span>) {
        if let (Some(help), Some(comment)) = (&mut self.function_help, comment) {
            help.lines.push(FunctionHelpLine {
                declaration,
                comment,
            });
        }
    }
}
