use runmat_lexer::Token;

use super::Parser;
use crate::{
    ast::{FunctionArgumentDeclaration, FunctionInputDeclaration},
    FunctionArgValidationDecl, FunctionArgumentsBlockKind, Span, SyntaxError,
};

pub(super) struct FunctionArgumentBlock {
    pub(super) kind: FunctionArgumentsBlockKind,
    pub(super) declarations: Vec<FunctionArgumentDeclaration>,
}

/// The executable AST currently carries lexical names, not input positions.
pub(super) struct LegacyFunctionInputs {
    pub(super) params: Vec<String>,
    pub(super) argument_validations: Vec<FunctionArgValidationDecl>,
    pub(super) argument_block_kinds: Vec<FunctionArgumentsBlockKind>,
}

impl Parser {
    pub(super) fn parse_function_inputs(
        &mut self,
    ) -> Result<Vec<FunctionInputDeclaration>, SyntaxError> {
        let mut inputs = Vec::new();
        if self.consume(&Token::LParen) {
            if !self.consume(&Token::RParen) {
                loop {
                    let start = self.current_position();
                    let input = if self.consume(&Token::Tilde) {
                        FunctionInputDeclaration::Ignored(
                            self.span_from(start, self.last_token_end()),
                        )
                    } else {
                        let name = self.expect_ident()?;
                        FunctionInputDeclaration::Named {
                            name,
                            span: self.span_from(start, self.last_token_end()),
                        }
                    };
                    inputs.push(input);
                    if !self.consume(&Token::Comma) {
                        break;
                    }
                }
                if !self.consume(&Token::RParen) {
                    return Err(self.error("expected ')'"));
                }
            }
        } else if !matches!(
            self.peek_token(),
            Some(Token::Newline | Token::Semicolon | Token::Comma | Token::End)
        ) {
            return Err(self.error("expected '(' or end of function signature"));
        }
        if let Some(index) = inputs
            .iter()
            .position(|input| input.name() == Some("varargin"))
        {
            if index != inputs.len() - 1 {
                return Err(self.error("'varargin' must be the last input parameter"));
            }
        }
        Ok(inputs)
    }

    pub(super) fn parse_function_argument_declaration(
        &mut self,
        kind: &FunctionArgumentsBlockKind,
    ) -> Result<FunctionArgumentDeclaration, SyntaxError> {
        let start = self.current_position();
        if self.consume(&Token::Tilde) {
            let span = self.span_from(start, self.last_token_end());
            if !matches!(kind, FunctionArgumentsBlockKind::Input) {
                return Err(input_error(
                    span,
                    None,
                    "ignored inputs require an input arguments block",
                ));
            }
            if !matches!(
                self.peek_token(),
                Some(Token::Semicolon | Token::Comma | Token::Newline | Token::End) | None
            ) {
                return Err(input_error(
                    span,
                    None,
                    "an ignored input declaration must be a bare '~'",
                ));
            }
            return Ok(FunctionArgumentDeclaration::Ignored(span));
        }
        let validation = self.parse_function_argument_validation_decl()?;
        Ok(FunctionArgumentDeclaration::Named {
            validation,
            span: self.span_from(start, self.last_token_end()),
        })
    }
}

fn input_error(span: Span, name: Option<&str>, message: &str) -> SyntaxError {
    SyntaxError {
        message: message.into(),
        position: span.start,
        found_token: Some(name.unwrap_or("~").into()),
        expected: None,
    }
}

impl LegacyFunctionInputs {
    pub(super) fn project(
        inputs: Vec<FunctionInputDeclaration>,
        blocks: Vec<FunctionArgumentBlock>,
    ) -> Result<Self, SyntaxError> {
        let ignored = inputs
            .iter()
            .find(|input| input.name().is_none())
            .map(FunctionInputDeclaration::span);
        let ignored_declaration = blocks
            .iter()
            .flat_map(|block| &block.declarations)
            .find(|decl| decl.name().is_none())
            .map(FunctionArgumentDeclaration::span);
        if let Some(span) = ignored.or(ignored_declaration) {
            check_ignored_positions(&inputs, &blocks)?;
            return Err(input_error(
                span,
                None,
                "ignored function inputs are not supported by the executable input layout yet",
            ));
        }

        let params = inputs
            .into_iter()
            .map(|input| match input {
                FunctionInputDeclaration::Named { name, .. } => name,
                FunctionInputDeclaration::Ignored(_) => {
                    unreachable!("ignored signature gated above")
                }
            })
            .collect();
        let mut argument_validations = Vec::new();
        let mut argument_block_kinds = Vec::with_capacity(blocks.len());
        for block in blocks {
            argument_block_kinds.push(block.kind);
            argument_validations.extend(block.declarations.into_iter().map(|decl| match decl {
                FunctionArgumentDeclaration::Named { validation, .. } => validation,
                FunctionArgumentDeclaration::Ignored(_) => {
                    unreachable!("ignored declaration gated above")
                }
            }));
        }
        Ok(Self {
            params,
            argument_validations,
            argument_block_kinds,
        })
    }
}

fn check_ignored_positions(
    inputs: &[FunctionInputDeclaration],
    blocks: &[FunctionArgumentBlock],
) -> Result<(), SyntaxError> {
    const MISMATCH: &str =
        "input arguments declarations must match the function signature in order";
    let input_blocks = blocks
        .iter()
        .filter(|block| block.kind == FunctionArgumentsBlockKind::Input);
    if input_blocks.clone().next().is_none() {
        return Ok(());
    }
    let mut declarations = input_blocks.flat_map(|block| &block.declarations);
    // varargin is declared separately when an explicit repeating block
    // owns it. Named-only lowering keeps its existing acceptance rules.
    let fixed_inputs = if inputs
        .last()
        .is_some_and(|input| input.name() == Some("varargin"))
        && blocks
            .iter()
            .any(|block| block.kind == FunctionArgumentsBlockKind::Repeating)
    {
        &inputs[..inputs.len() - 1]
    } else {
        inputs
    };
    for input in fixed_inputs {
        let declaration = declarations
            .next()
            .ok_or_else(|| input_error(input.span(), input.name(), MISMATCH))?;
        if input.name() != declaration.name() {
            return Err(input_error(
                declaration.span(),
                declaration.name(),
                MISMATCH,
            ));
        }
    }
    if let Some(extra) = declarations.next() {
        return Err(input_error(extra.span(), extra.name(), MISMATCH));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ParserOptions;

    #[test]
    fn function_inputs_preserve_ignored_positions_and_source_spans() {
        let source = "(~, keep, ~, varargin)\n    ~\n    keep (1,1) double\n    ~\n    varargin\n";
        let mut parser =
            super::super::prepare_parser(source, ParserOptions::default(), |_, _| {}, None)
                .unwrap();
        let inputs = parser.parse_function_inputs().unwrap();
        let tokens = inputs
            .iter()
            .map(|input| {
                let Span { start, end } = input.span();
                (input.name(), &source[start..end])
            })
            .collect::<Vec<_>>();
        assert_eq!(
            tokens,
            [
                (None, "~"),
                (Some("keep"), "keep"),
                (None, "~"),
                (Some("varargin"), "varargin")
            ]
        );

        let kind = FunctionArgumentsBlockKind::Input;
        let mut declarations = Vec::new();
        for _ in 0..3 {
            parser.skip_newlines();
            declarations.push(parser.parse_function_argument_declaration(&kind).unwrap());
        }
        let rows = declarations
            .iter()
            .map(|row| {
                let Span { start, end } = row.span();
                (row.name(), &source[start..end])
            })
            .collect::<Vec<_>>();
        assert_eq!(
            rows,
            [
                (None, "~"),
                (Some("keep"), "keep (1,1) double"),
                (None, "~")
            ]
        );
        parser.skip_newlines();
        let repeating = FunctionArgumentsBlockKind::Repeating;
        let repeated = parser
            .parse_function_argument_declaration(&repeating)
            .unwrap();
        let blocks = [
            FunctionArgumentBlock { kind, declarations },
            FunctionArgumentBlock {
                kind: repeating,
                declarations: vec![repeated],
            },
        ];
        check_ignored_positions(&inputs, &blocks).unwrap();
        let Err(disabled) = LegacyFunctionInputs::project(inputs, Vec::from(blocks)) else {
            panic!("a named-only Program must not acquire an ignored input");
        };
        assert_eq!(disabled.position, source.find('~').unwrap());
        assert_eq!(disabled.found_token.as_deref(), Some("~"));
    }
}
