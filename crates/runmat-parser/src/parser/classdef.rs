use runmat_lexer::Token;

use crate::{
    ast::ClassPropertyDecl, Attr, ClassMember, ClassNamedDecl, ClassParentSyntax, Stmt, SyntaxError,
};

use super::Parser;

impl Parser {
    pub(super) fn parse_classdef(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::ClassDef);
        let attributes = self.parse_optional_attr_list();
        let name = self.parse_qualified_name()?;
        let mut parents = Vec::new();
        if self.consume(&Token::Less) {
            parents.push(self.parse_qualified_name()?);
            while self.consume(&Token::And) {
                parents.push(self.parse_qualified_name()?);
            }
        }
        let mut handle_compatible = None;
        for attr in attributes
            .iter()
            .filter(|attr| attr.name.eq_ignore_ascii_case("HandleCompatible"))
        {
            if handle_compatible.is_some() {
                return Err(self.error("class repeats HandleCompatible"));
            }
            handle_compatible = Some(match attr.value.as_deref().map(str::trim) {
                None | Some("true" | "1") => true,
                Some("false" | "0") => false,
                _ => return Err(self.error("HandleCompatible requires a literal logical value")),
            });
        }
        let (super_class, direct_superclasses) = if parents.len() > 1 || handle_compatible.is_some()
        {
            (
                None,
                Some(ClassParentSyntax {
                    names: parents,
                    handle_compatible,
                }),
            )
        } else {
            (parents.pop(), None)
        };
        let mut members: Vec<ClassMember> = Vec::new();
        let previous_class_context = self.current_classdef_name.clone();
        self.current_classdef_name = Some(name.clone());
        loop {
            if self.consume(&Token::Semicolon)
                || self.consume(&Token::Comma)
                || self.consume(&Token::Newline)
            {
                continue;
            }
            match self.peek_token() {
                Some(Token::Properties) => {
                    let block_start = self.tokens[self.pos].position;
                    self.pos += 1;
                    let attrs = self.parse_optional_attr_list();
                    let props = self.parse_properties_names_block()?;
                    if !self.consume(&Token::End) {
                        return Err(self.error("expected 'end' after properties"));
                    }
                    let block_end = self.last_token_end();
                    members.push(ClassMember::Properties {
                        attributes: attrs,
                        names: props,
                        span: self.span_from(block_start, block_end),
                    });
                }
                Some(Token::Methods) => {
                    let block_start = self.tokens[self.pos].position;
                    self.pos += 1;
                    let attrs = self.parse_optional_attr_list();
                    let previous_method_context = std::mem::replace(
                        &mut self.direct_instance_method,
                        !attrs
                            .iter()
                            .any(|attr| attr.name.eq_ignore_ascii_case("Static")),
                    );
                    let body = if attrs.iter().any(|attr| {
                        attr.name.eq_ignore_ascii_case("Abstract")
                            && attr
                                .value
                                .as_deref()
                                .is_none_or(|v| v == "true" || v == "1")
                    }) {
                        self.parse_abstract_methods()
                    } else {
                        self.parse_block(|t| matches!(t, Token::End))
                    };
                    self.direct_instance_method = previous_method_context;
                    let body = body?;
                    if !self.consume(&Token::End) {
                        return Err(self.error("expected 'end' after methods"));
                    }
                    let block_end = self.last_token_end();
                    members.push(ClassMember::Methods {
                        attributes: attrs,
                        body,
                        span: self.span_from(block_start, block_end),
                    });
                }
                Some(Token::Events) => {
                    let block_start = self.tokens[self.pos].position;
                    self.pos += 1;
                    let attrs = self.parse_optional_attr_list();
                    let names = self.parse_name_block(false)?;
                    if !self.consume(&Token::End) {
                        return Err(self.error("expected 'end' after events"));
                    }
                    let block_end = self.last_token_end();
                    members.push(ClassMember::Events {
                        attributes: attrs,
                        names,
                        span: self.span_from(block_start, block_end),
                    });
                }
                Some(Token::Enumeration) => {
                    let block_start = self.tokens[self.pos].position;
                    self.pos += 1;
                    let attrs = self.parse_optional_attr_list();
                    let names = self.parse_name_block(true)?;
                    if !self.consume(&Token::End) {
                        return Err(self.error("expected 'end' after enumeration"));
                    }
                    let block_end = self.last_token_end();
                    members.push(ClassMember::Enumeration {
                        attributes: attrs,
                        names,
                        span: self.span_from(block_start, block_end),
                    });
                }
                Some(Token::Arguments) => {
                    let block_start = self.tokens[self.pos].position;
                    self.pos += 1;
                    let attrs = self.parse_optional_attr_list();
                    let names = self.parse_name_block(false)?;
                    if !self.consume(&Token::End) {
                        return Err(self.error("expected 'end' after arguments"));
                    }
                    let block_end = self.last_token_end();
                    members.push(ClassMember::Arguments {
                        attributes: attrs,
                        names,
                        span: self.span_from(block_start, block_end),
                    });
                }
                Some(Token::End) => {
                    self.pos += 1;
                    break;
                }
                _ => break,
            }
        }
        let end = self.last_token_end();
        self.current_classdef_name = previous_class_context;
        Ok(Stmt::ClassDef {
            attributes,
            name,
            super_class,
            direct_superclasses,
            members,
            span: self.span_from(start, end),
        })
    }

    fn parse_name_block(&mut self, enumeration: bool) -> Result<Vec<ClassNamedDecl>, SyntaxError> {
        let mut names = Vec::new();
        while let Some(tok) = self.peek_token() {
            if matches!(tok, Token::End) {
                break;
            }
            if self.consume(&Token::Semicolon)
                || self.consume(&Token::Comma)
                || self.consume(&Token::Newline)
            {
                continue;
            }
            if self.peek_token().is_some_and(Token::can_be_identifier) {
                let start = self.tokens[self.pos].position;
                let name = self.expect_ident()?;
                let arguments = if enumeration && self.consume(&Token::LParen) {
                    self.parse_call_arguments_until(
                        Token::RParen,
                        "expected ')' after enumeration arguments",
                        ")",
                    )?
                } else {
                    Vec::new()
                };
                names.push(ClassNamedDecl {
                    arguments,
                    name,
                    span: self.span_from(start, self.last_token_end()),
                });
            } else {
                break;
            }
        }
        Ok(names)
    }

    fn parse_abstract_methods(&mut self) -> Result<Vec<Stmt>, SyntaxError> {
        let mut methods = Vec::new();
        while let Some(token) = self.peek_token() {
            match token {
                Token::End => break,
                Token::Newline | Token::Semicolon | Token::Comma => self.pos += 1,
                Token::Function => methods.push(self.parse_function(false)?),
                _ => methods.push(self.parse_function(true)?),
            }
        }
        Ok(methods)
    }

    fn parse_properties_names_block(&mut self) -> Result<Vec<ClassPropertyDecl>, SyntaxError> {
        // Property constraints use the same size, class and validator syntax as inputs.
        let mut names = Vec::new();
        while let Some(tok) = self.peek_token() {
            if matches!(tok, Token::End) {
                break;
            }
            if self.consume(&Token::Semicolon)
                || self.consume(&Token::Comma)
                || self.consume(&Token::Newline)
            {
                continue;
            }
            if self.peek_token().is_some_and(Token::can_be_identifier) {
                let start = self.tokens[self.pos].position;
                let mut declaration = self.parse_function_argument_validation_decl()?;
                if declaration.has_unsupported_trailing || declaration.name.contains('.') {
                    return Err(self.error("invalid property declaration"));
                }
                let default = declaration.default_value.take();
                let constrained = declaration.size.is_some()
                    || declaration.class_name.is_some()
                    || !declaration.validators.is_empty();
                names.push(ClassPropertyDecl {
                    name: declaration.name.clone(),
                    validation: constrained.then(|| Box::new(declaration)),
                    default,
                    span: self.span_from(start, self.last_token_end()),
                });
            } else {
                break;
            }
        }
        Ok(names)
    }

    pub(super) fn parse_optional_attr_list(&mut self) -> Vec<Attr> {
        // Minimal parsing of attribute lists: (Attr, Attr=Value, ...)
        let mut attrs: Vec<Attr> = Vec::new();
        if !self.consume(&Token::LParen) {
            return attrs;
        }
        loop {
            if self.consume(&Token::RParen) {
                break;
            }
            let attribute_start = self.tokens.get(self.pos).map(|token| token.position);
            let negated = self.consume(&Token::Tilde);
            match self.peek_token() {
                Some(token) if token.can_be_identifier() => {
                    let start = attribute_start.unwrap_or(self.tokens[self.pos].position);
                    let name = self.next().expect("peeked attribute identifier").lexeme;
                    let mut value = negated.then(|| "false".to_owned());
                    if self.consume(&Token::Assign) {
                        value = self.parse_attribute_value();
                    }
                    attrs.push(Attr {
                        name,
                        value,
                        span: self.span_from(start, self.last_token_end()),
                    });
                    let _ = self.consume(&Token::Comma);
                }
                Some(Token::Comma) => {
                    self.pos += 1;
                }
                Some(Token::RParen) => {
                    self.pos += 1;
                    break;
                }
                Some(_) => {
                    self.pos += 1;
                }
                None => {
                    break;
                }
            }
        }
        attrs
    }

    fn parse_attribute_value(&mut self) -> Option<String> {
        let start = self.tokens.get(self.pos)?.position;
        let mut paren_depth = 0usize;
        let mut bracket_depth = 0usize;
        let mut brace_depth = 0usize;
        let mut end = start;
        while let Some(token) = self.tokens.get(self.pos) {
            let is_delimiter = paren_depth == 0
                && bracket_depth == 0
                && brace_depth == 0
                && matches!(token.token, Token::Comma | Token::RParen);
            if is_delimiter {
                break;
            }
            match token.token {
                Token::LParen => paren_depth += 1,
                Token::RParen => paren_depth = paren_depth.saturating_sub(1),
                Token::LBracket => bracket_depth += 1,
                Token::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
                Token::LBrace => brace_depth += 1,
                Token::RBrace => brace_depth = brace_depth.saturating_sub(1),
                _ => {}
            }
            end = token.end;
            self.pos += 1;
        }
        (end > start).then(|| self.input[start..end].trim().to_owned())
    }

    pub(super) fn parse_qualified_name(&mut self) -> Result<String, SyntaxError> {
        let mut parts = Vec::new();
        parts.push(self.expect_ident()?);
        while self.consume(&Token::Dot) {
            parts.push(self.expect_ident()?);
        }
        Ok(parts.join("."))
    }
}
