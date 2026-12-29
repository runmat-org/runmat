use runmat_lexer::Token;

use crate::ast::{
    Attr, FunctionArgDim, FunctionArgSizeSpec, FunctionArgValidationDecl, FunctionArgValidatorDecl,
    FunctionArgumentBlock, FunctionArgumentsBlockKind, FunctionInputDeclarations, ImportFromName,
    ImportFromNames,
};
use crate::{Expr, Stmt, SyntaxError};

use super::{Parser, TokenInfo};

impl Parser {
    pub(super) fn parse_stmt_with_semicolon(&mut self) -> Result<Stmt, SyntaxError> {
        let stmt = self.parse_stmt()?;
        let is_semicolon_terminated = self.consume(&Token::Semicolon);
        Ok(self.finalize_stmt(stmt, is_semicolon_terminated))
    }

    fn parse_stmt(&mut self) -> Result<Stmt, SyntaxError> {
        match self.peek_token() {
            Some(Token::ShellCommand) => {
                let token = &self.tokens[self.pos];
                let command = token.lexeme[1..].trim_start();
                if command.is_empty() {
                    return Err(self.error("expected shell command after '!'"));
                }
                let span = self.span_from(token.position, token.end);
                let text = Expr::String(format!("'{}'", command.replace('\'', "''")), span);
                self.pos += 1;
                Ok(Stmt::ExprStmt(
                    Expr::CommandCall("system".into(), vec![text], span),
                    false,
                    span,
                ))
            }
            Some(Token::If) => self.parse_if(),
            Some(Token::For) => self.parse_for(),
            Some(Token::ParFor) => self.parse_parfor(),
            Some(Token::Spmd) => self.parse_spmd(),
            Some(Token::While) => self.parse_while(),
            Some(Token::Switch) => self.parse_switch(),
            Some(Token::Try) => self.parse_try_catch(),
            Some(Token::Import) => self.parse_import(),
            Some(Token::ClassDef) => self.parse_classdef(),
            Some(Token::Global) => self.parse_global(),
            Some(Token::Persistent) => self.parse_persistent(),
            Some(Token::Break) => {
                let token = &self.tokens[self.pos];
                self.pos += 1;
                Ok(Stmt::Break(self.span_from(token.position, token.end)))
            }
            Some(Token::Continue) => {
                let token = &self.tokens[self.pos];
                self.pos += 1;
                Ok(Stmt::Continue(self.span_from(token.position, token.end)))
            }
            Some(Token::Return) => {
                let token = &self.tokens[self.pos];
                self.pos += 1;
                Ok(Stmt::Return(self.span_from(token.position, token.end)))
            }
            Some(Token::Function) => self.parse_function(false),
            Some(Token::Isolated | Token::Async)
                if matches!(
                    self.peek_token_at(1),
                    Some(Token::Function | Token::Async | Token::Isolated)
                ) =>
            {
                self.parse_function(false)
            }
            Some(Token::LBracket) => {
                if self.looks_like_multi_assign_lhs() {
                    self.try_parse_multi_assign()
                } else {
                    let expr = self.parse_expr()?;
                    let span = expr.span();
                    Ok(Stmt::ExprStmt(expr, false, span))
                }
            }
            _ => {
                if self.peek_token().is_some_and(Token::can_be_identifier)
                    && self.peek_token_at(1) == Some(&Token::Assign)
                {
                    let name_token = self
                        .next()
                        .ok_or_else(|| self.error("expected identifier"))?;
                    if !self.consume(&Token::Assign) {
                        return Err(self.error_with_expected("expected assignment operator", "'='"));
                    }
                    let expr = self.parse_expr()?;
                    let span = self.span_from(name_token.position, expr.span().end);
                    Ok(Stmt::Assign(name_token.lexeme, expr, false, span))
                } else if self.is_simple_assignment_ahead() {
                    let name = self.expect_ident_syntax()?;
                    let start = self.tokens[self.pos.saturating_sub(1)].position;
                    if !self.consume(&Token::Assign) {
                        return Err(self.error_with_expected("expected assignment operator", "'='"));
                    }
                    let expr = self.parse_expr()?;
                    let span = self.span_from(start, expr.span().end);
                    Ok(Stmt::Assign(name, expr, false, span))
                } else if self.peek_token().is_some_and(Token::can_be_identifier) {
                    if self.looks_like_super_constructor_stmt() {
                        return self.parse_super_constructor_stmt();
                    }
                    if self.can_start_command_form() {
                        return self.parse_command_stmt();
                    }
                    if let Some(command) = self.try_parse_generic_command() {
                        return command;
                    }
                    if let Some(lv) = self.try_parse_lvalue_assign()? {
                        return Ok(lv);
                    }
                    if self.peek_token_at(1).is_some_and(Token::can_be_identifier)
                        && matches!(
                            self.peek_token_at(2),
                            Some(
                                Token::LParen
                                    | Token::Dot
                                    | Token::LBracket
                                    | Token::LBrace
                                    | Token::Transpose
                            )
                        )
                    {
                        return Err(self.error(
                            "Unexpected adjacency: interpret as function call? Use parentheses (e.g., foo(b(1))).",
                        ));
                    }
                    let expr = self.parse_expr()?;
                    let span = expr.span();
                    Ok(Stmt::ExprStmt(expr, false, span))
                } else {
                    let expr = self.parse_expr()?;
                    let span = expr.span();
                    Ok(Stmt::ExprStmt(expr, false, span))
                }
            }
        }
    }

    fn looks_like_super_constructor_stmt(&self) -> bool {
        if self.superclass_constructor_output.as_deref()
            != self.tokens.get(self.pos).map(|token| token.lexeme.as_str())
            || self.superclass_constructor_output.is_none()
            || !self.peek_token().is_some_and(Token::can_be_identifier)
            || self.peek_token_at(1) != Some(&Token::At)
            || !self.peek_token_at(2).is_some_and(Token::can_be_identifier)
        {
            return false;
        }
        let mut idx = 3usize;
        while self.peek_token_at(idx) == Some(&Token::Dot)
            && self
                .peek_token_at(idx + 1)
                .is_some_and(Token::can_be_identifier)
        {
            idx += 2;
        }
        matches!(self.peek_token_at(idx), Some(Token::LParen))
    }

    fn parse_super_constructor_stmt(&mut self) -> Result<Stmt, SyntaxError> {
        let target = self
            .next()
            .ok_or_else(|| self.error("expected constructor target"))?;
        let target_name = target.lexeme.clone();
        let start = target.position;
        if !self.consume(&Token::At) {
            return Err(
                self.error_with_expected("expected '@' for superclass constructor syntax", "'@'")
            );
        }
        let mut super_parts = Vec::new();
        super_parts.push(self.expect_ident_syntax()?);
        while self.consume(&Token::Dot) {
            super_parts.push(self.expect_ident_syntax()?);
        }
        let super_name = super_parts.join(".");
        if !self.consume(&Token::LParen) {
            return Err(
                self.error_with_expected("expected '(' after superclass constructor name", "'('")
            );
        }
        let args = self.parse_call_arguments_until(
            Token::RParen,
            "expected ',' or ')' in argument list",
            "',' or ')'",
        )?;
        let end = self.last_token_end();
        let span = self.span_from(start, end);
        let class_name = self.current_classdef_name.clone().ok_or_else(|| {
            self.error("superclass constructor syntax is only valid inside classdef methods")
        })?;
        let call = Expr::SuperConstructorCall {
            current_class: class_name,
            super_class: super_name,
            args,
            span,
        };
        Ok(Stmt::Assign(target_name, call, false, span))
    }

    fn looks_like_multi_assign_lhs(&self) -> bool {
        if self.peek_token() != Some(&Token::LBracket) {
            return false;
        }
        let mut i = self.pos;
        let mut paren_depth = 0usize;
        let mut brace_depth = 0usize;
        let mut bracket_depth = 0usize;
        while let Some(info) = self.tokens.get(i) {
            match info.token {
                Token::LParen => paren_depth += 1,
                Token::RParen => {
                    if paren_depth == 0 {
                        return false;
                    }
                    paren_depth -= 1;
                }
                Token::LBrace => brace_depth += 1,
                Token::RBrace => {
                    if brace_depth == 0 {
                        return false;
                    }
                    brace_depth -= 1;
                }
                Token::LBracket => bracket_depth += 1,
                Token::RBracket => {
                    if bracket_depth == 0 {
                        return false;
                    }
                    bracket_depth -= 1;
                    if bracket_depth == 0 {
                        return matches!(
                            self.tokens.get(i + 1).map(|next| &next.token),
                            Some(Token::Assign)
                        );
                    }
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn parse_if(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::If);
        let cond = self.parse_expr()?;
        let then_body =
            self.parse_block(|t| matches!(t, Token::Else | Token::ElseIf | Token::End))?;
        let mut elseif_blocks = Vec::new();
        while self.consume(&Token::ElseIf) {
            let c = self.parse_expr()?;
            let body =
                self.parse_block(|t| matches!(t, Token::Else | Token::ElseIf | Token::End))?;
            elseif_blocks.push((c, body));
        }
        let else_body = if self.consume(&Token::Else) {
            Some(self.parse_block(|t| matches!(t, Token::End))?)
        } else {
            None
        };
        if !self.consume(&Token::End) {
            return Err(self.error("expected 'end'"));
        }
        let end = self.last_token_end();
        Ok(Stmt::If {
            cond,
            then_body,
            elseif_blocks,
            else_body,
            span: self.span_from(start, end),
        })
    }

    fn parse_while(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::While);
        let cond = self.parse_expr()?;
        let body = self.parse_block(|t| matches!(t, Token::End))?;
        if !self.consume(&Token::End) {
            return Err(self.error("expected 'end'"));
        }
        let end = self.last_token_end();
        Ok(Stmt::While {
            cond,
            body,
            span: self.span_from(start, end),
        })
    }

    fn parse_for(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::For);
        let parenthesized = self.consume(&Token::LParen);
        let var = self.expect_ident()?;
        if !self.consume(&Token::Assign) {
            return Err(self.error("expected '='"));
        }
        let expr = self.parse_expr()?;
        if parenthesized && !self.consume(&Token::RParen) {
            return Err(self.error("expected ')' after for control"));
        }
        let body = self.parse_block(|t| matches!(t, Token::End))?;
        if !self.consume(&Token::End) {
            return Err(self.error("expected 'end'"));
        }
        let end = self.last_token_end();
        Ok(Stmt::For {
            var,
            expr,
            body,
            span: self.span_from(start, end),
        })
    }

    fn parse_parfor(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::ParFor);
        let parenthesized = self.consume(&Token::LParen);
        let var = self.expect_ident()?;
        if !self.consume(&Token::Assign) {
            return Err(self.error("expected '='"));
        }
        let expr = self.parse_expr()?;
        let maximum_workers = if parenthesized && self.consume(&Token::Comma) {
            Some(self.parse_expr()?)
        } else {
            None
        };
        if parenthesized && !self.consume(&Token::RParen) {
            return Err(self.error("expected ')' after parfor control"));
        }
        let body = self.parse_block(|t| matches!(t, Token::End))?;
        if !self.consume(&Token::End) {
            return Err(self.error("expected 'end'"));
        }
        let end = self.last_token_end();
        Ok(Stmt::ParFor {
            var,
            expr,
            maximum_workers,
            body,
            span: self.span_from(start, end),
        })
    }

    fn parse_spmd(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::Spmd);
        let header = if self.consume(&Token::LParen) {
            if self.consume(&Token::RParen) {
                return Err(self.error("spmd control list cannot be empty; omit parentheses"));
            } else {
                let first = self.parse_expr()?;
                let second = self
                    .consume(&Token::Comma)
                    .then(|| self.parse_expr())
                    .transpose()?;
                let third = if second.is_some() && self.consume(&Token::Comma) {
                    Some(self.parse_expr()?)
                } else {
                    None
                };
                if third.is_some() && self.consume(&Token::Comma) {
                    return Err(self.error("spmd accepts at most three control arguments"));
                }
                if !self.consume(&Token::RParen) {
                    return Err(self.error("expected ')' after spmd lab range"));
                }
                match (second, third) {
                    (None, None) => crate::ast::SpmdHeader::One(first),
                    (Some(second), None) => crate::ast::SpmdHeader::Two(first, second),
                    (Some(second), Some(third)) => {
                        crate::ast::SpmdHeader::Three(first, second, third)
                    }
                    (None, Some(_)) => unreachable!(),
                }
            }
        } else {
            crate::ast::SpmdHeader::Default
        };
        let body = self.parse_block(|t| matches!(t, Token::End))?;
        if !self.consume(&Token::End) {
            return Err(self.error("expected 'end'"));
        }
        let end = self.last_token_end();
        Ok(Stmt::Spmd {
            header,
            body,
            span: self.span_from(start, end),
        })
    }

    pub(super) fn parse_function(&mut self, prototype: bool) -> Result<Stmt, SyntaxError> {
        self.parse_function_decl(prototype, false)
    }

    pub(super) fn parse_function_decl(
        &mut self,
        prototype: bool,
        implicit: bool,
    ) -> Result<Stmt, SyntaxError> {
        let header = self.pos;
        let start = self.tokens[self.pos].position;
        let mut isolated = false;
        let mut is_async = false;
        loop {
            if self.consume(&Token::Isolated) {
                if isolated {
                    return Err(self.error("duplicate 'isolated' function modifier"));
                }
                isolated = true;
            } else if self.consume(&Token::Async) {
                if is_async {
                    return Err(self.error("duplicate 'async' function modifier"));
                }
                is_async = true;
            } else {
                break;
            }
        }
        if (isolated || is_async) && self.peek_token() != Some(&Token::Function) {
            return Err(self.error("expected 'function' after function modifier"));
        }
        self.consume(&Token::Function);
        let mut outputs = Vec::new();
        if self.consume(&Token::LBracket) {
            if self.peek_token() != Some(&Token::RBracket) {
                outputs.push(self.expect_ident_or_tilde()?);
                while self.consume_output_separator() {
                    outputs.push(self.expect_ident_or_tilde()?);
                }
            }
            if !self.consume(&Token::RBracket) {
                return Err(self.error("expected ']'"));
            }
            if !self.consume(&Token::Assign) {
                return Err(self.error("expected '='"));
            }
        } else if self.peek_token().is_some_and(Token::can_be_identifier)
            && self.peek_token_at(1) == Some(&Token::Assign)
        {
            outputs.push(self.next().unwrap().lexeme);
            self.consume(&Token::Assign);
        }
        let name = if self.current_classdef_name.is_some() {
            self.parse_qualified_name()?
        } else {
            self.expect_ident()?
        };
        let signature = self.parse_function_inputs()?;
        if let Some(idx) = outputs.iter().position(|o| o == "varargout") {
            if idx != outputs.len() - 1 {
                return Err(self.error("'varargout' must be the last output parameter"));
            }
            if outputs.iter().filter(|o| o.as_str() == "varargout").count() > 1 {
                return Err(self.error("'varargout' cannot appear more than once"));
            }
        }

        if prototype {
            if !matches!(
                self.peek_token(),
                Some(Token::Newline | Token::Semicolon | Token::Comma | Token::End)
            ) {
                return Err(self.error("expected end of abstract method signature"));
            }
            let inputs = FunctionInputDeclarations {
                signature,
                argument_blocks: Vec::new(),
            };
            inputs.require_executable_inputs()?;
            return Ok(Stmt::Function {
                name,
                inputs,
                outputs,
                body: Vec::new(),
                isolated,
                is_async,
                span: self.span_from(start, self.last_token_end()),
            });
        }

        // Optional function-level arguments block.
        // Allow leading separators/newlines between the signature and `arguments`.
        let mut function_help = self.following_function_help_line();
        while self.consume(&Token::Semicolon)
            || self.consume(&Token::Comma)
            || self.consume(&Token::Newline)
        {}
        let mut argument_blocks = Vec::new();
        while self.peek_token() == Some(&Token::Arguments)
            && matches!(
                self.peek_token_at(1),
                Some(Token::Newline | Token::Semicolon | Token::Comma | Token::LParen)
            )
        {
            self.pos += 1;
            let attrs = self.parse_optional_attr_list();
            let kind = Self::function_arguments_block_kind(&attrs);
            let mut declarations = Vec::new();
            // Parse simple MATLAB function arguments-block declarations.
            while let Some(token) = self.peek_token() {
                if matches!(token, Token::End) {
                    self.pos += 1;
                    if function_help.is_none() {
                        function_help = self.following_function_help_line();
                    }
                    break;
                }
                if self.consume(&Token::Semicolon)
                    || self.consume(&Token::Comma)
                    || self.consume(&Token::Newline)
                {
                    continue;
                }
                declarations.push(self.parse_function_argument_declaration(&kind)?);
            }
            while self.consume(&Token::Semicolon)
                || self.consume(&Token::Comma)
                || self.consume(&Token::Newline)
            {}
            argument_blocks.push(FunctionArgumentBlock { kind, declarations });
        }

        let inputs = FunctionInputDeclarations {
            signature,
            argument_blocks,
        };
        inputs.require_executable_inputs()?;
        // A leading receiver@Superclass(...) is constructor assignment only
        // inside the class's own instance constructor and for its output.
        // Ordinary method statements use the same superclass expression as
        // calls with assigned output; they must not acquire constructor edges.
        let direct_instance_method = std::mem::replace(&mut self.direct_instance_method, false);
        let constructor_output = if direct_instance_method
            && self
                .current_classdef_name
                .as_deref()
                .and_then(|class| class.rsplit('.').next())
                == Some(name.as_str())
        {
            outputs
                .first()
                .filter(|output| output.as_str() != "~")
                .cloned()
        } else {
            None
        };
        let previous_output =
            std::mem::replace(&mut self.superclass_constructor_output, constructor_output);
        let body = self
            .parse_block(|t| matches!(t, Token::End) || (implicit && matches!(t, Token::Function)));
        self.superclass_constructor_output = previous_output;
        self.direct_instance_method = direct_instance_method;
        let body = body?;
        // A standalone function file may terminate at EOF. Class methods
        // and nested functions always require explicit delimiters.
        if implicit {
            if self.peek_token().is_some() && self.peek_token() != Some(&Token::Function) {
                return Err(self.error("unexpected explicit function end"));
            }
        } else if !self.consume(&Token::End)
            && (self.peek_token().is_some()
                || self.tokens[..header]
                    .iter()
                    .any(|t| !matches!(t.token, Token::Newline | Token::Comma | Token::Semicolon))
                || body
                    .iter()
                    .any(|stmt| matches!(stmt, Stmt::Function { .. })))
        {
            return Err(self.error("expected 'end'"));
        }
        let end = self.last_token_end();
        let span = self.span_from(start, end);
        self.record_function_help_line(span, function_help);
        Ok(Stmt::Function {
            name,
            inputs,
            outputs,
            body,
            isolated,
            is_async,
            span,
        })
    }

    fn function_arguments_block_kind(attrs: &[Attr]) -> FunctionArgumentsBlockKind {
        let flag =
            |attr: &Attr, name: &str| attr.value.is_none() && attr.name.eq_ignore_ascii_case(name);
        match attrs {
            [] => FunctionArgumentsBlockKind::Input,
            [attr] if flag(attr, "Input") => FunctionArgumentsBlockKind::Input,
            [attr] if flag(attr, "Output") => FunctionArgumentsBlockKind::Output,
            [attr] if flag(attr, "Repeating") => FunctionArgumentsBlockKind::Repeating,
            [a, b]
                if (flag(a, "Input") && flag(b, "Repeating"))
                    || (flag(a, "Repeating") && flag(b, "Input")) =>
            {
                FunctionArgumentsBlockKind::Repeating
            }
            _ => FunctionArgumentsBlockKind::Unsupported(attrs.to_vec()),
        }
    }

    pub(super) fn parse_function_argument_validation_decl(
        &mut self,
    ) -> Result<FunctionArgValidationDecl, SyntaxError> {
        let name = self.parse_qualified_name_in_stmt()?;
        let mut size = None;
        if self.consume(&Token::LParen) {
            let rows = self.parse_function_argument_dim()?;
            if !self.consume(&Token::Comma) {
                return Err(self.error("expected ',' in arguments size spec"));
            }
            let cols = self.parse_function_argument_dim()?;
            let mut trailing = Vec::new();
            while self.consume(&Token::Comma) {
                trailing.push(self.parse_function_argument_dim()?);
            }
            if !self.consume(&Token::RParen) {
                return Err(self.error("expected ')' after arguments size spec"));
            }
            size = Some(FunctionArgSizeSpec {
                rows,
                cols,
                trailing,
            });
        }

        let mut class_name = None;
        let mut validators = Vec::new();
        if self.peek_token().is_some_and(Token::can_be_identifier) {
            let candidate = self.parse_qualified_name_in_stmt()?;
            if self.peek_token() == Some(&Token::LParen) {
                validators.push(self.parse_function_argument_validator_decl_with_name(candidate)?);
            } else {
                class_name = Some(candidate);
            }
        }
        loop {
            if self.consume(&Token::LBrace) {
                loop {
                    let validator = self.parse_function_argument_validator_decl()?;
                    validators.push(validator);
                    if self.consume(&Token::Comma) {
                        continue;
                    }
                    if !self.consume(&Token::RBrace) {
                        return Err(self.error("expected '}' after arguments validators"));
                    }
                    break;
                }
                continue;
            }
            if self.peek_token().is_some_and(Token::can_be_identifier) {
                validators.push(self.parse_function_argument_validator_decl()?);
                continue;
            }
            break;
        }

        let default_value = if self.consume(&Token::Assign) {
            Some(self.parse_expr()?)
        } else {
            None
        };

        // Record unsupported trailing tokens on the same logical line.
        let mut has_unsupported_trailing = false;
        let mut paren_depth = 0usize;
        let mut brace_depth = 0usize;
        let mut bracket_depth = 0usize;
        while let Some(token) = self.peek_token() {
            let at_top_level = paren_depth == 0 && brace_depth == 0 && bracket_depth == 0;
            if at_top_level
                && matches!(
                    token,
                    Token::Semicolon | Token::Comma | Token::Newline | Token::End
                )
            {
                break;
            }
            has_unsupported_trailing = true;
            match token {
                Token::LParen => paren_depth += 1,
                Token::RParen => paren_depth = paren_depth.saturating_sub(1),
                Token::LBrace => brace_depth += 1,
                Token::RBrace => brace_depth = brace_depth.saturating_sub(1),
                Token::LBracket => bracket_depth += 1,
                Token::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
                _ => {}
            }
            self.pos += 1;
        }

        Ok(FunctionArgValidationDecl {
            name,
            size,
            class_name,
            validators,
            default_value,
            has_unsupported_trailing,
        })
    }

    fn parse_function_argument_dim(&mut self) -> Result<FunctionArgDim, SyntaxError> {
        if self.consume(&Token::Colon) {
            return Ok(FunctionArgDim::Any);
        }
        match self.next() {
            Some(token) if matches!(token.token, Token::Integer | Token::Float) => {
                let parsed = token.lexeme.parse::<usize>().map_err(|_| {
                    self.error_at_with_expected(
                        &token,
                        "arguments size spec must use non-negative integer dimensions",
                        "non-negative integer dimension",
                    )
                })?;
                Ok(FunctionArgDim::Exact(parsed))
            }
            Some(token) => Err(self.error_at_with_expected(
                &token,
                "expected numeric dimension or ':' in arguments size spec",
                "numeric dimension or ':'",
            )),
            None => Err(self.error_with_expected(
                "expected numeric dimension or ':' in arguments size spec",
                "numeric dimension or ':'",
            )),
        }
    }

    fn parse_qualified_name_in_stmt(&mut self) -> Result<String, SyntaxError> {
        let mut parts = Vec::new();
        parts.push(self.expect_ident()?);
        while self.consume(&Token::Dot) {
            parts.push(self.expect_ident()?);
        }
        Ok(parts.join("."))
    }

    fn parse_function_argument_validator_decl(
        &mut self,
    ) -> Result<FunctionArgValidatorDecl, SyntaxError> {
        let name = self.parse_qualified_name_in_stmt()?;
        self.parse_function_argument_validator_decl_with_name(name)
    }

    fn parse_function_argument_validator_decl_with_name(
        &mut self,
        name: String,
    ) -> Result<FunctionArgValidatorDecl, SyntaxError> {
        let mut args = Vec::new();
        if self.consume(&Token::LParen) && !self.consume(&Token::RParen) {
            loop {
                args.push(self.parse_expr()?);
                if self.consume(&Token::Comma) {
                    continue;
                }
                if !self.consume(&Token::RParen) {
                    return Err(self.error("expected ')' after arguments validator arguments"));
                }
                break;
            }
        }
        Ok(FunctionArgValidatorDecl { name, args })
    }

    pub(super) fn parse_block<F>(&mut self, term: F) -> Result<Vec<Stmt>, SyntaxError>
    where
        F: Fn(&Token) -> bool,
    {
        let mut body = Vec::new();
        while let Some(tok) = self.peek_token() {
            if term(tok) {
                break;
            }
            if self.consume(&Token::Semicolon)
                || self.consume(&Token::Comma)
                || self.consume(&Token::Newline)
            {
                continue;
            }
            let stmt = self.parse_stmt()?;
            let is_semicolon_terminated = self.consume(&Token::Semicolon);
            body.push(self.finalize_stmt(stmt, is_semicolon_terminated));
        }
        Ok(body)
    }

    fn parse_switch(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::Switch);
        let control = self.parse_expr()?;
        let mut cases = Vec::new();
        let mut otherwise: Option<Vec<Stmt>> = None;
        loop {
            if self.consume(&Token::Newline) || self.consume(&Token::Semicolon) {
                continue;
            }
            if self.consume(&Token::Case) {
                let val = self.parse_expr()?;
                let body =
                    self.parse_block(|t| matches!(t, Token::Case | Token::Otherwise | Token::End))?;
                cases.push((val, body));
            } else if self.consume(&Token::Otherwise) {
                let body = self.parse_block(|t| matches!(t, Token::End))?;
                otherwise = Some(body);
            } else if self.consume(&Token::Comma) {
                continue;
            } else {
                break;
            }
        }
        if !self.consume(&Token::End) {
            return Err(self.error("expected 'end' for switch"));
        }
        let end = self.last_token_end();
        Ok(Stmt::Switch {
            expr: control,
            cases,
            otherwise,
            span: self.span_from(start, end),
        })
    }

    fn parse_try_catch(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::Try);
        let try_body = self.parse_block(|t| matches!(t, Token::Catch | Token::End))?;
        // `try ... end` without a catch block is valid: an error in the try
        // block is discarded and execution continues after `end`.
        if self.consume(&Token::End) {
            let end = self.last_token_end();
            return Ok(Stmt::TryCatch {
                try_body,
                catch_var: None,
                catch_body: Vec::new(),
                span: self.span_from(start, end),
            });
        }
        if !self.consume(&Token::Catch) {
            return Err(self.error("expected 'catch' after try"));
        }
        let catch_var = if self.peek_token().is_some_and(Token::can_be_identifier) {
            Some(self.expect_ident()?)
        } else {
            None
        };
        let catch_body = self.parse_block(|t| matches!(t, Token::End))?;
        if !self.consume(&Token::End) {
            return Err(self.error("expected 'end' after catch"));
        }
        let end = self.last_token_end();
        Ok(Stmt::TryCatch {
            try_body,
            catch_var,
            catch_body,
            span: self.span_from(start, end),
        })
    }

    fn parse_import(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::Import);
        // `import * as x from "…"` and `import { a } from "…"` name a design file or module;
        // `import pkg.fn` and `import pkg.*` keep MATLAB's meaning.
        if matches!(self.peek_token(), Some(Token::Star | Token::LBrace)) {
            return self.parse_import_from(start);
        }
        let mut path = Vec::new();
        path.push(self.expect_ident()?);
        let mut wildcard = false;
        loop {
            if self.consume(&Token::DotStar) {
                wildcard = true;
                break;
            }
            if self.consume(&Token::Dot) {
                if self.consume(&Token::Star) {
                    wildcard = true;
                    break;
                } else {
                    path.push(self.expect_ident()?);
                    continue;
                }
            }
            break;
        }
        let end = self.last_token_end();
        Ok(Stmt::Import {
            path,
            wildcard,
            span: self.span_from(start, end),
        })
    }

    fn parse_import_from(&mut self, start: usize) -> Result<Stmt, SyntaxError> {
        let names = if self.consume(&Token::Star) {
            self.expect_word("as")?;
            let (alias, alias_span) = self.expect_ident_spanned()?;
            ImportFromNames::Namespace { alias, alias_span }
        } else {
            self.consume(&Token::LBrace);
            let mut names = Vec::new();
            loop {
                if self.consume(&Token::RBrace) {
                    break;
                }
                let (name, name_span) = self.expect_ident_spanned()?;
                let alias = if self.peek_word("as") {
                    self.pos += 1;
                    Some(self.expect_ident_spanned()?)
                } else {
                    None
                };
                names.push(ImportFromName {
                    name,
                    name_span,
                    alias,
                });
                if self.consume(&Token::Comma) {
                    continue;
                }
                if self.consume(&Token::RBrace) {
                    break;
                }
                return Err(self.error_with_expected(
                    "expected `,` or `}` in the import's name list",
                    "',' or '}'",
                ));
            }
            if names.is_empty() {
                return Err(self.error_with_expected(
                    "an import's name list names at least one name",
                    "identifier",
                ));
            }
            ImportFromNames::Named(names)
        };
        self.expect_word("from")?;
        let (from, from_span) = match self.next() {
            Some(TokenInfo {
                token: Token::Str,
                lexeme,
                position,
                end,
            }) => (unquote(&lexeme), self.span_from(position, end)),
            Some(token) => {
                return Err(self.error_at_with_expected(
                    &token,
                    "expected the quoted path of the file to import from",
                    "\"path\"",
                ))
            }
            None => {
                return Err(self.error_with_expected(
                    "expected the quoted path of the file to import from",
                    "\"path\"",
                ))
            }
        };
        let end = self.last_token_end();
        Ok(Stmt::ImportFrom {
            from,
            from_span,
            names,
            span: self.span_from(start, end),
        })
    }

    /// Whether the next token is the identifier `word` (`as`, `from`).
    fn peek_word(&self, word: &str) -> bool {
        self.peek()
            .is_some_and(|t| t.token.can_be_identifier() && t.lexeme == word)
    }

    fn expect_word(&mut self, word: &str) -> Result<(), SyntaxError> {
        if self.peek_word(word) {
            self.pos += 1;
            return Ok(());
        }
        let message = format!("expected `{word}`");
        match self.peek().cloned() {
            Some(token) => Err(self.error_at_with_expected(&token, &message, word)),
            None => Err(self.error_with_expected(&message, word)),
        }
    }

    fn expect_ident_spanned(&mut self) -> Result<(String, crate::Span), SyntaxError> {
        let start = self.current_position();
        let name = self.expect_ident()?;
        Ok((name, self.span_from(start, self.last_token_end())))
    }

    fn parse_global(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::Global);
        let mut names = Vec::new();
        names.push(self.expect_ident()?);
        loop {
            if self.consume(&Token::Comma) {
                names.push(self.expect_ident()?);
                continue;
            }
            if self.peek_token().is_some_and(Token::can_be_identifier) {
                names.push(self.expect_ident()?);
                continue;
            }
            break;
        }
        let end = self.last_token_end();
        Ok(Stmt::Global(names, self.span_from(start, end)))
    }

    fn parse_persistent(&mut self) -> Result<Stmt, SyntaxError> {
        let start = self.tokens[self.pos].position;
        self.consume(&Token::Persistent);
        let mut names = Vec::new();
        names.push(self.expect_ident()?);
        loop {
            if self.consume(&Token::Comma) {
                names.push(self.expect_ident()?);
                continue;
            }
            if self.peek_token().is_some_and(Token::can_be_identifier) {
                names.push(self.expect_ident()?);
                continue;
            }
            break;
        }
        let end = self.last_token_end();
        Ok(Stmt::Persistent(names, self.span_from(start, end)))
    }

    pub(super) fn expect_ident(&mut self) -> Result<String, SyntaxError> {
        match self.next() {
            Some(TokenInfo { token, lexeme, .. }) if token.can_be_identifier() => Ok(lexeme),
            Some(token) => {
                Err(self.error_at_with_expected(&token, "expected identifier", "identifier"))
            }
            None => Err(self.error_with_expected("expected identifier", "identifier")),
        }
    }

    pub(super) fn expect_ident_syntax(&mut self) -> Result<String, SyntaxError> {
        self.expect_ident()
    }

    // Output lists in signatures and assignments accept whitespace, but
    // adjacent targets like x(i)y still require a separator.
    pub(super) fn consume_output_separator(&mut self) -> bool {
        self.consume(&Token::Comma)
            || (self
                .peek_token()
                .is_some_and(|t| t.can_be_identifier() || *t == Token::Tilde)
                && !self.tokens_adjacent(self.pos - 1, self.pos))
    }

    pub(super) fn expect_ident_or_tilde(&mut self) -> Result<String, SyntaxError> {
        match self.next() {
            Some(TokenInfo { token, lexeme, .. }) if token.can_be_identifier() => Ok(lexeme),
            Some(TokenInfo {
                token: Token::Tilde,
                ..
            }) => Ok("~".to_string()),
            Some(token) => Err(self.error_at_with_expected(
                &token,
                "expected identifier or '~'",
                "identifier or '~'",
            )),
            None => {
                Err(self.error_with_expected("expected identifier or '~'", "identifier or '~'"))
            }
        }
    }
}

/// A double-quoted string's text: quotes removed, `""` read as `"`.
fn unquote(lexeme: &str) -> String {
    let inner = lexeme
        .strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .unwrap_or(lexeme);
    inner.replace("\"\"", "\"")
}
