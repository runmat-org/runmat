//! Flat preorder parse tree for the `mtree` builtin, built from RunMat's own
//! parser and lexer. Node kinds `FUNCTION`, `CLASSDEF`, `EXPR`, `ID` and
//! `ANONID` follow public usage of `mtree`; every other kind name is RunMat's.
use runmat_lexer::{tokenize_detailed, Token};
use runmat_parser::{
    parse_with_options, BinOp, ClassMember, CompatMode, Expr, LValue, MultiAssignTarget,
    ParserOptions, SpmdHeader, Stmt, UnOp,
};
use runmat_runtime::context::ParseTreeNode;

/// Parse MATLAB text. A syntax error yields one `ERR` node carrying the
/// parser message at the error position.
pub(crate) fn parse_tree(source: &str) -> Vec<ParseTreeNode> {
    let text = SourceText::new(source);
    match parse_with_options(source, ParserOptions::new(CompatMode::Matlab)) {
        Ok(program) => {
            let mut builder = Builder {
                text: &text,
                identifiers: tokenize_detailed(source)
                    .into_iter()
                    .filter(|token| matches!(token.token, Token::Ident))
                    .map(|token| (token.start, token.lexeme))
                    .collect(),
                nodes: Vec::new(),
                anonymous_scopes: Vec::new(),
            };
            for statement in &program.body {
                builder.statement(statement, None);
            }
            builder.nodes
        }
        Err(error) => {
            let start = error.position.min(source.len());
            vec![ParseTreeNode {
                kind: "ERR".into(),
                text: error.message,
                position: text.position(start),
                line: text.line(start),
                last_line: text.line(start),
                parent: None,
            }]
        }
    }
}

struct SourceText<'a> {
    source: &'a str,
    line_starts: Vec<usize>,
}

impl<'a> SourceText<'a> {
    fn new(source: &'a str) -> Self {
        let mut line_starts = vec![0];
        line_starts.extend(source.match_indices('\n').map(|(index, _)| index + 1));
        Self {
            source,
            line_starts,
        }
    }

    fn clamp(&self, offset: usize) -> usize {
        let mut offset = offset.min(self.source.len());
        while !self.source.is_char_boundary(offset) {
            offset -= 1;
        }
        offset
    }

    /// 1-based character offset of a byte offset.
    fn position(&self, offset: usize) -> usize {
        self.source[..self.clamp(offset)].chars().count() + 1
    }

    fn line(&self, offset: usize) -> usize {
        let offset = self.clamp(offset);
        self.line_starts.partition_point(|&start| start <= offset)
    }

    /// Line of the last non-whitespace character before `end`.
    fn last_line(&self, start: usize, end: usize) -> usize {
        let start = self.clamp(start);
        let end = self.clamp(end).max(start);
        let trimmed = self.source[start..end].trim_end();
        if trimmed.is_empty() {
            return self.line(start);
        }
        self.line(start + trimmed.len() - 1)
    }

    fn slice(&self, start: usize, end: usize) -> &str {
        let start = self.clamp(start);
        &self.source[start..self.clamp(end).max(start)]
    }
}

struct Builder<'a> {
    text: &'a SourceText<'a>,
    /// Identifier tokens as (byte offset, text), in source order.
    identifiers: Vec<(usize, String)>,
    nodes: Vec<ParseTreeNode>,
    anonymous_scopes: Vec<Vec<String>>,
}

impl Builder<'_> {
    fn push(
        &mut self,
        kind: &str,
        text: String,
        start: usize,
        end: usize,
        parent: Option<usize>,
    ) -> usize {
        let index = self.nodes.len();
        self.nodes.push(ParseTreeNode {
            kind: kind.into(),
            text,
            position: self.text.position(start),
            line: self.text.line(start),
            last_line: self.text.last_line(start, end),
            parent,
        });
        index
    }

    /// Byte offset of the first identifier token `name` in `[from, to)`.
    fn find_identifier(&self, name: &str, from: usize, to: usize) -> Option<usize> {
        let first = self.identifiers.partition_point(|(start, _)| *start < from);
        self.identifiers[first..]
            .iter()
            .take_while(|(start, _)| *start < to)
            .find(|(_, text)| text == name)
            .map(|(start, _)| *start)
    }

    /// A name without its own span: locate its token after `from`, or fall
    /// back to `from` when the token is not an identifier (such as `~`).
    fn name(
        &mut self,
        kind: &str,
        name: &str,
        from: usize,
        to: usize,
        parent: Option<usize>,
    ) -> usize {
        let start = self.find_identifier(name, from, to).unwrap_or(from);
        let end = if self.text.slice(start, start + name.len()) == name {
            start + name.len()
        } else {
            start
        };
        let kind = if name == "~" { "NOT" } else { kind };
        self.push(kind, name.into(), start, end, parent)
    }

    fn statements(&mut self, body: &[Stmt], parent: Option<usize>) {
        for statement in body {
            self.statement(statement, parent);
        }
    }

    fn statement(&mut self, statement: &Stmt, parent: Option<usize>) {
        let span = statement.span();
        let (start, end) = (span.start, span.end);
        match statement {
            Stmt::ExprStmt(expr, _, _) => {
                let node = self.push("EXPR", String::new(), start, end, parent);
                self.expr(expr, Some(node));
            }
            Stmt::Assign(name, expr, _, _) => {
                let node = self.push("EXPR", String::new(), start, end, parent);
                let equals = self.push("EQUALS", String::new(), start, end, Some(node));
                self.name("ID", name, start, end, Some(equals));
                self.expr(expr, Some(equals));
            }
            Stmt::MultiAssign(targets, expr, _, _) => {
                let node = self.push("EXPR", String::new(), start, end, parent);
                let equals = self.push("EQUALS", String::new(), start, end, Some(node));
                let rhs = expr.span().start;
                let outputs = self.push("LB", String::new(), start, rhs, Some(equals));
                let mut cursor = start;
                for target in targets {
                    match target {
                        MultiAssignTarget::Discard => {
                            let at = self
                                .text
                                .slice(cursor, rhs)
                                .find('~')
                                .map_or(cursor, |i| cursor + i);
                            self.push("NOT", "~".into(), at, at + 1, Some(outputs));
                            cursor = at + 1;
                        }
                        MultiAssignTarget::LValue(lvalue) => {
                            cursor = self.lvalue(lvalue, cursor, rhs, Some(outputs));
                        }
                    }
                }
                self.expr(expr, Some(equals));
            }
            Stmt::AssignLValue(lvalue, expr, _, _) => {
                let node = self.push("EXPR", String::new(), start, end, parent);
                let equals = self.push("EQUALS", String::new(), start, end, Some(node));
                self.lvalue(lvalue, start, expr.span().start, Some(equals));
                self.expr(expr, Some(equals));
            }
            Stmt::If {
                cond,
                then_body,
                elseif_blocks,
                else_body,
                ..
            } => {
                let node = self.push("IF", String::new(), start, end, parent);
                self.expr(cond, Some(node));
                self.statements(then_body, Some(node));
                for (cond, body) in elseif_blocks {
                    let block =
                        self.push("ELSEIF", String::new(), cond.span().start, end, Some(node));
                    self.expr(cond, Some(block));
                    self.statements(body, Some(block));
                }
                if let Some(body) = else_body {
                    let at = body.first().map_or(end, |s| s.span().start);
                    let block = self.push("ELSE", String::new(), at, end, Some(node));
                    self.statements(body, Some(block));
                }
            }
            Stmt::While { cond, body, .. } => {
                let node = self.push("WHILE", String::new(), start, end, parent);
                self.expr(cond, Some(node));
                self.statements(body, Some(node));
            }
            Stmt::For {
                var, expr, body, ..
            }
            | Stmt::ParFor {
                var, expr, body, ..
            } => {
                let kind = if matches!(statement, Stmt::For { .. }) {
                    "FOR"
                } else {
                    "PARFOR"
                };
                let node = self.push(kind, String::new(), start, end, parent);
                self.name("ID", var, start, end, Some(node));
                self.expr(expr, Some(node));
                if let Stmt::ParFor {
                    maximum_workers: Some(workers),
                    ..
                } = statement
                {
                    self.expr(workers, Some(node));
                }
                self.statements(body, Some(node));
            }
            Stmt::Spmd { header, body, .. } => {
                let node = self.push("SPMD", String::new(), start, end, parent);
                match header {
                    SpmdHeader::Default => {}
                    SpmdHeader::One(a) => self.expr(a, Some(node)),
                    SpmdHeader::Two(a, b) => {
                        self.expr(a, Some(node));
                        self.expr(b, Some(node));
                    }
                    SpmdHeader::Three(a, b, c) => {
                        self.expr(a, Some(node));
                        self.expr(b, Some(node));
                        self.expr(c, Some(node));
                    }
                }
                self.statements(body, Some(node));
            }
            Stmt::Switch {
                expr,
                cases,
                otherwise,
                ..
            } => {
                let node = self.push("SWITCH", String::new(), start, end, parent);
                self.expr(expr, Some(node));
                for (label, body) in cases {
                    let case =
                        self.push("CASE", String::new(), label.span().start, end, Some(node));
                    self.expr(label, Some(case));
                    self.statements(body, Some(case));
                }
                if let Some(body) = otherwise {
                    let at = body.first().map_or(end, |s| s.span().start);
                    let block = self.push("OTHERWISE", String::new(), at, end, Some(node));
                    self.statements(body, Some(block));
                }
            }
            Stmt::TryCatch {
                try_body,
                catch_var,
                catch_body,
                ..
            } => {
                let node = self.push("TRY", String::new(), start, end, parent);
                self.statements(try_body, Some(node));
                let at = try_body.last().map_or(start, |s| s.span().end);
                let block = self.push("CATCH", String::new(), at, end, Some(node));
                if let Some(var) = catch_var {
                    self.name("ID", var, at, end, Some(block));
                }
                self.statements(catch_body, Some(block));
            }
            Stmt::Global(names, _) | Stmt::Persistent(names, _) => {
                let kind = if matches!(statement, Stmt::Global(..)) {
                    "GLOBAL"
                } else {
                    "PERSISTENT"
                };
                let node = self.push(kind, String::new(), start, end, parent);
                let mut cursor = start;
                for name in names {
                    let child = self.name("ID", name, cursor, end, Some(node));
                    cursor = self.text_end(child);
                }
            }
            Stmt::Break(_) => {
                self.push("BREAK", String::new(), start, end, parent);
            }
            Stmt::Continue(_) => {
                self.push("CONTINUE", String::new(), start, end, parent);
            }
            Stmt::Return(_) => {
                self.push("RETURN", String::new(), start, end, parent);
            }
            Stmt::Function {
                name,
                inputs,
                outputs,
                body,
                ..
            } => {
                let node = self.push("FUNCTION", String::new(), start, end, parent);
                let header_end = body.first().map_or(end, |s| s.span().start);
                let mut cursor = start;
                for output in outputs {
                    let child = self.name("ID", output, cursor, header_end, Some(node));
                    cursor = self.text_end(child);
                }
                let child = self.name("ID", name, cursor, header_end, Some(node));
                cursor = self.text_end(child);
                for input in &inputs.signature {
                    match input {
                        runmat_parser::FunctionInputDeclaration::Ignored(span) => {
                            self.push("NOT", "~".into(), span.start, span.end, Some(node));
                            cursor = span.end;
                        }
                        runmat_parser::FunctionInputDeclaration::Named { name: param, .. } => {
                            let child = self.name("ID", param, cursor, header_end, Some(node));
                            cursor = self.text_end(child);
                        }
                    }
                }
                self.statements(body, Some(node));
            }
            Stmt::Import { path, .. } => {
                let node = self.push("IMPORT", String::new(), start, end, parent);
                let mut cursor = start;
                for part in path {
                    let child = self.name("ID", part, cursor, end, Some(node));
                    cursor = self.text_end(child);
                }
            }
            Stmt::ImportFrom { .. } => {
                // A design-file import has no MATLAB parse-tree children.
                self.push("IMPORT", String::new(), start, end, parent);
            }
            Stmt::ClassDef {
                name,
                super_class,
                direct_superclasses,
                members,
                ..
            } => {
                let node = self.push("CLASSDEF", String::new(), start, end, parent);
                let header_end = members.first().map_or(end, class_member_start);
                let child = self.name("ID", name, start, header_end, Some(node));
                let mut cursor = self.text_end(child);
                let parents = match direct_superclasses {
                    Some(syntax) => syntax.names.clone(),
                    None => super_class.iter().cloned().collect(),
                };
                for parent_name in parents {
                    for part in parent_name.split('.') {
                        let child = self.name("ID", part, cursor, header_end, Some(node));
                        cursor = self.text_end(child);
                    }
                }
                for member in members {
                    self.class_member(member, Some(node));
                }
            }
        }
    }

    fn class_member(&mut self, member: &ClassMember, parent: Option<usize>) {
        match member {
            ClassMember::Properties { names, span, .. } => {
                let node = self.push("PROPERTIES", String::new(), span.start, span.end, parent);
                for property in names {
                    self.name(
                        "ID",
                        &property.name,
                        property.span.start,
                        property.span.end,
                        Some(node),
                    );
                    if let Some(default) = &property.default {
                        self.expr(default, Some(node));
                    }
                }
            }
            ClassMember::Methods { body, span, .. } => {
                let node = self.push("METHODS", String::new(), span.start, span.end, parent);
                self.statements(body, Some(node));
            }
            ClassMember::Events { names, span, .. }
            | ClassMember::Enumeration { names, span, .. }
            | ClassMember::Arguments { names, span, .. } => {
                let kind = match member {
                    ClassMember::Events { .. } => "EVENTS",
                    ClassMember::Enumeration { .. } => "ENUMERATION",
                    _ => "ARGUMENTS",
                };
                let node = self.push(kind, String::new(), span.start, span.end, parent);
                for declared in names {
                    self.name(
                        "ID",
                        &declared.name,
                        declared.span.start,
                        declared.span.end,
                        Some(node),
                    );
                }
            }
        }
    }

    /// Byte offset just after a pushed name node's text.
    fn text_end(&self, node: usize) -> usize {
        let node = &self.nodes[node];
        let start = self
            .text
            .source
            .char_indices()
            .nth(node.position - 1)
            .map_or(self.text.source.len(), |(offset, _)| offset);
        start + node.text.len()
    }

    /// Returns the byte offset after the target, for locating the next one.
    fn lvalue(&mut self, lvalue: &LValue, from: usize, to: usize, parent: Option<usize>) -> usize {
        match lvalue {
            LValue::Var(name) => {
                let child = self.name("ID", name, from, to, parent);
                self.text_end(child)
            }
            LValue::Member(base, field) => {
                let base_span = base.span();
                let node = self.push("DOT", String::new(), base_span.start, to, parent);
                self.expr(base, Some(node));
                let child = self.name("FIELD", field, base_span.end, to, Some(node));
                self.text_end(child)
            }
            LValue::MemberDynamic(base, field) => {
                let node = self.push(
                    "DYNFIELD",
                    String::new(),
                    base.span().start,
                    field.span().end,
                    parent,
                );
                self.expr(base, Some(node));
                self.expr(field, Some(node));
                field.span().end
            }
            LValue::Index(base, args) | LValue::IndexCell(base, args) => {
                let kind = if matches!(lvalue, LValue::Index(..)) {
                    "SUBSCR"
                } else {
                    "CELL"
                };
                let last = args.last().map_or(base.span().end, |arg| arg.span().end);
                let node = self.push(kind, String::new(), base.span().start, last, parent);
                self.expr(base, Some(node));
                for arg in args {
                    self.expr(arg, Some(node));
                }
                last
            }
        }
    }

    fn leaf(&mut self, kind: &str, start: usize, end: usize, parent: Option<usize>) -> usize {
        let text = self.text.slice(start, end).to_owned();
        self.push(kind, text, start, end, parent)
    }

    fn expr(&mut self, expr: &Expr, parent: Option<usize>) {
        let span = expr.span();
        let (start, end) = (span.start, span.end);
        match expr {
            Expr::Number(text, _) => {
                let integral = text.chars().all(|c| c.is_ascii_digit());
                self.leaf(if integral { "INT" } else { "DOUBLE" }, start, end, parent);
            }
            Expr::ImaginaryNumber(_, _) => {
                self.leaf("DOUBLE", start, end, parent);
            }
            Expr::IntegerLiteral(_, _) => {
                self.leaf("INT", start, end, parent);
            }
            Expr::String(_, _) => {
                let kind = if self.text.slice(start, end).starts_with('"') {
                    "STRING"
                } else {
                    "CHARVECTOR"
                };
                self.leaf(kind, start, end, parent);
            }
            Expr::Ident(name, _) => {
                let kind = if self
                    .anonymous_scopes
                    .iter()
                    .any(|scope| scope.contains(name))
                {
                    "ANONID"
                } else {
                    "ID"
                };
                self.push(kind, name.clone(), start, start + name.len(), parent);
            }
            Expr::EndKeyword(_) => {
                self.leaf("END", start, end, parent);
            }
            Expr::Colon(_) => {
                self.leaf("COLON", start, end, parent);
            }
            Expr::Unary(op, operand, _) => {
                let node = self.push(unary_kind(*op), String::new(), start, end, parent);
                self.expr(operand, Some(node));
            }
            Expr::Binary(lhs, op, rhs, _) => {
                let node = self.push(binary_kind(*op), String::new(), start, end, parent);
                self.expr(lhs, Some(node));
                self.expr(rhs, Some(node));
            }
            Expr::Tensor(rows, _) | Expr::Cell(rows, _) => {
                let kind = if matches!(expr, Expr::Tensor(..)) {
                    "LB"
                } else {
                    "LC"
                };
                let node = self.push(kind, String::new(), start, end, parent);
                for row in rows {
                    let row_start = row.first().map_or(start, |e| e.span().start);
                    let row_end = row.last().map_or(start, |e| e.span().end);
                    let row_node = self.push("ROW", String::new(), row_start, row_end, Some(node));
                    for element in row {
                        self.expr(element, Some(row_node));
                    }
                }
            }
            Expr::StructLiteral(fields, _) | Expr::ObjectLiteral(_, fields, _) => {
                let node = self.push("STRUCT", String::new(), start, end, parent);
                let mut cursor = start;
                for (name, value) in fields {
                    self.name("FIELD", name, cursor, value.span().start, Some(node));
                    self.expr(value, Some(node));
                    cursor = value.span().end;
                }
            }
            Expr::Index(base, args, _) | Expr::IndexCell(base, args, _) => {
                let kind = if matches!(expr, Expr::Index(..)) {
                    "SUBSCR"
                } else {
                    "CELL"
                };
                let node = self.push(kind, String::new(), start, end, parent);
                self.expr(base, Some(node));
                for arg in args {
                    self.expr(arg, Some(node));
                }
            }
            Expr::Range(first, step, last, _) => {
                let node = self.push("COLON", String::new(), start, end, parent);
                self.expr(first, Some(node));
                if let Some(step) = step {
                    self.expr(step, Some(node));
                }
                self.expr(last, Some(node));
            }
            Expr::NameValueArg(name, value, _) => {
                let node = self.push("NAMEVALUE", String::new(), start, end, parent);
                self.name("FIELD", name, start, value.span().start, Some(node));
                self.expr(value, Some(node));
            }
            Expr::FuncCall(name, args, _) | Expr::CommandCall(name, args, _) => {
                let kind = if matches!(expr, Expr::FuncCall(..)) {
                    "CALL"
                } else {
                    "DCALL"
                };
                let node = self.push(kind, String::new(), start, end, parent);
                self.name("ID", name, start, end, Some(node));
                for arg in args {
                    self.expr(arg, Some(node));
                }
            }
            Expr::SuperConstructorCall {
                super_class, args, ..
            }
            | Expr::SuperMethodCall {
                super_class, args, ..
            } => {
                let node = self.push("CALL", String::new(), start, end, parent);
                if let Expr::SuperMethodCall { method, .. } = expr {
                    self.name("ID", method, start, end, Some(node));
                }
                for part in super_class.split('.') {
                    self.name("ID", part, start, end, Some(node));
                }
                for arg in args {
                    self.expr(arg, Some(node));
                }
            }
            Expr::Member(base, field, _) => {
                let node = self.push("DOT", String::new(), start, end, parent);
                self.expr(base, Some(node));
                self.name("FIELD", field, base.span().end, end, Some(node));
            }
            Expr::MemberDynamic(base, field, _) => {
                let node = self.push("DYNFIELD", String::new(), start, end, parent);
                self.expr(base, Some(node));
                self.expr(field, Some(node));
            }
            Expr::DottedInvoke(base, field, args, _) | Expr::MethodCall(base, field, args, _) => {
                let node = self.push("SUBSCR", String::new(), start, end, parent);
                let after_base = base.span().end;
                let field_start = self
                    .find_identifier(field, after_base, end)
                    .unwrap_or(after_base);
                let dot = self.push(
                    "DOT",
                    String::new(),
                    start,
                    field_start + field.len(),
                    Some(node),
                );
                self.expr(base, Some(dot));
                self.name("FIELD", field, after_base, end, Some(dot));
                for arg in args {
                    self.expr(arg, Some(node));
                }
            }
            Expr::AnonFunc { params, body, .. } => {
                let node = self.push("ANON", String::new(), start, end, parent);
                let mut cursor = start;
                let body_start = body.span().start;
                for param in params {
                    let child = self.name("ANONID", param, cursor, body_start, Some(node));
                    cursor = self.text_end(child);
                }
                self.anonymous_scopes.push(params.clone());
                self.expr(body, Some(node));
                self.anonymous_scopes.pop();
            }
            Expr::FuncHandle(name, _) => {
                let node = self.push("AT", String::new(), start, end, parent);
                let mut cursor = start;
                for part in name.split('.') {
                    let child = self.name("ID", part, cursor, end, Some(node));
                    cursor = self.text_end(child);
                }
            }
            Expr::MetaClass(name, _) => {
                let node = self.push("QUEST", String::new(), start, end, parent);
                let mut cursor = start;
                for part in name.split('.') {
                    let child = self.name("ID", part, cursor, end, Some(node));
                    cursor = self.text_end(child);
                }
            }
        }
    }
}

fn class_member_start(member: &ClassMember) -> usize {
    match member {
        ClassMember::Properties { span, .. }
        | ClassMember::Methods { span, .. }
        | ClassMember::Events { span, .. }
        | ClassMember::Enumeration { span, .. }
        | ClassMember::Arguments { span, .. } => span.start,
    }
}

fn unary_kind(op: UnOp) -> &'static str {
    match op {
        UnOp::Plus => "UPLUS",
        UnOp::Minus => "UMINUS",
        UnOp::Transpose => "TRANS",
        UnOp::NonConjugateTranspose => "DOTTRANS",
        UnOp::Not => "NOT",
    }
}

fn binary_kind(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "PLUS",
        BinOp::Sub => "MINUS",
        BinOp::Mul => "MUL",
        BinOp::RightDiv => "DIV",
        BinOp::Pow => "EXP",
        BinOp::LeftDiv => "LDIV",
        BinOp::Colon => "COLON",
        BinOp::ElemMul => "DOTMUL",
        BinOp::ElemDiv => "DOTDIV",
        BinOp::ElemPow => "DOTEXP",
        BinOp::ElemLeftDiv => "DOTLDIV",
        BinOp::AndAnd => "ANDAND",
        BinOp::OrOr => "OROR",
        BinOp::BitAnd => "AND",
        BinOp::BitOr => "OR",
        BinOp::Equal => "EQ",
        BinOp::NotEqual => "NE",
        BinOp::Less => "LT",
        BinOp::LessEqual => "LE",
        BinOp::Greater => "GT",
        BinOp::GreaterEqual => "GE",
    }
}

#[cfg(test)]
mod tests {
    use super::parse_tree;

    fn kinds_of(tree: &[runmat_runtime::context::ParseTreeNode], kind: &str) -> Vec<usize> {
        (0..tree.len()).filter(|&i| tree[i].kind == kind).collect()
    }

    #[test]
    fn function_nodes_report_first_and_last_lines_including_nested_functions() {
        let flat = "function func1(x,y)\n \n disp(x) \n disp(y) \n \nend \n \nfunction func2(z) \n \n \nend \n \nfunction func3(z) \n \n disp(z) \n \nend ";
        let tree = parse_tree(flat);
        let functions = kinds_of(&tree, "FUNCTION");
        let lines: Vec<_> = functions
            .iter()
            .map(|&i| (tree[i].line, tree[i].last_line))
            .collect();
        assert_eq!(lines, vec![(1, 6), (8, 11), (13, 17)]);

        let nested = "function func1(x,y) \n \n disp(x) \n disp(y) \n \nend \n \nfunction func2(z) \n \n \n \n function func3(z)\n \n disp(z) \n \n end \n \nend \n \n ";
        let tree = parse_tree(nested);
        let functions = kinds_of(&tree, "FUNCTION");
        let lines: Vec<_> = functions
            .iter()
            .map(|&i| (tree[i].line, tree[i].last_line))
            .collect();
        assert_eq!(lines, vec![(1, 6), (8, 18), (12, 16)]);
        assert_eq!(tree[functions[2]].parent, Some(functions[1]));
    }

    #[test]
    fn anonymous_parameters_and_their_uses_are_anonid_with_character_positions() {
        let source = "f = @(x, yyz) strrep(x, 'x', yyz)";
        let tree = parse_tree(source);
        let anon: Vec<_> = tree
            .iter()
            .filter(|node| node.kind == "ANONID")
            .map(|node| (node.text.as_str(), node.position))
            .collect();
        assert_eq!(anon, vec![("x", 7), ("yyz", 10), ("x", 22), ("yyz", 30)]);
        let ids: Vec<_> = tree
            .iter()
            .filter(|node| node.kind == "ID")
            .map(|node| node.text.as_str())
            .collect();
        assert_eq!(ids, vec!["f", "strrep"]);
        assert_eq!(tree[0].kind, "EXPR");
    }

    #[test]
    fn first_node_kind_identifies_function_class_and_script_files() {
        assert_eq!(
            parse_tree("function y = f(x)\ny = x;\nend\n")[0].kind,
            "FUNCTION"
        );
        assert_eq!(parse_tree("classdef C\nend\n")[0].kind, "CLASSDEF");
        assert_eq!(parse_tree("% comment\nx = 1;\ndisp(x)\n")[0].kind, "EXPR");
        let error = parse_tree("x = (1 + \n");
        assert_eq!(error.len(), 1);
        assert_eq!(error[0].kind, "ERR");
    }

    #[test]
    fn positions_count_characters_and_comments_are_not_nodes() {
        let tree = parse_tree("% é comment\ny = 1;");
        let y = tree.iter().find(|node| node.kind == "ID").unwrap();
        assert_eq!((y.text.as_str(), y.position, y.line), ("y", 13, 2));
    }
}
