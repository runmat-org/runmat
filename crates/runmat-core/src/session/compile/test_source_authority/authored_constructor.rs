//! Preserve explicit sites and project provably ordered omitted superclass
//! calls for the selected frozen constructor.
//! The R2026a "Class Constructor Methods" rules require one unconditional,
//! direct call before instance use. Omitted calls supply no arguments. The
//! current projection supports first use at a provable statement boundary;
//! path-dependent access or dynamic workspace access needs a runtime guard.

use runmat_lexer::Token;
use runmat_parser::{ClassMember, Expr, LValue, Stmt};
use runmat_types::{ClassIdentity, Span};

use super::super::super::dynamic::superclass_initialization;

pub(super) fn prepare(
    class: &ClassIdentity,
    parent: &ClassIdentity,
    declaration: &mut Stmt,
    source: &str,
    parent_has_initializer: bool,
) -> Result<(), String> {
    let Stmt::ClassDef { members, .. } = declaration else {
        return Err("frozen initializer lost its class declaration".into());
    };
    let leaf = class.display_name().rsplit('.').next().expect("class leaf");
    let Some(Stmt::Function {
        body,
        outputs,
        span,
        ..
    }) = members
        .iter_mut()
        .filter_map(|member| match member {
            ClassMember::Methods { body, .. } => Some(body.iter_mut()),
            _ => None,
        })
        .flatten()
        .find(|method| matches!(method, Stmt::Function { name, .. } if name == leaf))
    else {
        return Err("frozen initializer lost its declared function body".into());
    };
    let output = outputs
        .first()
        .ok_or("frozen constructor has no instance output")?;

    let explicit = direct_site(body)?;
    if let Some(position) = explicit {
        let Stmt::Assign(
            target,
            Expr::SuperConstructorCall {
                super_class, args, ..
            },
            ..,
        ) = &body[position]
        else {
            unreachable!("validated superclass site")
        };
        if target != output || super_class.as_str() != parent.display_name() {
            return Err("superclass initialization must select the direct superclass and original instance output".into());
        }
        for statement in &body[..position] {
            let uses = lexical_uses(source, statement.span(), output)?;
            if uses.receiver || uses.ret || uses.workspace {
                return Err(
                    "a superclass constructor call must precede any instance use or return".into(),
                );
            }
        }
        for argument in args {
            let uses = lexical_uses(source, argument.span(), output)?;
            if uses.receiver || uses.workspace {
                return Err(
                    "a superclass constructor argument cannot use the uninitialized instance"
                        .into(),
                );
            }
        }
        if !parent_has_initializer && !args.is_empty() {
            return Err(
                "cannot pass arguments to a frozen superclass without an admitted initializer"
                    .into(),
            );
        }
        return Ok(());
    }
    if !parent_has_initializer {
        return Ok(());
    }
    // Preserve effects of receiver-free pre-initialization. A nested/conditional
    // first access needs a path-sensitive owner; moving it before the outer
    // statement could cause a constructor to run too early or on another path.
    let mut position = body.len();
    for (index, statement) in body.iter().enumerate() {
        let uses = lexical_uses(source, statement.span(), output)?;
        if matches!(statement, Stmt::Return(_)) {
            position = index;
            break;
        }
        if uses.ret || uses.workspace || (uses.receiver && !starts_with_instance(statement, output))
        {
            return Err("frozen implicit superclass initialization cannot yet prove first access on this constructor path".into());
        }
        if uses.receiver {
            position = index;
            break;
        }
    }
    let call_span = body.get(position).map_or(*span, Stmt::span);
    body.insert(
        position,
        superclass_initialization(class, parent, output, Vec::new(), call_span),
    );
    Ok(())
}

/// The parser represents superclass-constructor syntax as one assignment
/// statement. Descend only statement containers; a nested call is illegal.
fn direct_site<'a>(body: &'a [Stmt]) -> Result<Option<usize>, String> {
    let mut explicit = None;
    let mut pending: Vec<_> = body
        .iter()
        .enumerate()
        .map(|(i, stmt)| (Some(i), stmt))
        .collect();
    while let Some((position, stmt)) = pending.pop() {
        let mut nested = |body: &'a [Stmt]| pending.extend(body.iter().map(|stmt| (None, stmt)));
        match stmt {
            Stmt::Assign(_, Expr::SuperConstructorCall { .. }, ..) => {
                let position = position.ok_or("a superclass constructor call must be unconditional and outside nested functions")?;
                if explicit.replace(position).is_some() {
                    return Err("a superclass constructor may be called only once".into());
                }
            }
            Stmt::If {
                then_body,
                elseif_blocks,
                else_body,
                ..
            } => {
                nested(then_body);
                for (_, body) in elseif_blocks {
                    nested(body);
                }
                if let Some(body) = else_body {
                    nested(body);
                }
            }
            Stmt::Switch {
                cases, otherwise, ..
            } => {
                for (_, body) in cases {
                    nested(body);
                }
                if let Some(body) = otherwise {
                    nested(body);
                }
            }
            Stmt::TryCatch {
                try_body,
                catch_body,
                ..
            } => {
                nested(try_body);
                nested(catch_body);
            }
            Stmt::While { body, .. }
            | Stmt::For { body, .. }
            | Stmt::ParFor { body, .. }
            | Stmt::Spmd { body, .. }
            | Stmt::Function { body, .. } => nested(body),
            _ => {}
        }
    }
    Ok(explicit)
}

#[derive(Default)]
struct Uses {
    receiver: bool,
    ret: bool,
    workspace: bool,
}

fn lexical_uses(source: &str, span: Span, output: &str) -> Result<Uses, String> {
    let text = source
        .get(span.start..span.end)
        .ok_or("frozen constructor source span is invalid")?;
    let mut uses = Uses::default();
    for token in runmat_lexer::tokenize_detailed(text) {
        uses.ret |= token.token == Token::Return;
        if token.token.can_be_identifier() {
            uses.receiver |= token.lexeme == output;
            uses.workspace |= matches!(
                token.lexeme.as_str(),
                "eval" | "evalc" | "evalin" | "assignin" | "load" | "clear" | "run"
            );
        }
    }
    Ok(uses)
}

fn starts_with_instance(statement: &Stmt, output: &str) -> bool {
    match statement {
        Stmt::ExprStmt(value, ..) | Stmt::Assign(_, value, ..) => begins_instance(value, output),
        Stmt::If { cond, .. } => begins_instance(cond, output),
        Stmt::AssignLValue(LValue::Member(base, _), value, ..) => {
            begins_instance(value, output)
                || (matches!(base.as_ref(), Expr::Ident(name, _) if name == output)
                    && matches!(
                        value,
                        Expr::Number(..) | Expr::IntegerLiteral(..) | Expr::String(..)
                    ))
        }
        _ => false,
    }
}

fn begins_instance(expr: &Expr, output: &str) -> bool {
    match expr {
        Expr::Ident(name, _) => name == output,
        Expr::Unary(_, first, _)
        | Expr::Binary(first, ..)
        | Expr::Range(first, ..)
        | Expr::Member(first, ..)
        | Expr::MemberDynamic(first, ..)
        | Expr::Index(first, ..)
        | Expr::IndexCell(first, ..)
        | Expr::MethodCall(first, ..)
        | Expr::DottedInvoke(first, ..) => begins_instance(first, output),
        Expr::FuncCall(name, args, _) => {
            name == output
                || args
                    .first()
                    .is_some_and(|first| begins_instance(first, output))
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_authored_initializer_rejects_conditional_repeated_and_late_sites() {
        let class = ClassIdentity::new("Child").unwrap();
        let parent = ClassIdentity::new("Parent").unwrap();
        for (body, expected) in [
            ("if true\n obj@Parent();\n end", "unconditional"),
            ("obj@Parent();\n obj@Parent();", "only once"),
            ("obj.State = 1;\n obj@Parent();", "precede any instance use"),
            (
                "return\n obj@Parent();",
                "precede any instance use or return",
            ),
            ("obj@AnotherParent();", "direct superclass"),
        ] {
            let source = format!(
                "classdef Child < Parent\n methods\n function obj = Child()\n {body}\n end\n end\n end"
            );
            let mut program = runmat_parser::parse(&source).unwrap();
            let error = prepare(&class, &parent, &mut program.body[0], &source, true)
                .expect_err("illegal explicit initialization site");
            assert!(error.contains(expected), "{error}");
        }
    }
}
