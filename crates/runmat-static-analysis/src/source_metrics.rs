//! Source structure and decision counts before lowering rewrites control flow.
use runmat_parser::{
    BinOp, ClassMember, Expr, LValue, MultiAssignTarget, Program, Span, SpmdHeader, Stmt,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecisionCounts {
    pub mccabe: usize,
    pub modified: usize,
}

impl DecisionCounts {
    const BASE: Self = Self {
        mccabe: 1,
        modified: 1,
    };

    fn branch(&mut self) {
        self.mccabe += 1;
        self.modified += 1;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodyKind<'source> {
    Script,
    Function(&'source str),
    Anonymous,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeclaredArity {
    pub inputs: usize,
    pub outputs: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyComplexity<'source> {
    pub kind: BodyKind<'source>,
    pub span: Span,
    pub counts: DecisionCounts,
    /// Named MATLAB functions declare input/output slots. Script and
    /// anonymous bodies have no declaration governed by the arity checks.
    pub declared_arity: Option<DeclaredArity>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlNesting {
    pub span: Span,
    /// An outermost control statement has depth one.
    pub depth: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsuppressedAssignment {
    pub end: usize,
    pub in_function: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceDeclaration {
    Global,
    Persistent,
}

#[derive(Default)]
pub(crate) struct Measurements<'source> {
    pub bodies: Vec<BodyComplexity<'source>>,
    pub controls: Vec<ControlNesting>,
    pub unsuppressed_assignments: Vec<UnsuppressedAssignment>,
    pub workspace_declarations: Vec<(WorkspaceDeclaration, Span)>,
    in_function: bool,
}

/// Measure each executable source body in source order. Deferred function and
/// anonymous bodies contribute to their own complexity, not to their callers.
/// Use the frontend's parsed program so strings and comments cannot add branches.
pub(crate) fn measure(program: &Program) -> Measurements<'_> {
    let mut result = Measurements::default();
    let mut counts = DecisionCounts::BASE;
    let mut script = None;
    for stmt in &program.body {
        if !matches!(stmt, Stmt::Function { .. } | Stmt::ClassDef { .. }) {
            let span = stmt.span();
            script = Some(match script {
                Some(Span { start, .. }) => Span {
                    start,
                    end: span.end,
                },
                None => span,
            });
        }
        statement(stmt, &mut counts, 0, &mut result);
    }
    if let Some(span) = script {
        result.bodies.push(BodyComplexity {
            kind: BodyKind::Script,
            span,
            counts,
            declared_arity: None,
        });
    }
    result.bodies.sort_by_key(|body| body.span.start);
    result
}

fn statements<'source>(
    block: &'source [Stmt],
    counts: &mut DecisionCounts,
    enclosing_controls: usize,
    result: &mut Measurements<'source>,
) {
    for stmt in block {
        statement(stmt, counts, enclosing_controls, result);
    }
}

fn callable_statements<'source>(
    block: &'source [Stmt],
    counts: &mut DecisionCounts,
    result: &mut Measurements<'source>,
) {
    let previous = std::mem::replace(&mut result.in_function, true);
    statements(block, counts, 0, result);
    result.in_function = previous;
}

fn statement<'source>(
    stmt: &'source Stmt,
    counts: &mut DecisionCounts,
    enclosing_controls: usize,
    result: &mut Measurements<'source>,
) {
    if let Stmt::Assign(_, _, false, span)
    | Stmt::AssignLValue(_, _, false, span)
    | Stmt::MultiAssign(_, _, false, span) = stmt
    {
        result
            .unsuppressed_assignments
            .push(UnsuppressedAssignment {
                end: span.end,
                in_function: result.in_function,
            });
    }
    let depth = if matches!(
        stmt,
        Stmt::If { .. }
            | Stmt::While { .. }
            | Stmt::For { .. }
            | Stmt::ParFor { .. }
            | Stmt::Switch { .. }
            | Stmt::TryCatch { .. }
    ) {
        let depth = enclosing_controls + 1;
        result.controls.push(ControlNesting {
            span: stmt.span(),
            depth,
        });
        depth
    } else {
        enclosing_controls
    };
    // Only statements nest control scopes. Expressions may add decisions or
    // introduce a separate anonymous body, but neither affects this depth.
    let bodies = &mut result.bodies;
    match stmt {
        Stmt::ExprStmt(expr, ..) | Stmt::Assign(_, expr, ..) => {
            expression(expr, false, counts, bodies);
        }
        Stmt::AssignLValue(target, expr, ..) => {
            lvalue(target, counts, bodies);
            expression(expr, false, counts, bodies);
        }
        Stmt::MultiAssign(targets, expr, ..) => {
            for target in targets {
                if let MultiAssignTarget::LValue(target) = target {
                    lvalue(target, counts, bodies);
                }
            }
            expression(expr, false, counts, bodies);
        }
        Stmt::If {
            cond,
            then_body,
            elseif_blocks,
            else_body,
            ..
        } => {
            counts.branch();
            expression(cond, true, counts, bodies);
            statements(then_body, counts, depth, result);
            for (cond, block) in elseif_blocks {
                counts.branch();
                expression(cond, true, counts, &mut result.bodies);
                statements(block, counts, depth, result);
            }
            if let Some(block) = else_body {
                statements(block, counts, depth, result);
            }
        }
        Stmt::While { cond, body, .. } => {
            counts.branch();
            expression(cond, true, counts, bodies);
            statements(body, counts, depth, result);
        }
        Stmt::For { expr, body, .. } | Stmt::ParFor { expr, body, .. } => {
            counts.branch();
            expression(expr, false, counts, bodies);
            if let Stmt::ParFor {
                maximum_workers: Some(maximum),
                ..
            } = stmt
            {
                expression(maximum, false, counts, bodies);
            }
            statements(body, counts, depth, result);
        }
        Stmt::Spmd { header, body, .. } => {
            let args: &[&Expr] = match header {
                SpmdHeader::Default => &[],
                SpmdHeader::One(a) => &[a],
                SpmdHeader::Two(a, b) => &[a, b],
                SpmdHeader::Three(a, b, c) => &[a, b, c],
            };
            for arg in args {
                expression(arg, false, counts, bodies);
            }
            statements(body, counts, depth, result);
        }
        Stmt::Switch {
            expr,
            cases,
            otherwise,
            ..
        } => {
            counts.mccabe += cases.len();
            counts.modified += 1;
            expression(expr, false, counts, bodies);
            for (value, block) in cases {
                expression(value, false, counts, &mut result.bodies);
                statements(block, counts, depth, result);
            }
            if let Some(block) = otherwise {
                statements(block, counts, depth, result);
            }
        }
        Stmt::TryCatch {
            try_body,
            catch_body,
            ..
        } => {
            counts.branch();
            statements(try_body, counts, depth, result);
            statements(catch_body, counts, depth, result);
        }
        Stmt::Function {
            name,
            inputs,
            outputs,
            body,
            span,
            ..
        } => {
            let mut counts = DecisionCounts::BASE;
            for argument in inputs.named_argument_validations() {
                if let Some(default) = &argument.default_value {
                    expression(default, false, &mut counts, bodies);
                }
                for validator in &argument.validators {
                    for arg in &validator.args {
                        expression(arg, false, &mut counts, bodies);
                    }
                }
            }
            callable_statements(body, &mut counts, result);
            result.bodies.push(BodyComplexity {
                kind: BodyKind::Function(name),
                span: *span,
                counts,
                declared_arity: Some(DeclaredArity {
                    inputs: inputs.signature.len(),
                    outputs: outputs.len(),
                }),
            });
        }
        Stmt::ClassDef { members, .. } => {
            for member in members {
                match member {
                    ClassMember::Methods { body, .. } => {
                        let mut counts = DecisionCounts::BASE;
                        callable_statements(body, &mut counts, result);
                    }
                    ClassMember::Properties { names, .. } => {
                        for default in names
                            .iter()
                            .filter_map(|property| property.default.as_ref())
                        {
                            let mut counts = DecisionCounts::BASE;
                            expression(default, false, &mut counts, &mut result.bodies);
                        }
                    }
                    ClassMember::Events { .. }
                    | ClassMember::Enumeration { .. }
                    | ClassMember::Arguments { .. } => {}
                }
            }
        }
        Stmt::Global(_, span) => result
            .workspace_declarations
            .push((WorkspaceDeclaration::Global, *span)),
        Stmt::Persistent(_, span) => result
            .workspace_declarations
            .push((WorkspaceDeclaration::Persistent, *span)),
        Stmt::Break(_)
        | Stmt::Continue(_)
        | Stmt::Return(_)
        | Stmt::Import { .. }
        | Stmt::ImportFrom { .. } => {}
    }
}

fn lvalue<'source>(
    target: &'source LValue,
    counts: &mut DecisionCounts,
    bodies: &mut Vec<BodyComplexity<'source>>,
) {
    match target {
        LValue::Var(_) => {}
        LValue::Member(base, _) => expression(base, false, counts, bodies),
        LValue::MemberDynamic(base, field) => {
            expression(base, false, counts, bodies);
            expression(field, false, counts, bodies);
        }
        LValue::Index(base, args) | LValue::IndexCell(base, args) => {
            expression(base, false, counts, bodies);
            for arg in args {
                expression(arg, false, counts, bodies);
            }
        }
    }
}

fn expression<'source>(
    expr: &'source Expr,
    condition: bool,
    counts: &mut DecisionCounts,
    bodies: &mut Vec<BodyComplexity<'source>>,
) {
    let mut visit = |expr: &'source Expr| expression(expr, condition, counts, bodies);
    match expr {
        Expr::Binary(left, op, right, _) => {
            let decision = matches!(op, BinOp::AndAnd | BinOp::OrOr)
                || (condition && matches!(op, BinOp::BitAnd | BinOp::BitOr));
            if decision {
                counts.branch();
            }
            expression(left, condition, counts, bodies);
            expression(right, condition, counts, bodies);
        }
        Expr::Unary(_, expr, _) | Expr::NameValueArg(_, expr, _) | Expr::Member(expr, ..) => {
            visit(expr)
        }
        Expr::Tensor(rows, _) | Expr::Cell(rows, _) => rows.iter().flatten().for_each(visit),
        Expr::StructLiteral(fields, _) | Expr::ObjectLiteral(_, fields, _) => {
            for (_, value) in fields {
                visit(value);
            }
        }
        Expr::Index(base, args, _)
        | Expr::IndexCell(base, args, _)
        | Expr::DottedInvoke(base, _, args, _)
        | Expr::MethodCall(base, _, args, _) => {
            visit(base);
            args.iter().for_each(visit);
        }
        Expr::FuncCall(_, args, _)
        | Expr::CommandCall(_, args, _)
        | Expr::SuperMethodCall { args, .. }
        | Expr::SuperConstructorCall { args, .. } => {
            args.iter().for_each(visit);
        }
        Expr::Range(first, step, last, _) => {
            visit(first);
            if let Some(step) = step {
                visit(step);
            }
            visit(last);
        }
        Expr::MemberDynamic(base, field, _) => {
            visit(base);
            visit(field);
        }
        Expr::AnonFunc { body, span, .. } => {
            let mut counts = DecisionCounts::BASE;
            expression(body, false, &mut counts, bodies);
            bodies.push(BodyComplexity {
                kind: BodyKind::Anonymous,
                span: *span,
                counts,
                declared_arity: None,
            });
        }
        Expr::Number(..)
        | Expr::ImaginaryNumber(..)
        | Expr::IntegerLiteral(..)
        | Expr::String(..)
        | Expr::Ident(..)
        | Expr::EndKeyword(_)
        | Expr::Colon(_)
        | Expr::FuncHandle(..)
        | Expr::MetaClass(..) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complexity_counts_switch_cases_and_keeps_callable_bodies_separate() {
        let source = r#"x = true && false;
f = @(a) a && a;
function out = compute(x)
    out = x & x;
    if x & x
        out = x;
    elseif x || x
        out = 0;
    end
    switch x
        case 1
            out = 1;
        case 2
            out = 2;
        case 3
            out = 3;
        otherwise
            out = 4;
    end
    function y = nested(y)
        try
            while y
                break;
            end
        catch
            y = 0;
        end
    end
end
"#;
        let program = runmat_parser::parse(source).unwrap();
        let observed = measure(&program);
        assert_eq!(
            observed
                .controls
                .iter()
                .map(|site| site.depth)
                .collect::<Vec<_>>(),
            [1, 1, 1, 2]
        );
        let inner = observed.controls[3].span;
        assert!(source[inner.start..inner.end].starts_with("while"));
        let results = observed.bodies;
        let scores: Vec<_> = results
            .iter()
            .map(|result| (result.kind, result.counts.mccabe, result.counts.modified))
            .collect();
        assert_eq!(
            scores,
            [
                (BodyKind::Script, 2, 2),
                (BodyKind::Anonymous, 2, 2),
                (BodyKind::Function("compute"), 8, 6),
                (BodyKind::Function("nested"), 3, 3),
            ]
        );
        assert!(source[results[1].span.start..results[1].span.end].starts_with("@(a)"));
        assert_eq!(
            results
                .iter()
                .map(|result| result.declared_arity)
                .collect::<Vec<_>>(),
            [
                None,
                None,
                Some(DeclaredArity {
                    inputs: 1,
                    outputs: 1
                }),
                Some(DeclaredArity {
                    inputs: 1,
                    outputs: 1
                })
            ]
        );
    }
}
