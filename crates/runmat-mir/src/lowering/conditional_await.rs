use runmat_hir::{ExprId, HirExpr, HirExprKind, HirStmt, HirStmtKind, OperatorKind};
use std::collections::HashSet;

use super::evaluation_order::{expression_children, statement_expressions};

pub(super) struct ConditionalAwaitGuard<'a> {
    pub expression: &'a HirExpr,
    pub left: &'a HirExpr,
    pub evaluate_when_true: bool,
    pub skipped_value: bool,
}

pub(super) fn conditional_await_guard<'a>(
    statement: &'a HirStmt,
    awaited: ExprId,
    ignored: &HashSet<ExprId>,
) -> Option<ConditionalAwaitGuard<'a>> {
    let condition = matches!(
        statement.kind,
        HirStmtKind::If { .. } | HirStmtKind::While { .. }
    );
    statement_expressions(statement)
        .into_iter()
        .find_map(|expression| guard_in(expression, awaited, ignored, condition))
}

pub(super) fn conditional_await_guard_in_expr<'a>(
    expression: &'a HirExpr,
    awaited: ExprId,
    ignored: &HashSet<ExprId>,
) -> Option<ConditionalAwaitGuard<'a>> {
    guard_in(expression, awaited, ignored, false)
}

fn guard_in<'a>(
    expression: &'a HirExpr,
    awaited: ExprId,
    ignored: &HashSet<ExprId>,
    condition: bool,
) -> Option<ConditionalAwaitGuard<'a>> {
    let mut logical = false;
    if let HirExprKind::Binary(left, operator, right) = &expression.kind {
        let when_true = match operator {
            OperatorKind::ShortCircuitAnd => Some(true),
            OperatorKind::ShortCircuitOr => Some(false),
            OperatorKind::ElementwiseAnd if condition => Some(true),
            OperatorKind::ElementwiseOr if condition => Some(false),
            _ => None,
        };
        logical = condition && when_true.is_some();
        if let Some(evaluate_when_true) = when_true {
            if contains(right, awaited) && !ignored.contains(&expression.id) {
                return Some(ConditionalAwaitGuard {
                    expression,
                    left,
                    evaluate_when_true,
                    skipped_value: !evaluate_when_true,
                });
            }
        }
    }
    expression_children(expression)
        .into_iter()
        .find_map(|child| guard_in(child, awaited, ignored, logical))
}

fn contains(expression: &HirExpr, sought: ExprId) -> bool {
    expression.id == sought
        || expression_children(expression)
            .into_iter()
            .any(|child| contains(child, sought))
}
