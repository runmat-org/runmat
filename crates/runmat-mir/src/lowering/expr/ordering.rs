use crate::{MirOperand, MirPlace, MirRvalue, MirStmt, MirStmtKind};
use runmat_hir::Span;

use super::super::MirLoweringContext;

pub(super) fn is_bound_operand(ctx: &MirLoweringContext, operand: &MirOperand) -> bool {
    match operand {
        MirOperand::Local(local) => ctx.binding_for_local(*local).is_some(),
        MirOperand::FunctionHandle(runmat_hir::CallableIdentity::AnonymousFunction(_)) => true,
        _ => false,
    }
}

/// Local reads and closure captures occur when their enclosing rvalue
/// executes. Snapshot each at its source position if a later operand has
/// preparation statements which may run before the enclosing rvalue.
pub(super) fn capture_binding_before_later_preparation(
    ctx: &MirLoweringContext,
    operand: &mut MirOperand,
    span: Span,
    temps: &mut Vec<MirStmt>,
) {
    if !is_bound_operand(ctx, operand) {
        return;
    }
    let snapshot = ctx.fresh_temp(span);
    if matches!(operand, MirOperand::FunctionHandle(_)) {
        ctx.record_closure_snapshot(snapshot);
    }
    let original = std::mem::replace(operand, MirOperand::Local(snapshot));
    temps.push(MirStmt {
        kind: MirStmtKind::Assign {
            place: MirPlace::Local(snapshot),
            value: MirRvalue::Use(original),
        },
        span,
    });
}

pub(super) fn append_after_prior<'a>(
    ctx: &MirLoweringContext,
    prior: impl IntoIterator<Item = (&'a mut MirOperand, Span)>,
    mut preparation: Vec<MirStmt>,
    temps: &mut Vec<MirStmt>,
) {
    if preparation.is_empty() {
        return;
    }
    for (operand, span) in prior {
        capture_binding_before_later_preparation(ctx, operand, span, temps);
    }
    temps.append(&mut preparation);
}
