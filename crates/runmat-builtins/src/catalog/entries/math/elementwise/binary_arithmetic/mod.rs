mod contract;
mod documentation;
mod inference;
mod ldivide;
mod minus;
mod plus;
mod power;
mod rdivide;
mod times;
mod unary;

use crate::{BinaryArithmeticInferenceRule, BuiltinCatalogEntry};
use runmat_types::{CallInference, CallRequest};

pub(in crate::catalog) fn infer_binary_arithmetic(
    rule: BinaryArithmeticInferenceRule,
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> CallInference {
    if matches!(rule, BinaryArithmeticInferenceRule::Add) {
        if let Some(inferred) = plus::infer_text(request, entry) {
            return inferred;
        }
    }
    inference::infer(policy_for_rule(rule), request, entry)
}

pub(in crate::catalog) fn infer_binary_arithmetic_fusion_fact(
    rule: BinaryArithmeticInferenceRule,
    request: &CallRequest,
) -> Result<runmat_types::ValueFact, Vec<runmat_types::InferenceDiagnostic>> {
    inference::infer_fusion_fact(policy_for_rule(rule), request)
}

fn policy_for_rule(
    rule: BinaryArithmeticInferenceRule,
) -> inference::BinaryArithmeticInferencePolicy {
    match rule {
        BinaryArithmeticInferenceRule::Add => plus::INFERENCE_POLICY,
        BinaryArithmeticInferenceRule::Subtract => minus::INFERENCE_POLICY,
        BinaryArithmeticInferenceRule::Multiply => times::INFERENCE_POLICY,
        BinaryArithmeticInferenceRule::RightDivide => rdivide::INFERENCE_POLICY,
        BinaryArithmeticInferenceRule::LeftDivide => ldivide::INFERENCE_POLICY,
        BinaryArithmeticInferenceRule::Power => power::INFERENCE_POLICY,
    }
}

pub use ldivide::*;
pub use minus::*;
pub use plus::*;
pub use power::*;
pub use rdivide::*;
pub use times::*;
pub use unary::*;

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    ldivide::ldivide_entry(),
    minus::minus_entry(),
    power::power_entry(),
    plus::plus_entry(),
    rdivide::rdivide_entry(),
    times::times_entry(),
    &unary::UPLUS_CATALOG_ENTRY,
    &unary::UMINUS_CATALOG_ENTRY,
    &unary::DURATION_UPLUS_CATALOG_ENTRY,
    &unary::DURATION_UMINUS_CATALOG_ENTRY,
    &unary::CALENDAR_DURATION_UPLUS_CATALOG_ENTRY,
    &unary::CALENDAR_DURATION_UMINUS_CATALOG_ENTRY,
    &unary::TABLE_UPLUS_CATALOG_ENTRY,
    &unary::TABLE_UMINUS_CATALOG_ENTRY,
    &unary::TIMETABLE_UPLUS_CATALOG_ENTRY,
    &unary::TIMETABLE_UMINUS_CATALOG_ENTRY,
];
