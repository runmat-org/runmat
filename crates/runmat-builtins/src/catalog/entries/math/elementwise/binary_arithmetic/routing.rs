use super::{inference, ldivide, minus, plus, power, rdivide, times};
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
