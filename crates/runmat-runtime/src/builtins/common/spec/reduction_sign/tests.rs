use super::*;
use crate::builtins::common::spec::PreparedFusionReduction;
use crate::value_fact::value_fact;
use runmat_value::Value;

struct OpaqueReduction;
impl PreparedFusionReduction for OpaqueReduction {
    fn resolve(
        &self,
        _input: &ValueFact,
    ) -> crate::BuiltinResult<Option<super::super::FusionReductionContract>> {
        Ok(None)
    }
}

#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn unspecified_reduction_cannot_certify_dense_from_sign() {
    let fact = value_fact(&Value::Num(1.0));
    assert_eq!(
        OpaqueReduction.nonnegative_output_storage(&fact, &fact, &[]),
        None
    );
}
