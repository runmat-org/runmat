use super::*;
use runmat_value::Tensor;
#[cfg_attr(not(target_arch = "wasm32"), test)]
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
fn scalar_class_and_original_ieee_bits_survive_capture() {
    for bits in [
        (-0.0_f64).to_bits(),
        1.0_f64.to_bits(),
        0x7ff8_0000_0000_1234,
    ] {
        let value = f64::from_bits(bits);
        assert_eq!(
            host_floating_scalar_literal(&Value::Num(value)),
            Some(ScalarLiteral::F64Bits(bits))
        );
        assert_eq!(
            host_floating_scalar_literal(&Value::Tensor(
                Tensor::new(vec![value], vec![1, 1, 1]).unwrap()
            )),
            Some(ScalarLiteral::F64Bits(bits))
        );
    }
    assert_eq!(
        host_floating_scalar_literal(&Value::Tensor(
            Tensor::from_f32(vec![-0.0], vec![1, 1]).unwrap()
        )),
        Some(ScalarLiteral::F32Bits((-0.0_f32).to_bits()))
    );
    assert_eq!(host_floating_scalar_literal(&Value::Bool(true)), None);
    assert_eq!(
        host_floating_scalar_literal(&Value::Tensor(
            Tensor::new(vec![1.0, 2.0], vec![1, 2]).unwrap()
        )),
        None
    );
}
