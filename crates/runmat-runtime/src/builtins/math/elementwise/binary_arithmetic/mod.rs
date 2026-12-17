mod division;
pub(crate) mod ldivide;
pub(crate) mod minus;
mod output_prototype;
pub(crate) mod preparation;
pub(crate) mod plus;
pub(crate) mod power;
mod provider_support;
pub(crate) mod rdivide;
pub(crate) mod times;
pub(crate) mod unary;

// Only arithmetic results can shed complex storage. Explicit complex
// constructors and empty arrays retain their original storage class.
fn additive_result(tensor: runmat_value::ComplexTensor) -> Result<runmat_value::Value, String> {
    use crate::builtins::common::{
        random_args::complex_tensor_into_value, tensor::tensor_into_value,
    };
    use runmat_value::{ComplexStorage, Tensor};

    let real = match tensor.complex_storage() {
        ComplexStorage::F64(v) if !v.is_empty() && v.iter().all(|x| x.1 == 0.0) => {
            Tensor::new(v.iter().map(|x| x.0).collect(), tensor.shape().to_vec())?
        }
        ComplexStorage::F32(v) if !v.is_empty() && v.iter().all(|x| x.1 == 0.0) => {
            Tensor::from_f32(v.iter().map(|x| x.0).collect(), tensor.shape().to_vec())?
        }
        _ => return Ok(complex_tensor_into_value(tensor)),
    };
    Ok(tensor_into_value(real))
}
