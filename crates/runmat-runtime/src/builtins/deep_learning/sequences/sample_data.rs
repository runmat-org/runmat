//! `digitTrain4DArrayData`: a synthetic stand-in for the digit sample data
//! that ships only with MATLAB. It has the documented shapes and types
//! (XTrain 28-by-28-by-1-by-5000 double, YTrain 5000-by-1 categorical with
//! categories "0" to "9", anglesTrain 5000-by-1 double), and deterministic
//! contents: each image of label k carries a bright bar at its own rows,
//! with a small pixel pattern that varies by observation. It is a fixture
//! for running the documented examples, not handwritten digits.

use runmat_macros::runtime_builtin;
use runmat_value::{StringArray, Tensor, Value};

use crate::{context::RuntimeContext, execution::RootedValue, BuiltinResult};

const FUNCTION: &str = "digitTrain4DArrayData";
const SIZE: usize = 28;
const COUNT: usize = 5000;
const CLASSES: usize = 10;

fn fail(message: impl std::fmt::Display) -> crate::RuntimeError {
    crate::build_runtime_error(format!("{FUNCTION}: {message}"))
        .with_builtin(FUNCTION)
        .with_identifier("RunMat:digitTrain4DArrayData:InvalidInput")
        .build()
}

/// Deterministic value in [0, 1) for an observation and pixel.
fn pattern(observation: usize, pixel: usize) -> f64 {
    let mut x = (observation as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (pixel as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 53) as f64
}

fn label(observation: usize) -> usize {
    observation % CLASSES
}

fn images() -> BuiltinResult<Tensor> {
    let plane = SIZE * SIZE;
    let mut data = Vec::new();
    data.try_reserve_exact(plane * COUNT)
        .map_err(|_| fail("cannot allocate the sample images"))?;
    for observation in 0..COUNT {
        let k = label(observation);
        // Rows 2k+3 .. 2k+5 (0-based) are the label's bar.
        let (first, last) = (2 * k + 3, 2 * k + 5);
        for column in 0..SIZE {
            for row in 0..SIZE {
                let bar = (first..=last).contains(&row) && (4..SIZE - 4).contains(&column);
                let noise = 0.1 * pattern(observation, column * SIZE + row);
                data.push(if bar { 0.9 + noise } else { noise });
            }
        }
    }
    Tensor::new(data, vec![SIZE, SIZE, 1, COUNT]).map_err(fail)
}

#[runtime_builtin(
    name = "digitTrain4DArrayData",
    context = true,
    requested_outputs = true,
    binding_variant = "default",
    builtin_path = "crate::builtins::deep_learning::sequences"
)]
pub(super) async fn digit_train_4d_array_data_builtin(
    runtime: Option<RuntimeContext>,
    requested: Option<usize>,
) -> BuiltinResult<Value> {
    let requested = requested.unwrap_or(1);
    if requested > 3 {
        return Err(fail("supports at most 3 outputs"));
    }
    let mut outputs = vec![Value::Tensor(images()?)];
    if requested >= 2 {
        let labels: Vec<String> = (0..COUNT).map(|i| label(i).to_string()).collect();
        let labels = Value::StringArray(StringArray::new(labels, vec![COUNT, 1]).map_err(fail)?);
        let categorical: RootedValue = match runtime.as_ref() {
            Some(runtime) => {
                crate::call_builtin_async_in_context(runtime, "categorical", &[labels]).await?
            }
            None => crate::call_builtin_async("categorical", &[labels]).await?,
        };
        outputs.push(categorical.value().clone());
    }
    if requested >= 3 {
        // Rotation angles in degrees, in [-45, 45].
        let angles = (0..COUNT)
            .map(|i| (90.0 * pattern(i, usize::MAX) - 45.0).round())
            .collect();
        outputs.push(Value::Tensor(
            Tensor::new(angles, vec![COUNT, 1]).map_err(fail)?,
        ));
    }
    outputs.truncate(requested.max(1));
    if requested <= 1 {
        return Ok(outputs.remove(0));
    }
    Ok(Value::output_list(outputs))
}
