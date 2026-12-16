//! Effect-free semantic classification of an already selected source loop.
//! This is not physical admission, a random draw, or provider authorization.

pub use crate::builtins::array::creation::randn::source_controls::ValueControlRef;
use runmat_accelerate_api::scalar_program::ScalarLiteral;
use runmat_accelerate_api::{GpuTensorStorage, NumericElementType};
use runmat_types::{NumericClass, OperatorKind, RealFloatingRecipe, StorageFact};
use runmat_value::{NumericDType, NumericScalar, Value};

mod preparation;
pub use preparation::{prepare_stochastic_source, StochasticPreparedSource};

/// The VM supplies an indexed borrow, not an allocated `Vec<&Value>` or an
/// already-cloned argument list. Runtime owns the exact parser/plan quote and
/// must retain its preparation permit through classification and execution.
pub struct StochasticSourceControls<'a> {
    pub state: &'a Value,
    pub steps: ValueControlRef<'a>,
    pub drift: ValueControlRef<'a>,
    pub scale: ValueControlRef<'a>,
    pub randn_arg_count: usize,
    pub randn_arg: &'a dyn Fn(usize) -> Option<ValueControlRef<'a>>,
}

/// Publication phases for the exact source loop, in program order. The VM
/// adapter must use its ordinary binding-store path for each event, so a
/// terminal error leaves the already-completed prefix visible. In particular
/// an arithmetic error after `Noise` must not roll back `t` or `Z`.
#[derive(Debug)]
pub enum StochasticCheckpoint {
    IterationBinding(f64),
    Noise(Value),
    State(Value),
}

/// The whole-call coordinator may decline only before its first observable
/// checkpoint, RNG draw, upload, or provider submission. After that boundary
/// every error is terminal and retains the published source prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StochasticSourceExecution {
    Declined,
    Completed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StochasticTypedPattern {
    /// Both source operands have this exact geometry. A broadcasting route
    /// needs its own proof rather than silently changing the source program.
    shape: Vec<usize>,
    state_class: NumericClass,
    state_storage: StorageFact,
    noise_class: NumericClass,
    noise_storage: StorageFact,
    drift: ScalarLiteral,
    scale: ScalarLiteral,
    scale_noise: RealFloatingRecipe,
    drift_scaled: RealFloatingRecipe,
    first_state_factor: RealFloatingRecipe,
    continuing_state_factor: RealFloatingRecipe,
    steps: u32,
    last_counter: f64,
}

impl StochasticTypedPattern {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub const fn state_class(&self) -> NumericClass {
        self.state_class
    }

    pub const fn state_storage(&self) -> StorageFact {
        self.state_storage
    }

    pub const fn noise_class(&self) -> NumericClass {
        self.noise_class
    }

    pub const fn noise_storage(&self) -> StorageFact {
        self.noise_storage
    }

    pub const fn drift(&self) -> ScalarLiteral {
        self.drift
    }

    pub const fn scale(&self) -> ScalarLiteral {
        self.scale
    }

    pub const fn scale_noise(&self) -> RealFloatingRecipe {
        self.scale_noise
    }

    pub const fn drift_scaled(&self) -> RealFloatingRecipe {
        self.drift_scaled
    }

    pub const fn first_state_factor(&self) -> RealFloatingRecipe {
        self.first_state_factor
    }

    pub const fn continuing_state_factor(&self) -> RealFloatingRecipe {
        self.continuing_state_factor
    }

    pub const fn steps(&self) -> u32 {
        self.steps
    }

    pub const fn last_counter(&self) -> f64 {
        self.last_counter
    }

    pub const fn exponential_class(&self) -> NumericClass {
        self.drift_scaled.result_class()
    }

    pub const fn result_class(&self) -> NumericClass {
        self.first_state_factor.result_class()
    }
}

fn state_description(value: &Value) -> Option<(&[usize], NumericClass, StorageFact)> {
    const SCALAR_SHAPE: [usize; 2] = [1, 1];
    match value {
        Value::Num(_) => Some((&SCALAR_SHAPE, NumericClass::Double, StorageFact::Scalar)),
        Value::Tensor(tensor) => {
            let class = match tensor.numeric_dtype() {
                NumericDType::F32 => NumericClass::Single,
                NumericDType::F64 => NumericClass::Double,
                _ => return None,
            };
            Some((tensor.shape(), class, StorageFact::Dense))
        }
        Value::GpuTensor(handle)
            if handle.physical().storage() == GpuTensorStorage::Real
                && !handle.view().is_logical() =>
        {
            let class = match handle.physical().element_type() {
                NumericElementType::F32 => NumericClass::Single,
                NumericElementType::F64 => NumericClass::Double,
                _ => return None,
            };
            // This is a type/geometry description, not an operational lease or
            // permission to download. The selected executor must revalidate
            // the live handle and exact provider owner before its first effect.
            Some((handle.shape(), class, StorageFact::Opaque))
        }
        // Logical, complex, integer, sparse, and non-tensor states retain the source
        // For until their arithmetic/ownership route is independently proven.
        _ => None,
    }
}

fn scalar_literal(value: &Value) -> Option<ScalarLiteral> {
    match value {
        Value::Num(value) => Some(ScalarLiteral::F64Bits(value.to_bits())),
        Value::Tensor(tensor) if tensor.len() == 1 => match tensor.numeric_value_at(0)? {
            NumericScalar::F32(value) => Some(ScalarLiteral::F32Bits(value.to_bits())),
            NumericScalar::F64(value) => Some(ScalarLiteral::F64Bits(value.to_bits())),
            _ => None,
        },
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct RecipeFacts {
    scale_noise: RealFloatingRecipe,
    drift_scaled: RealFloatingRecipe,
    first_state_factor: RealFloatingRecipe,
    continuing_state_factor: RealFloatingRecipe,
}

fn recipe_facts(
    state_class: NumericClass,
    noise_class: NumericClass,
    drift: ScalarLiteral,
    scale: ScalarLiteral,
) -> Option<RecipeFacts> {
    let scale_noise = RealFloatingRecipe::for_classes(
        OperatorKind::ElementwiseMultiply,
        scale.class(),
        noise_class,
    )?;
    let drift_scaled = RealFloatingRecipe::for_classes(
        OperatorKind::Add,
        drift.class(),
        scale_noise.result_class(),
    )?;
    let first_state_factor = RealFloatingRecipe::for_classes(
        OperatorKind::ElementwiseMultiply,
        state_class,
        drift_scaled.result_class(),
    )?;
    let continuing_state_factor = RealFloatingRecipe::for_classes(
        OperatorKind::ElementwiseMultiply,
        first_state_factor.result_class(),
        drift_scaled.result_class(),
    )?;
    (continuing_state_factor.result_class() == first_state_factor.result_class()).then_some(
        RecipeFacts {
            scale_noise,
            drift_scaled,
            first_state_factor,
            continuing_state_factor,
        },
    )
}

/// Cheap guard used before evaluating source-body operands. An unentered or
/// unsupported range must follow the original For path without reading any
/// randn controls or the prior state.
pub fn positive_stochastic_source_steps(value: &Value) -> Option<u32> {
    match value {
        Value::Num(value) if value.is_finite() && *value > 0.0 && value.fract() == 0.0 => {
            if *value <= f64::from(u32::MAX) {
                Some(*value as u32)
            } else {
                None
            }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests;
