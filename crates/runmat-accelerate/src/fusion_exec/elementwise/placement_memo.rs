//! Reuse of one installed VM region's host placement across iterations.
//!
//! A fresh elementwise decision resolves typed facts, may generate a shader,
//! hashes the program and feasibility facts, plans the local candidate graph
//! and admits CPU observation feedback. When that decision keeps the group on
//! the shared runtime without a private readback, a later attempt of the same
//! installed region with the same decision inputs reaches the same outcome.
//! The memo records that outcome and returns it directly. It never selects a
//! provider route: a provider decision, or any change to the key below, goes
//! through the full planner again.
//!
//! Key, compared exactly:
//! - the VM installation identity (one installed group in one program);
//! - the provider object, its precision and the placement session authority
//!   and policy revisions;
//! - whether the request carries a placement correlation, finite host
//!   preparation, or recorded load occurrences;
//! - each input's representation: host scalar bits, host tensor element class
//!   and shape, and the element values of tensors small enough to be read as
//!   literal controls. Any other representation, including a resident GPU
//!   tensor, disables the memo for that attempt.
//!
//! A hit skips placement diagnostics and CPU timing feedback, which only a
//! fresh decision records. It keeps the VM host route of the fresh decision,
//! so the original instructions run on the host without planning each
//! operation again, the same execution the fresh decision selected.
use runmat_accelerate_api::{AccelProvider, ProviderPrecision};
use runmat_execution::{Digest, PlacementExecutionAuthorityRevision};
use runmat_value::{NumericDType, NumericScalar, Value};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Tensors up to this length are literal controls in fusion semantics; their
/// element values take part in the decision. Matches `request_literals`.
const LITERAL_CONTROL_ELEMENTS: usize = 16;
/// Installed regions are process-local; retire the whole table rather than
/// track each installation's lifetime.
const MAX_REGIONS: usize = 1024;

/// Host operations the fresh decision admitted for the VM's host route.
pub(super) type HostOperations = Option<Vec<runmat_runtime::context::VmFusionHostOperation>>;

static MEMO: Mutex<BTreeMap<u64, (Key, HostOperations)>> = Mutex::new(BTreeMap::new());

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum InputClass {
    Scalar(u64),
    Tensor {
        dtype: NumericDType,
        shape: Vec<usize>,
        literal: Option<Vec<u64>>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Key {
    provider: usize,
    precision: ProviderPrecision,
    session: Option<(PlacementExecutionAuthorityRevision, Digest)>,
    correlated: bool,
    finite_host_preparation: bool,
    load_occurrences: bool,
    inputs: Vec<InputClass>,
}

pub(super) struct KeyFacts<'a> {
    pub provider: &'a dyn AccelProvider,
    pub session: Option<(PlacementExecutionAuthorityRevision, Digest)>,
    pub correlated: bool,
    pub finite_host_preparation: bool,
    pub load_occurrences: bool,
}

fn scalar_bits(value: NumericScalar) -> u64 {
    match value {
        NumericScalar::F64(value) => value.to_bits(),
        NumericScalar::F32(value) => u64::from(value.to_bits()),
        NumericScalar::I8(value) => value as u64,
        NumericScalar::I16(value) => value as u64,
        NumericScalar::I32(value) => value as u64,
        NumericScalar::I64(value) => value as u64,
        NumericScalar::U8(value) => u64::from(value),
        NumericScalar::U16(value) => u64::from(value),
        NumericScalar::U32(value) => u64::from(value),
        NumericScalar::U64(value) => value,
    }
}

fn input_class(value: &Value) -> Option<InputClass> {
    match value {
        Value::Num(value) => Some(InputClass::Scalar(value.to_bits())),
        Value::Tensor(tensor) => {
            let literal = if tensor.len() <= LITERAL_CONTROL_ELEMENTS {
                Some(
                    (0..tensor.len())
                        .map(|index| tensor.numeric_value_at(index).map(scalar_bits))
                        .collect::<Option<Vec<_>>>()?,
                )
            } else {
                None
            };
            Some(InputClass::Tensor {
                dtype: tensor.numeric_dtype(),
                shape: tensor.shape().to_vec(),
                literal,
            })
        }
        _ => None,
    }
}

impl Key {
    /// `None` when an input representation is outside the memo's scope.
    pub(super) fn new<'v>(
        facts: KeyFacts<'_>,
        inputs: impl IntoIterator<Item = &'v Value>,
    ) -> Option<Self> {
        let inputs = inputs
            .into_iter()
            .map(input_class)
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            provider: facts.provider as *const dyn AccelProvider as *const () as usize,
            precision: facts.provider.precision(),
            session: facts.session,
            correlated: facts.correlated,
            finite_host_preparation: facts.finite_host_preparation,
            load_occurrences: facts.load_occurrences,
            inputs,
        })
    }
}

/// When this installation's last fresh decision with an equal key kept the
/// group on the shared runtime, the host operations that decision admitted.
/// The VM host route built from them tells the original instructions that
/// placement is already decided; the route itself revalidates each binding.
pub(super) fn shared_runtime_hit(installation: u64, key: &Key) -> Option<HostOperations> {
    let memo = MEMO.lock().ok()?;
    let (recorded, operations) = memo.get(&installation)?;
    (recorded == key).then(|| operations.clone())
}

/// Record a fresh shared-runtime decision. Replaces any older key for the
/// installation, so a changed input re-plans once and then reuses the new
/// decision.
pub(super) fn record_shared_runtime(installation: u64, key: Key, operations: HostOperations) {
    let Ok(mut memo) = MEMO.lock() else {
        return;
    };
    if memo.len() >= MAX_REGIONS && !memo.contains_key(&installation) {
        memo.clear();
    }
    memo.insert(installation, (key, operations));
}

/// A provider decision for this installation retires its shared-runtime key.
pub(super) fn forget(installation: u64) {
    if let Ok(mut memo) = MEMO.lock() {
        memo.remove(&installation);
    }
}

#[cfg(test)]
#[path = "placement_memo/tests.rs"]
mod tests;
