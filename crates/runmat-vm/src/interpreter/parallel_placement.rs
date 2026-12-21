use std::fmt;

use runmat_execution::PoolBackend;
use runmat_runtime::execution::{RootedValueLease, RootedValuesBuilder};
use runmat_types::{EffectKind, EffectSet, ParallelTransferability, ParallelVariableRole};
use runmat_value::Value;

use crate::BytecodeParforRegion;

/// Values and frame updates prepared for a portable parallel worker boundary.
///
/// The task inputs are host-transferable values. Sliced destinations that were
/// automatically resident are replaced in the coordinator frame with the same
/// gathered host value, so result assembly uses the representation sent to the
/// workers. Reduction accumulators stay unchanged in the coordinator frame;
/// only their worker input is replaced by the operator identity.
pub(crate) struct PreparedParallelInputs {
    pub(crate) task_inputs: Vec<Value>,
    pub(crate) task_roots: RootedValueLease,
    pub(crate) sliced_destinations: Vec<(usize, Value)>,
}

#[derive(Debug)]
pub(crate) enum ParallelPlacementRejection {
    NoWorkerCapacity,
    UnsafeEffect(EffectKind),
    StaticValueNotTransferable {
        slot: usize,
    },
    ExplicitDeviceIntent {
        slot: usize,
    },
    AutomaticGatherFailed {
        slot: usize,
        error: runmat_runtime::runtime_error::RuntimeErrorOwner,
    },
    UnsupportedSlicedStorage {
        slot: usize,
        family: &'static str,
    },
    RuntimeValueNotTransferable {
        slot: usize,
        error: runmat_runtime::runtime_error::RuntimeErrorOwner,
    },
    ReductionIdentityFailed {
        slot: usize,
        error: runmat_runtime::runtime_error::RuntimeErrorOwner,
    },
    InputRootingFailed {
        error: runmat_runtime::execution::ExecutionServiceError,
    },
    InputMaterializationFailed {
        error: runmat_runtime::runtime_error::RuntimeErrorOwner,
    },
}

impl fmt::Display for ParallelPlacementRejection {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoWorkerCapacity => {
                formatter.write_str("the active pool has no parallel worker budget")
            }
            Self::UnsafeEffect(effect) => write!(
                formatter,
                "the region contains the non-parallel effect {effect:?}"
            ),
            Self::StaticValueNotTransferable { slot } => {
                write!(formatter, "compiled slot {slot} is not transferable")
            }
            Self::ExplicitDeviceIntent { slot } => write!(
                formatter,
                "compiled slot {slot} carries explicit device-residency intent"
            ),
            Self::AutomaticGatherFailed { slot, error } => write!(
                formatter,
                "automatic residency for compiled slot {slot} could not be gathered: {error}"
            ),
            Self::UnsupportedSlicedStorage { slot, family } => write!(
                formatter,
                "compiled sliced slot {slot} uses unsupported {family} storage"
            ),
            Self::RuntimeValueNotTransferable { slot, error } => write!(
                formatter,
                "compiled slot {slot} failed runtime transfer validation: {error}"
            ),
            Self::ReductionIdentityFailed { slot, error } => write!(
                formatter,
                "parallel reduction identity for compiled slot {slot} failed: {error}"
            ),
            Self::InputRootingFailed { error } => {
                write!(formatter, "parallel task input ownership failed: {error}")
            }
            Self::InputMaterializationFailed { error } => {
                write!(
                    formatter,
                    "parallel task input materialization failed: {error}"
                )
            }
        }
    }
}

pub(crate) async fn prepare(
    runtime: &runmat_runtime::context::RuntimeContext,
    executable: &BytecodeParforRegion,
    inputs: &[Value],
    backend: PoolBackend,
    worker_budget: u32,
) -> Result<PreparedParallelInputs, ParallelPlacementRejection> {
    if backend == PoolBackend::Serial || worker_budget <= 1 {
        return Err(ParallelPlacementRejection::NoWorkerCapacity);
    }
    // A worker asks its host for secrets: a local worker process asks its
    // parent, which answers from this session's store; a remote worker asks
    // the run's driver, whose pool relays the driver session's store (the
    // run owner's vault). A store reachable only from this thread keeps the
    // region here.
    let secrets_relayed = runtime
        .service_ports()
        .secret_vault()
        .is_none_or(|vault| vault.relay().is_some());
    if let Some(effect) =
        unsupported_worker_effect(backend, &executable.contract.effects, secrets_relayed)
    {
        return Err(ParallelPlacementRejection::UnsafeEffect(effect));
    }

    let mut task_inputs = RootedValuesBuilder::with_capacity(inputs.len());
    let mut sliced_destinations = Vec::new();
    for (variable, value) in executable.input_variables().zip(inputs) {
        let slot = variable.slot;
        if variable.contract.transferability == ParallelTransferability::NonTransferable {
            return Err(ParallelPlacementRejection::StaticValueNotTransferable { slot });
        }
        if runmat_runtime::dispatcher::value_contains_explicit_gpu(value) {
            return Err(ParallelPlacementRejection::ExplicitDeviceIntent { slot });
        }

        let host_value = runmat_runtime::dispatcher::gather_if_needed_async(value)
            .await
            .map_err(|error| ParallelPlacementRejection::AutomaticGatherFailed {
                slot,
                error: error.into(),
            })?;
        if matches!(variable.contract.role, ParallelVariableRole::Sliced { .. })
            && !runmat_runtime::parallel::assembly::supports_sliced_assembly(&host_value)
        {
            return Err(ParallelPlacementRejection::UnsupportedSlicedStorage {
                slot,
                family: value_family(&host_value),
            });
        }
        runmat_runtime::execution::validate_spawn_capture(&host_value).map_err(|error| {
            ParallelPlacementRejection::RuntimeValueNotTransferable {
                slot,
                error: error.into(),
            }
        })?;

        match variable.contract.role {
            ParallelVariableRole::Reduction { operator } => {
                let identity = runmat_runtime::parallel::reduction::identity_in_context(
                    Some(runtime),
                    operator,
                    &host_value,
                )
                .await
                .map_err(|error| {
                    ParallelPlacementRejection::ReductionIdentityFailed {
                        slot,
                        error: error.into(),
                    }
                })?;
                identity
                    .with_owned(|value| task_inputs.push(value))
                    .map_err(|error| ParallelPlacementRejection::InputRootingFailed { error })?;
            }
            ParallelVariableRole::Sliced { .. } => {
                sliced_destinations.push((slot, host_value.clone()));
                task_inputs
                    .push(host_value)
                    .map_err(|error| ParallelPlacementRejection::InputRootingFailed { error })?;
            }
            _ => task_inputs
                .push(host_value)
                .map_err(|error| ParallelPlacementRejection::InputRootingFailed { error })?,
        }
    }

    let task_inputs = task_inputs
        .finish()
        .map_err(|error| ParallelPlacementRejection::InputRootingFailed { error })?;
    let (task_inputs, task_roots) = task_inputs
        .with_unbounded_values(|values| {
            RootedValueLease::for_values(values.iter()).map(|roots| (values, roots))
        })
        .map_err(
            |error| ParallelPlacementRejection::InputMaterializationFailed {
                error: error.into(),
            },
        )?
        .map_err(|error| ParallelPlacementRejection::InputRootingFailed { error })?;

    Ok(PreparedParallelInputs {
        task_inputs,
        task_roots,
        sliced_destinations,
    })
}

/// A suspended builtin call is portable through the native process, browser
/// worker and remote worker program executors: each awaits the VM region
/// interpreter. This is not authority for ambient effects (I/O, workspace
/// mutation, callbacks, etc.).
fn unsupported_worker_effect(
    backend: PoolBackend,
    effects: &EffectSet,
    secrets_relayed: bool,
) -> Option<EffectKind> {
    effects.0.iter().copied().find(|effect| match effect {
        EffectKind::MayThrow | EffectKind::Randomness => false,
        EffectKind::PoolCommunication => !matches!(
            backend,
            PoolBackend::LocalThreads | PoolBackend::LocalProcesses
        ),
        EffectKind::MaySuspend => !matches!(
            backend,
            PoolBackend::LocalThreads
                | PoolBackend::LocalProcesses
                | PoolBackend::BrowserWorkers
                | PoolBackend::Remote
        ),
        // A browser worker reaches the client's secret store through its
        // host's relay (WorkerProgramInvocation.setSecretHandler); a local
        // worker process through its parent, and a remote worker through the
        // run's driver, both answering from the client's store when it is
        // relayable.
        EffectKind::SecretRead => match backend {
            PoolBackend::LocalThreads => true,
            PoolBackend::BrowserWorkers => false,
            PoolBackend::LocalProcesses | PoolBackend::Remote => !secrets_relayed,
            PoolBackend::Serial => true,
        },
        _ => true,
    })
}

fn value_family(value: &Value) -> &'static str {
    match value {
        Value::Num(_) => "double scalar",
        Value::Int(_) => "integer scalar",
        Value::Tensor(_) => "numeric array",
        Value::Complex(_, _) => "complex scalar",
        Value::ComplexTensor(_) => "complex array",
        Value::LogicalArray(_) => "logical array",
        Value::SparseTensor(_) => "sparse array",
        Value::Cell(_) => "cell array",
        Value::GpuTensor(_) => "resident array",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "native-accel")]
    use runmat_accelerate_api::{
        test_support::TestAllocationOwner, GpuHandleProvenance, GpuTensorStorage,
        NumericElementType,
    };

    use super::*;

    #[test]
    fn worker_async_admission_is_backend_and_effect_specific() {
        let effects = EffectSet(
            [EffectKind::MayThrow, EffectKind::MaySuspend]
                .into_iter()
                .collect(),
        );
        assert_eq!(
            unsupported_worker_effect(PoolBackend::LocalProcesses, &effects, true),
            None
        );
        assert_eq!(
            unsupported_worker_effect(PoolBackend::BrowserWorkers, &effects, true),
            None
        );
        assert_eq!(
            unsupported_worker_effect(PoolBackend::Remote, &effects, true),
            None
        );
        assert_eq!(
            unsupported_worker_effect(PoolBackend::Serial, &effects, true),
            Some(EffectKind::MaySuspend)
        );

        let queues = EffectSet(
            [EffectKind::PoolCommunication, EffectKind::MaySuspend]
                .into_iter()
                .collect(),
        );
        for backend in [PoolBackend::LocalThreads, PoolBackend::LocalProcesses] {
            assert_eq!(unsupported_worker_effect(backend, &queues, false), None);
        }
        for backend in [PoolBackend::Remote, PoolBackend::BrowserWorkers] {
            assert_eq!(
                unsupported_worker_effect(backend, &queues, false),
                Some(EffectKind::PoolCommunication)
            );
        }
        let secret_read = EffectSet(
            [
                EffectKind::SecretRead,
                EffectKind::MaySuspend,
                EffectKind::MayThrow,
            ]
            .into_iter()
            .collect(),
        );
        for backend in [
            PoolBackend::BrowserWorkers,
            PoolBackend::LocalProcesses,
            PoolBackend::Remote,
        ] {
            assert_eq!(unsupported_worker_effect(backend, &secret_read, true), None);
        }
        for backend in [PoolBackend::LocalProcesses, PoolBackend::Remote] {
            assert_eq!(
                unsupported_worker_effect(backend, &secret_read, false),
                Some(EffectKind::SecretRead),
                "an unrelayable store keeps the region on the client"
            );
        }

        for unsafe_effect in [
            EffectKind::WorkspaceWrite,
            EffectKind::EnvironmentRead,
            EffectKind::FilesystemRead,
            EffectKind::HostCallback,
            EffectKind::Unknown,
        ] {
            let effects = EffectSet([unsafe_effect].into_iter().collect());
            assert_eq!(
                unsupported_worker_effect(PoolBackend::LocalProcesses, &effects, true),
                Some(unsafe_effect)
            );
        }
        let randomness = EffectSet([EffectKind::Randomness].into_iter().collect());
        assert_eq!(
            unsupported_worker_effect(PoolBackend::Remote, &randomness, true),
            None,
            "randomness admission remains governed by the existing policy"
        );
    }

    #[test]
    fn parfor_get_secret_runs_on_browser_and_local_process_workers() {
        let ast = runmat_parser::parse(
            "ok = zeros(1, 2); parfor i = 1:2; ok(i) = getSecret(\"k\") == \"v\"; end",
        )
        .expect("parse secret parfor");
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .expect("lower secret parfor HIR");
        let mir =
            runmat_mir::lowering::lower_assembly(&hir.assembly).expect("lower secret parfor MIR");
        let analysis = runmat_mir::analysis::analyze_assembly(&mir);
        let region = analysis
            .parallel
            .parfor_regions
            .first()
            .expect("classified secret parfor");
        assert!(region.effects.0.contains(&EffectKind::SecretRead));
        assert!(!region.effects.0.contains(&EffectKind::EnvironmentRead));
        assert_eq!(
            unsupported_worker_effect(PoolBackend::BrowserWorkers, &region.effects, false),
            None
        );
        assert_eq!(
            unsupported_worker_effect(PoolBackend::LocalProcesses, &region.effects, true),
            None
        );
        assert_eq!(
            unsupported_worker_effect(PoolBackend::Remote, &region.effects, true),
            None
        );
        assert_eq!(
            unsupported_worker_effect(PoolBackend::Remote, &region.effects, false),
            Some(EffectKind::SecretRead)
        );
    }

    /// isSecret, listSecrets and getSecretMetadata read only the secret
    /// store, so a loop that asks whether a name exists places like getSecret.
    #[test]
    fn parfor_secret_store_queries_place_like_get_secret() {
        let ast = runmat_parser::parse(
            "ok = zeros(1, 2); parfor i = 1:2; t = getSecret(\"k\"); ok(i) = isSecret(\"k\") && ~isSecret(\"x\") && height(listSecrets) >= 0 && ~isempty(getSecretMetadata(\"k\")) && strlength(t) > 0; end",
        )
        .expect("parse secret query parfor");
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .expect("lower secret query parfor HIR");
        let mir = runmat_mir::lowering::lower_assembly(&hir.assembly)
            .expect("lower secret query parfor MIR");
        let analysis = runmat_mir::analysis::analyze_assembly(&mir);
        let region = analysis
            .parallel
            .parfor_regions
            .first()
            .expect("classified secret query parfor");
        assert!(region.effects.0.contains(&EffectKind::SecretRead));
        assert!(!region.effects.0.contains(&EffectKind::EnvironmentRead));
        for backend in [PoolBackend::LocalProcesses, PoolBackend::Remote] {
            assert_eq!(
                unsupported_worker_effect(backend, &region.effects, true),
                None
            );
        }
    }

    #[test]
    fn ordinary_numeric_parfor_retains_suspend_effect_and_passes_native_admission() {
        let ast =
            runmat_parser::parse("out = cell(1, 2); parfor i = 1:2; out{i} = sum(sin(i)); end")
                .expect("parse numeric parfor");
        let hir = runmat_hir::lower(&ast, &runmat_hir::LoweringContext::empty())
            .expect("lower numeric parfor HIR");
        let mir =
            runmat_mir::lowering::lower_assembly(&hir.assembly).expect("lower numeric parfor MIR");
        let analysis = runmat_mir::analysis::analyze_assembly(&mir);
        let region = analysis
            .parallel
            .parfor_regions
            .first()
            .expect("classified numeric parfor");
        assert!(region.effects.0.contains(&EffectKind::MaySuspend));
        assert_eq!(
            unsupported_worker_effect(PoolBackend::LocalProcesses, &region.effects, true),
            None
        );
    }

    #[cfg(feature = "native-accel")]
    #[test]
    fn explicit_device_intent_has_a_distinct_placement_rejection() {
        let owner = TestAllocationOwner::new();
        let allocation = owner
            .allocate_zeroed(vec![2, 2], NumericElementType::F64, GpuTensorStorage::Real)
            .unwrap();
        let value = Value::GpuTensor(
            allocation
                .handle
                .with_provenance(GpuHandleProvenance::Explicit)
                .unwrap(),
        );
        assert!(runmat_runtime::dispatcher::value_contains_explicit_gpu(
            &value
        ));
        assert!(!runmat_runtime::dispatcher::value_contains_explicit_gpu(
            &Value::GpuTensor(
                allocation
                    .handle
                    .with_provenance(GpuHandleProvenance::Automatic)
                    .unwrap(),
            )
        ));
        drop(value);
        assert_eq!(allocation.probe.retirements(), 0);
        drop(allocation.handle);
        assert_eq!(allocation.probe.retirements(), 1);
    }
}
