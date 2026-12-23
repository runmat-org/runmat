//! Shared Level-5 MAT value conversion and byte encoding.

use super::cooperation::MatCodecCooperation;
use super::format::{MatArray, MatClass, MatData};

mod diagnostics;
use crate::builtins::introspection::object_serialization::MatDeferredPreflight;
use crate::execution::RootedValueLease;
use crate::BuiltinResult;
use diagnostics::MatEncodingFailure;
pub(crate) use diagnostics::MatEncodingOwner;
use futures::future::LocalBoxFuture;
use runmat_value::{
    CharArray, ComplexStorage, IntValue, IntegerStorage, NumericDType, NumericStorage, Value,
};

pub(super) struct MatVar {
    pub(super) name: String,
    pub(super) array: MatArray,
}

mod value;
pub(super) use value::{convert_preflighted_value, convert_with_aliases};
#[cfg(test)]
use value::{convert_value, convert_value_with_cooperation};

async fn completed(
    cooperation: &mut Option<&mut MatCodecCooperation<'_>>,
    work: usize,
) -> BuiltinResult<()> {
    if let Some(cooperation) = cooperation.as_deref_mut() {
        cooperation.completed(work).await?;
    }
    Ok(())
}

async fn inspect_deferred(
    preflight: &MatDeferredPreflight,
    value: &Value,
    cooperation: &mut Option<&mut MatCodecCooperation<'_>>,
) -> BuiltinResult<()> {
    if let Some(cooperation) = cooperation.as_deref_mut() {
        preflight
            .inspect_with(value, async |work| cooperation.completed(work).await)
            .await
    } else {
        preflight.inspect(value).await
    }
}

mod scalars;
use scalars::tensor_dtype_mat_class;

mod writer;
pub(in crate::builtins::io::mat) use writer::write_mat_bytes_cooperative;
#[cfg(test)]
pub(super) use writer::write_mat_file;
pub(super) use writer::write_mat_file_with;
pub fn encode_workspace_to_mat_bytes(
    entries: &[(String, Value)],
) -> impl std::future::Future<Output = BuiltinResult<Vec<u8>>> + '_ {
    // The caller passed borrowed values without a root lease. Admit the entire
    // batch now, before an unpolled future or its first preflight yield.
    let prepared = MatDeferredPreflight::capture(None).and_then(|preflight| {
        let roots = preflight.retain_batch(entries.iter().map(|(_, value)| value))?;
        Ok((preflight, roots))
    });
    async move {
        let (preflight, roots) = prepared?;
        let encode = async {
            let mut cooperation = MatCodecCooperation::new(
                preflight.runtime(),
                None,
                "save",
                &runmat_builtins::SAVE_ERROR_IO,
            )
            .with_allocation_liveness(&preflight);
            encode_rooted_workspace(
                entries,
                MatEncodingOwner::Save,
                Some(&mut cooperation),
                &preflight,
                &roots,
            )
            .await
        };
        match preflight.runtime() {
            Some(runtime) => runtime.scope(encode).await,
            None => encode.await,
        }
    }
}

pub(super) async fn encode_matfile_workspace_to_mat_bytes(
    entries: &[(String, Value)],
    cooperation: &mut MatCodecCooperation<'_>,
    preflight: &MatDeferredPreflight,
) -> BuiltinResult<Vec<u8>> {
    // This newly merged batch combines two caller-owned source leases. Admit
    // its exact root set once rather than asking the generic result mapper to
    // re-register using ordinary allocation.
    let roots = preflight.retain_batch(entries.iter().map(|(_, value)| value))?;
    encode_rooted_workspace(
        entries,
        MatEncodingOwner::MatFile,
        Some(cooperation),
        preflight,
        &roots,
    )
    .await
}

async fn encode_rooted_workspace(
    entries: &[(String, Value)],
    owner: MatEncodingOwner,
    mut cooperation: Option<&mut MatCodecCooperation<'_>>,
    preflight: &MatDeferredPreflight,
    roots: &RootedValueLease,
) -> BuiltinResult<Vec<u8>> {
    for (_, value) in entries {
        inspect_deferred(preflight, value, &mut cooperation).await?;
    }
    let mut mat_vars = Vec::with_capacity(entries.len());
    for (name, value) in entries {
        completed(&mut cooperation, 0).await?;
        let array = convert_preflighted_value(
            value.clone(),
            owner,
            cooperation.as_deref_mut(),
            preflight,
            roots,
        )
        .await?;
        mat_vars.push(MatVar {
            name: name.clone(),
            array,
        });
    }
    preflight.check_current()?;
    write_mat_bytes_cooperative(&mat_vars, owner, cooperation).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{
        CpuCooperationBudget, CpuCooperationPolicy, ExecutionServiceError, RuntimeExecutionService,
    };
    use futures::executor::block_on;
    use runmat_execution::cancellation::CancellationSource;
    use runmat_value::StringArray;
    use std::num::NonZeroU64;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn one_pending_turn() -> crate::context::RuntimeServiceFuture<Result<(), ExecutionServiceError>>
    {
        let mut first = true;
        Box::pin(std::future::poll_fn(move |context| {
            if std::mem::take(&mut first) {
                context.waker().wake_by_ref();
                std::task::Poll::Pending
            } else {
                std::task::Poll::Ready(Ok(()))
            }
        }))
    }

    #[test]
    fn borrowed_mat_batch_roots_later_entries_before_first_preflight_yield() {
        runmat_gc::gc_test_context(|| {
            let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
                RuntimeExecutionService::new().with_cpu_task_turn(
                    CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
                    one_pending_turn,
                ),
            ));
            let active = runtime.enter();
            let setup = runmat_gc::gc_allocate_rooted(Value::Object(
                runmat_value::ObjectInstance::new("MatBatchRootFixture"),
            ))
            .unwrap();
            let target = setup.handle();
            let entries = [
                ("first".into(), Value::Num(1.0)),
                (
                    "later".into(),
                    Value::HandleObject(runmat_value::HandleRef {
                        class_name: "MatBatchRootFixture".into(),
                        valid: true,
                        target,
                    }),
                ),
            ];
            let mut future = Box::pin(encode_workspace_to_mat_bytes(&entries));
            drop(active);
            setup.unroot().unwrap();
            assert!(matches!(
                crate::builtins::io::mat::tests::receipt::poll_once(future.as_mut()),
                std::task::Poll::Pending
            ));
            runmat_gc::gc_collect_major().unwrap();
            assert!(runmat_gc::gc_clone_value(&target).is_ok());
            drop(future);
            runmat_gc::gc_collect_major().unwrap();
            assert!(runmat_gc::gc_clone_value(&target).is_err());
        });
    }

    #[test]
    fn revoked_mat_allocation_owner_cannot_publish_after_an_encoding_yield() {
        use crate::builtins::io::mat::tests::receipt::{poll_once, PendingWriteFs};
        use crate::context::{
            host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeContext,
            RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
        };
        use std::{path::PathBuf, rc::Rc};

        struct Finite(ManagedHostEffectLedger);
        impl RuntimeParallelService for Finite {
            fn supports(&self, _: ParallelCapability) -> bool {
                false
            }
            fn placement_resources(&self) -> RuntimeParallelResources {
                let snapshot = self.0.snapshot();
                RuntimeParallelResources {
                    memory_available_bytes: Some(snapshot.free_bytes()),
                    epoch: snapshot.epoch,
                    ..Default::default()
                }
            }
            fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
                Some(self.0.clone())
            }
        }

        let _state = crate::builtins::io::mat::tests::state_guard();
        let ledger = ManagedHostEffectLedger::new(8 << 20);
        let runtime =
            RuntimeContext::new(Rc::new(RuntimeExecutionService::new().with_cpu_task_turn(
                CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(4096).unwrap()),
                one_pending_turn,
            )))
            .with_service_ports(
                RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
            );
        let filesystem = Arc::new(PendingWriteFs::new("/mat"));
        let _provider = runmat_filesystem::replace_provider(filesystem.clone());
        runmat_filesystem::set_current_dir("/mat").unwrap();
        let path =
            super::super::authority::MatFsPath::capture(PathBuf::from("/mat/never-published.mat"))
                .unwrap();
        let preflight = MatDeferredPreflight::capture(Some(&runtime)).unwrap();
        let mut cooperation = MatCodecCooperation::new(
            Some(&runtime),
            Some(&path),
            "save",
            &runmat_builtins::SAVE_ERROR_IO,
        )
        .with_allocation_liveness(&preflight);
        let vars = [MatVar {
            name: "large".into(),
            array: MatArray {
                class: MatClass::Double,
                dims: vec![1, 131_072],
                data: MatData::Numeric {
                    real: NumericStorage::F64(vec![2.0; 131_072]),
                    imag: None,
                },
            },
        }];
        let mut future = Box::pin(write_mat_file(
            &path,
            &vars,
            MatEncodingOwner::Save,
            &mut cooperation,
        ));
        assert!(matches!(
            poll_once(future.as_mut()),
            std::task::Poll::Pending
        ));
        assert_eq!(
            filesystem.writes(),
            0,
            "the encoder yielded before publication"
        );
        ledger.revoke();
        let error = block_on(future).unwrap_err();
        assert!(error.message().contains("MAT serialization"));
        assert_eq!(filesystem.writes(), 0);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn utf16_char_geometry_and_typed_missing_admission_are_explicit() {
        let array = block_on(convert_value(Value::String("A😀".into()))).expect("encode text");
        assert_eq!(array.dims, vec![1, 3]);
        let MatData::StringRow { data } = array.data else {
            panic!("text must become MAT char data");
        };
        assert_eq!(data, vec![0x0041, 0xd83d, 0xde00]);
        for text in ["<missing>", "<MISSING>", ""] {
            assert!(block_on(convert_value(Value::String(text.into()))).is_ok());
        }
        assert!(block_on(convert_value(Value::String(
            runmat_value::StringElement::Missing
        )))
        .is_err());
        let array = StringArray::from_elements_unbounded(
            vec!["literal".into(), runmat_value::StringElement::Missing],
            vec![1, 2],
        )
        .unwrap();
        assert!(block_on(convert_value(Value::StringArray(array))).is_err());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn unicode_char_row_expands_mat_unit_geometry_without_truncation() {
        let source = CharArray::new_row("A😀");
        let array = block_on(convert_value(Value::CharArray(source)))
            .expect("Unicode char row has representable MAT geometry");
        assert_eq!(array.dims, vec![1, 3]);
        let MatData::Char { data } = array.data else {
            panic!("expected character payload");
        };
        assert_eq!(data, vec![0x0041, 0xd83d, 0xde00]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn multidimensional_char_array_preserves_utf16_units_and_column_major_layout() {
        let source = CharArray::from_code_units(
            vec![
                runmat_value::Utf16CodeUnit::from_raw(0xD83D),
                runmat_value::Utf16CodeUnit::from_raw(0xDE00),
                runmat_value::Utf16CodeUnit::from_raw(b'x' as u16),
                runmat_value::Utf16CodeUnit::from_raw(0xD800),
            ],
            2,
            2,
        )
        .expect("rectangular UTF-16 units");
        let array = block_on(convert_value(Value::CharArray(source)))
            .expect("raw UTF-16 geometry is directly representable in MAT");
        assert_eq!(array.dims, vec![2, 2]);
        let MatData::Char { data } = array.data else {
            panic!("expected character payload");
        };
        assert_eq!(data, vec![0xD83D, b'x' as u16, 0xDE00, 0xD800]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn matfile_encoding_uses_owning_error_identity() {
        let error = block_on(convert_value_with_cooperation(
            Value::output_list(Vec::new()),
            MatEncodingOwner::MatFile,
            None,
        ))
        .expect_err("MAT-file assignment rejects unsupported payload");
        assert_eq!(error.identifier(), Some("RunMat:matfile:Unsupported"));
        assert!(error.message().starts_with("matfile:"));

        for sparse in [
            runmat_value::SparseTensor::new_complex(1, 1, vec![0, 1], vec![0], vec![(1.0, 2.0)])
                .unwrap(),
            runmat_value::SparseTensor::new_complex_f32(
                1,
                1,
                vec![0, 1],
                vec![0],
                vec![(1.0, 2.0)],
            )
            .unwrap(),
        ] {
            for (owner, expected) in [
                (MatEncodingOwner::Save, "RunMat:save:Unsupported"),
                (MatEncodingOwner::MatFile, "RunMat:matfile:Unsupported"),
            ] {
                let error = block_on(convert_value_with_cooperation(
                    Value::SparseTensor(sparse.clone()),
                    owner,
                    None,
                ))
                .expect_err("unsupported sparse complex storage must not panic");
                assert_eq!(error.identifier(), Some(expected));
            }
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[cfg_attr(not(target_arch = "wasm32"), test)]
    fn numeric_low_rank_shapes_use_mat_canonical_dimensions_without_losing_storage_class() {
        let rank_zero =
            runmat_value::Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX]), Vec::new())
                .expect("rank-zero uint64");
        let encoded = block_on(convert_value(Value::Tensor(rank_zero))).expect("encode uint64");
        assert_eq!(encoded.class, MatClass::UInt64);
        assert_eq!(encoded.dims, vec![1, 1]);
        let MatData::Numeric { real, imag: None } = encoded.data else {
            panic!("expected real numeric MAT payload");
        };
        assert_eq!(real, NumericStorage::U64(vec![u64::MAX]));

        let rank_one =
            runmat_value::ComplexTensor::from_f32(vec![(1.25, -2.5), (3.5, 4.75)], vec![2])
                .expect("rank-one complex single");
        let encoded =
            block_on(convert_value(Value::ComplexTensor(rank_one))).expect("encode complex single");
        assert_eq!(encoded.class, MatClass::Single);
        assert_eq!(encoded.dims, vec![1, 2]);
        let MatData::Numeric {
            real,
            imag: Some(imag),
        } = encoded.data
        else {
            panic!("expected complex numeric MAT payload");
        };
        assert_eq!(real, NumericStorage::F32(vec![1.25, 3.5]));
        assert_eq!(imag, NumericStorage::F32(vec![-2.5, 4.75]));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn nested_string_cells_cancel_between_elements_without_result() {
        let cancellation = CancellationSource::new();
        let turns = Arc::new(AtomicUsize::new(0));
        let observed = turns.clone();
        let budget = CpuCooperationBudget::with_test_turn(
            CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(1).unwrap()),
            cancellation.token(),
            move || {
                let turn = observed.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    if turn == 0 {
                        Ok(())
                    } else {
                        Err(ExecutionServiceError::Cancelled)
                    }
                })
            },
        );
        let mut cooperation =
            MatCodecCooperation::with_budget(budget, "save", &runmat_builtins::SAVE_ERROR_IO);
        let strings = Value::StringArray(
            StringArray::new(
                vec!["first".into(), "second".into(), "third".into()],
                vec![1, 3],
            )
            .expect("string row fixture"),
        );
        let error = block_on(convert_value_with_cooperation(
            strings,
            MatEncodingOwner::Save,
            Some(&mut cooperation),
        ))
        .expect_err("cancellation before later nested entries");
        assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
        assert_eq!(turns.load(Ordering::SeqCst), 2);
        assert!(!cancellation.token().is_cancelled());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn nested_resident_gather_is_cancelled_while_provider_download_is_pending() {
        use crate::builtins::io::mat::tests::pending_provider::PendingDownloadProvider;
        use runmat_execution::CancellationReason;

        let _state = crate::builtins::io::mat::tests::state_guard();
        let owner = Box::leak(Box::new(PendingDownloadProvider::new()));
        let _gpu = runmat_accelerate_api::ThreadProviderGuard::set(Some(owner));
        let value = Value::Cell(
            runmat_value::CellArray::new(vec![Value::GpuTensor(owner.resident())], 1, 1)
                .expect("nested resident payload"),
        );
        let cancellation = CancellationSource::new();
        let budget = CpuCooperationBudget::with_test_turn(
            CpuCooperationPolicy::WorkQuantum(NonZeroU64::new(4096).unwrap()),
            cancellation.token(),
            || Box::pin(async { Ok(()) }),
        );
        let mut cooperation =
            MatCodecCooperation::with_budget(budget, "save", &runmat_builtins::SAVE_ERROR_IO);
        let mut future = Box::pin(convert_value_with_cooperation(
            value,
            MatEncodingOwner::Save,
            Some(&mut cooperation),
        ));
        assert!(matches!(
            crate::builtins::io::mat::tests::receipt::poll_once(future.as_mut()),
            std::task::Poll::Pending
        ));
        assert_eq!(owner.requests(), 1);
        cancellation.cancel(CancellationReason::User);
        let error = block_on(future).expect_err("nested provider gather must cancel");
        assert_eq!(error.identifier(), Some("RunMat:Cancelled"));
        assert_eq!(owner.abandoned(), 1);
    }
}
