use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use runmat_value::{
    zoned_datetime::ZonedArray, IntValue, IntegerStorage, NumericScalar, StringElement,
};
use std::rc::Rc;

struct Finite(ManagedHostEffectLedger);

impl RuntimeParallelService for Finite {
    fn supports(&self, _: ParallelCapability) -> bool {
        false
    }

    fn placement_resources(&self) -> RuntimeParallelResources {
        let state = self.0.snapshot();
        RuntimeParallelResources {
            memory_available_bytes: Some(state.free_bytes()),
            epoch: state.epoch,
            ..Default::default()
        }
    }

    fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
        Some(self.0.clone())
    }
}

fn runtime(ledger: &ManagedHostEffectLedger) -> RuntimeContext {
    RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(
            RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
        )
}

fn measure(fragments: &[Value]) -> ColumnRows {
    let (layout, _) = ColumnRows::read(&fragments[0]).unwrap();
    for fragment in &fragments[1..] {
        let (observed, _) = ColumnRows::read(fragment).unwrap();
        assert!(observed == layout);
    }
    layout
}

fn category_fragment(names: &[&str], codes: Tensor, ordinal: bool, protected: bool) -> Value {
    let mut object =
        runmat_value::UnboundedObjectBuilder::with_property_capacity(CATEGORICAL_CLASS, 4);
    let dictionary = StringArray::from_elements_unbounded(
        names
            .iter()
            .map(|name| StringElement::text(*name))
            .collect(),
        vec![1, names.len()],
    )
    .unwrap();
    for (name, value) in [
        ("Codes", Value::Tensor(codes)),
        ("Categories", Value::StringArray(dictionary)),
        ("Ordinal", Value::Bool(ordinal)),
        ("Protected", Value::Bool(protected)),
    ] {
        object.insert(name.into(), value);
    }
    Value::Object(object.finish())
}

#[test]
fn measured_categorical_columns_use_real_row_append_and_retire() {
    futures::executor::block_on(async {
        let ledger = ManagedHostEffectLedger::new(1 << 20);
        let runtime = runtime(&ledger);
        let allocation = CapturedHostAllocation::capture(&runtime).unwrap();
        let first_codes = Tensor::new_integer(IntegerStorage::U8(vec![2, 1]), vec![2, 1]).unwrap();
        let second_codes = Tensor::new(vec![1.0, f64::NAN, 2.0, 2.0], vec![2, 2]).unwrap();
        let first = category_fragment(&["β", "red"], first_codes, false, false);
        let second = category_fragment(
            &["green", "red"],
            Tensor::new(vec![1.0, f64::NAN, 2.0], vec![3, 1]).unwrap(),
            false,
            false,
        );
        let mut union = ArrayRowAppend::new(&runtime, &allocation, &first).unwrap();
        union.observe(&runtime, &allocation, &first).await.unwrap();
        union.observe(&runtime, &allocation, &second).await.unwrap();
        // Suffix evaluation can discard all observations in the first batch;
        // the real column owner still publishes its dictionary entries.
        let result = union
            .finish(&runtime, &allocation, vec![second])
            .await
            .unwrap();
        let Value::Object(object) = &result else {
            panic!("categorical result");
        };
        let Some(Value::StringArray(dictionary)) = object.property("Categories") else {
            panic!("categorical dictionary");
        };
        assert_eq!(
            dictionary
                .data()
                .iter()
                .map(StringElement::as_str)
                .collect::<Vec<_>>(),
            [Some("β"), Some("red"), Some("green")]
        );
        let Some(Value::Tensor(codes)) = object.property("Codes") else {
            panic!("typed observation codes");
        };
        assert_eq!(codes.shape(), &[3, 1]);
        assert_eq!(codes.numeric_value_at(0), Some(NumericScalar::F64(3.0)));
        assert!(matches!(codes.numeric_value_at(1), Some(NumericScalar::F64(n)) if n.is_nan()));
        assert_eq!(codes.numeric_value_at(2), Some(NumericScalar::F64(2.0)));
        assert!(ledger.snapshot().live_claimed_bytes > 0);
        drop((result, union));
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

        for ordinal in [false, true] {
            let original =
                category_fragment(&["red", "green"], second_codes.clone(), ordinal, true);
            let reordered =
                category_fragment(&["green", "red"], second_codes.clone(), ordinal, true);
            let mut plan = ArrayRowAppend::new(&runtime, &allocation, &original).unwrap();
            plan.observe(&runtime, &allocation, &original)
                .await
                .unwrap();
            assert_eq!(
                plan.observe(&runtime, &allocation, &reordered)
                    .await
                    .is_err(),
                ordinal
            );
            let second = if ordinal { original.clone() } else { reordered };
            let output = plan
                .finish(&runtime, &allocation, vec![original, second])
                .await
                .unwrap();
            let Value::Object(output) = output else {
                panic!("protected column")
            };
            assert_eq!(output.property("Ordinal"), Some(&Value::Bool(ordinal)));
            assert_eq!(output.property("Protected"), Some(&Value::Bool(true)));
            let Some(Value::Tensor(codes)) = output.property("Codes") else {
                panic!("matrix codes");
            };
            assert_eq!(codes.shape(), &[4, 2]);
            assert_eq!(codes.numeric_value_at(0), Some(NumericScalar::F64(1.0)));
            assert_eq!(
                codes.numeric_value_at(2),
                Some(NumericScalar::F64(if ordinal { 1.0 } else { 2.0 }))
            );
            assert_eq!(
                codes.numeric_value_at(6),
                Some(NumericScalar::F64(if ordinal { 2.0 } else { 1.0 }))
            );
            drop((output, plan));
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        }
    });
}

fn instant(seconds: i64, nanos: u32) -> Value {
    use runmat_types::standard;
    let mut object =
        runmat_value::UnboundedObjectBuilder::with_property_capacity(standard::DATETIME, 4);
    object.insert(
        standard::DATETIME_INSTANT_SECONDS_PROPERTY.to_owned(),
        Value::Int(IntValue::I64(seconds)),
    );
    object.insert(
        standard::DATETIME_INSTANT_NANOS_PROPERTY.to_owned(),
        Value::Int(IntValue::U32(nanos)),
    );
    object.insert(
        standard::DATETIME_TIME_ZONE_PROPERTY.to_owned(),
        Value::string("UTC"),
    );
    object.insert("Format".into(), Value::string("yyyy-MM-dd HH:mm:ss"));
    Value::Object(object.finish())
}

#[test]
fn measured_parquet_column_fragments_fund_exact_typed_assembly_and_retire() {
    let ids = vec![
        Value::Int(IntValue::U64(u64::MAX)),
        Value::Int(IntValue::U64(9_007_199_254_740_993)),
    ];
    let flags = vec![Value::Bool(true), Value::Bool(false)];
    let label = Value::string("発車");
    let labels = vec![
        label.clone(),
        Value::String(StringElement::Missing),
        Value::string("<missing>"),
    ];
    let times = vec![
        instant(-1, 999_999_999),
        instant(0, 1_000_000_000),
        instant(0, 7),
    ];
    // Inputs are independently held and measured before the finite stage.
    let ids_layout = measure(&ids);
    let flags_layout = measure(&flags);
    let labels_layout = measure(&labels);
    let times_layout = measure(&times);
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let selected = runtime(&ledger);
    let allocation = CapturedHostAllocation::capture(&selected).unwrap();
    let ids = ids_layout.finish(&selected, &allocation, ids).unwrap();
    let flags = flags_layout.finish(&selected, &allocation, flags).unwrap();
    let labels = labels_layout
        .finish(&selected, &allocation, labels)
        .unwrap();
    let times = times_layout.finish(&selected, &allocation, times).unwrap();
    let Value::Tensor(ids_column) = &ids else {
        panic!("typed UInt64 column")
    };
    assert_eq!(ids_column.shape(), &[2, 1]);
    assert_eq!(
        ids_column.numeric_value_at(0),
        Some(NumericScalar::U64(u64::MAX))
    );
    assert_eq!(
        ids_column.numeric_value_at(1),
        Some(NumericScalar::U64(9_007_199_254_740_993))
    );
    let Value::LogicalArray(flags_column) = &flags else {
        panic!("logical column")
    };
    assert_eq!(flags_column.shape.as_slice(), &[2, 1]);
    assert_eq!(flags_column.data.as_slice(), &[1, 0]);
    let Value::StringArray(labels_column) = &labels else {
        panic!("retained string column")
    };
    assert_eq!(labels_column.shape(), &[3, 1]);
    assert!(labels_column.data()[0].has_retained_claim());
    assert_eq!(labels_column.data()[0].as_str(), Some("発車"));
    assert!(labels_column.data()[1].is_missing());
    assert_eq!(labels_column.data()[2].as_str(), Some("<missing>"));
    let Value::Object(times_column) = &times else {
        panic!("retained zoned datetime column")
    };
    let instants = ZonedArray::from_object(times_column).unwrap().unwrap();
    assert_eq!(instants.shape(), &[3, 1]);
    assert_eq!(instants.at(0).unwrap().unwrap().parts(), (-1, 999_999_999));
    assert_eq!(instants.at(1).unwrap(), None);
    assert_eq!(instants.at(2).unwrap().unwrap().parts(), (0, 7));
    assert_eq!(instants.zone(), "UTC");
    assert!(ledger.snapshot().live_claimed_bytes > 0);
    drop((ids, flags, labels, times));
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let tiny = ManagedHostEffectLedger::new(8);
    let denied = runtime(&tiny);
    let bounded = CapturedHostAllocation::capture(&denied).unwrap();
    assert!(labels_layout
        .finish(&denied, &bounded, vec![label.clone(), label.clone()])
        .is_err());
    assert_eq!(tiny.snapshot().live_reserved_bytes, 0);
    let Value::String(original) = label else {
        panic!("original input")
    };
    assert!(!original.has_retained_claim());

    #[cfg(not(target_arch = "wasm32"))]
    futures::executor::block_on(verify_in_place_pinned_range(
        &ledger, &selected, &tiny, &denied,
    ));
}

#[cfg(not(target_arch = "wasm32"))]
async fn verify_in_place_pinned_range(
    ledger: &ManagedHostEffectLedger,
    selected: &RuntimeContext,
    tiny: &ManagedHostEffectLedger,
    denied: &RuntimeContext,
) {
    use crate::builtins::table::import::read_admitted_range;
    use runmat_filesystem::{
        pinned::{InputManifest, PinnedContent, PinnedEntry, PinnedFsProvider},
        workspace::streaming::MAX_WORKSPACE_HOST_PART_BYTES,
        CapturedReadScope, FsProvider, MemoryFsProvider, SelectedPinnedInputView,
    };
    use std::{error::Error, io::ErrorKind, path::Path, sync::Arc};

    let _lock = runmat_filesystem::provider_override_lock();
    let _heap = runmat_gc::gc_test_guard();
    let base = Arc::new(MemoryFsProvider::new());
    let _installed = runmat_filesystem::replace_provider(base.clone());
    let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
    let bytes: Vec<u8> = (0..MAX_WORKSPACE_HOST_PART_BYTES + 29)
        .map(|offset| (offset % 251) as u8)
        .collect();
    let path = Path::new("/measured-parquet-range.parquet");
    let version_id = base.publish_output(path, &bytes, None).await.unwrap();
    let input = Arc::new(
        PinnedFsProvider::new(
            base.clone(),
            InputManifest {
                snapshot_id: "measured-parquet-range".into(),
                entries: vec![PinnedEntry {
                    path: path.to_str().unwrap().to_owned(),
                    content: PinnedContent::File {
                        version_id,
                        size: bytes.len() as u64,
                    },
                }],
            },
        )
        .unwrap(),
    );
    let pinned = scope.pinned(input).unwrap();
    pinned
        .run(async {
            let view = SelectedPinnedInputView::capture().unwrap();
            let file = view.file(path).await.unwrap();
            let range = 4..(bytes.len() - 8) as u64;
            let allocation = CapturedHostAllocation::capture(selected).unwrap();
            let stored = read_admitted_range(selected, &allocation, &file, &range, &|| Ok(()))
                .await
                .unwrap();
            assert_eq!(&*stored, &bytes[4..bytes.len() - 8]);
            assert!(ledger.snapshot().live_claimed_bytes >= (range.end - range.start));
            drop(stored);
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

            // A funded physical range does not authorize either public
            // readall spelling to enter the stock Arrow decoder.
            let datastore = crate::call_builtin_async_in_context(
                selected,
                "parquetDatastore",
                &[Value::from("measured-parquet-range.parquet")],
            )
            .await
            .unwrap();
            let Value::HandleObject(handle) = datastore.value() else {
                panic!("selected Parquet datastore handle");
            };
            let target = handle.target;
            assert!(ledger.snapshot().live_claimed_bytes > 0);
            let arguments = [datastore.value().clone()];
            let function = crate::call_builtin_async_in_context(selected, "readall", &arguments)
                .await
                .unwrap_err();
            let method =
                crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
                    selected,
                    datastore.value().clone(),
                    "readall".into(),
                    Vec::new(),
                    1,
                    None,
                    None,
                )
                .await
                .unwrap_err();
            for refused in [function, method] {
                assert_eq!(
                    refused.identifier(),
                    Some("RunMat:readall:ManagedUnsupported")
                );
            }
            drop((arguments, datastore));
            // The handle's descriptor owns charged storage in the GC heap.
            // Dropping the Rust roots makes it collectible; it does not retire
            // that storage before collection.
            runmat_gc::gc_collect_major().unwrap();
            assert!(runmat_gc::gc_clone_value(&target).is_err());
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

            // Retire the original revision while retaining the manifest. A
            // provider read would now give NotFound, but the small permit must
            // refuse first. The sufficient permit exercises that exact I/O
            // refusal and refunds the capacity it reserved before the attempt.
            base.write(path, &bytes).await.unwrap();
            let limited = CapturedHostAllocation::capture(denied).unwrap();
            let refusal = read_admitted_range(denied, &limited, &file, &range, &|| Ok(()))
                .await
                .err()
                .expect("range exceeds finite capacity");
            assert!(Error::source(&refusal)
                .and_then(|cause| cause.downcast_ref::<HostAllocationError>())
                .is_some_and(|cause| cause.is_capacity_denial()));
            assert_eq!(tiny.snapshot().live_reserved_bytes, 0);
            let missing = read_admitted_range(selected, &allocation, &file, &range, &|| Ok(()))
                .await
                .err()
                .expect("retired pinned revision");
            assert_eq!(
                Error::source(&missing)
                    .and_then(|cause| cause.downcast_ref::<std::io::Error>())
                    .map(std::io::Error::kind),
                Some(ErrorKind::NotFound),
            );
            assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        })
        .await
        .unwrap();
}
