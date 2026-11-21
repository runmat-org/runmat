use super::*;
use crate::context::{
    host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
    RuntimeParallelService, RuntimeServicePorts,
};
use runmat_value::{zoned_datetime::ZonedArray, IntValue, NumericScalar, StringElement};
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
}
