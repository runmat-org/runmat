use super::*;
use crate::class_registry::{register_class, RuntimeClass};
use runmat_value::ObjectInstance;
use std::error::Error;

#[test]
fn data_errors_preserve_gc_source_and_admission_phase() {
    let cause = runmat_gc::GcError::OutOfMemory("event data fixture".into());
    let error = EventDataError::Allocation(cause);
    assert!(!error.is_admission_failure());
    assert!(error
        .source()
        .and_then(|source| source.downcast_ref::<runmat_gc::GcError>())
        .is_some());
    let runtime = crate::build_runtime_error("event data allocation failed")
        .with_identifier("RunMat:NotifyArgumentLifetime")
        .with_source(error)
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build();
    assert!(runtime
        .source()
        .and_then(|source| source.downcast_ref::<EventDataError>())
        .and_then(Error::source)
        .and_then(|source| source.downcast_ref::<runmat_gc::GcError>())
        .is_some());
    assert!(EventDataError::InvalidPayload.is_admission_failure());
}

#[test]
fn standard_data_identity_and_subclass_admission() {
    let name = ClassIdentity::from("EventDataDerivedSourceTest");
    register_class(RuntimeClass {
        display: None,
        name: name.clone(),
        parent: Some(standard::EVENT_DATA.owned()),
        properties: Default::default(),
        methods: Default::default(),
        events: Default::default(),
    });
    let derived = runmat_value::HandleRef {
        class_name: name.into(),
        target: runmat_gc::gc_allocate(Value::Object(ObjectInstance::new(
            "EventDataDerivedSourceTest",
        )))
        .expect("derived data"),
        valid: true,
    };
    assert!(is_event_data_value(&Value::HandleObject(derived)));
    assert!(!is_event_data_value(&Value::Object(ObjectInstance::new(
        standard::EVENT_DATA.owned(),
    ))));
    assert!(!is_event_data_value(&Value::Num(1.0)));
    let mismatched = Value::HandleObject(runmat_value::HandleRef {
        class_name: standard::EVENT_DATA.owned().into(),
        target: runmat_gc::gc_allocate(Value::Object(ObjectInstance::new("ForgedData")))
            .expect("forged object"),
        valid: true,
    });
    assert!(!is_event_data_value(&mismatched));
}

#[test]
fn default_data_binds_actual_source_and_event_name() {
    let source_name = ClassIdentity::from("EventDataSourceTest");
    let source = Value::HandleObject(runmat_value::HandleRef {
        class_name: source_name.clone().into(),
        target: runmat_gc::gc_allocate(Value::Object(ObjectInstance::new(source_name)))
            .expect("source"),
        valid: true,
    });
    let data = default_event_data(&source, "Changed").expect("default event data");
    assert!(is_event_data_value(data.value()));
    let Value::HandleObject(handle) = data.value() else {
        panic!("EventData must be a handle object");
    };
    runmat_gc::gc_with_value(&handle.target, |value| {
        let Value::Object(object) = value else {
            panic!("EventData target must be an object");
        };
        assert_eq!(object.property("Source"), Some(&source));
        assert_eq!(
            object.property("EventName"),
            Some(&Value::CharArray(CharArray::new_row("Changed")))
        );
    })
    .expect("live event data");
    assert!(default_event_data(&Value::Num(1.0), "Changed").is_err());
    assert!(prepare_event_data(&source, "Changed", Some(Value::Num(1.0))).is_err());
    let reused = prepare_event_data(&source, "Again", Some(Value::HandleObject(handle.clone())))
        .expect("valid supplied data");
    let Value::HandleObject(handle) = reused.value() else {
        panic!("supplied data remains a handle");
    };
    runmat_gc::gc_with_value(&handle.target, |value| {
        let Value::Object(object) = value else {
            panic!("supplied data target");
        };
        assert_eq!(object.property("Source"), Some(&source));
        assert_eq!(
            object.property("EventName"),
            Some(&Value::CharArray(CharArray::new_row("Again")))
        );
    })
    .expect("live supplied data");
}
