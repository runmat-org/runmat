use super::*;

#[test]
fn serialized_origin_is_exact_and_fits_target_pointer_width() {
    let max_native = u64::try_from(usize::MAX).expect("supported target width");
    let admitted = max_native.min(MAX_EXACT_SOURCE_ORIGIN);
    let mut builder = runmat_value::UnboundedObjectBuilder::new(DELIMITED_IMPORT_CLASS);
    builder.insert(SOURCE_ORIGIN.into(), Value::Num(admitted as f64));
    let object = builder.finish();
    let decoded = ImportOptions::decode(None, &Value::Object(object.clone()))
        .expect("admitted metadata")
        .expect("import options object");
    assert_eq!(
        decoded.source_origin(),
        Some(usize::try_from(admitted).unwrap())
    );

    if admitted < MAX_EXACT_SOURCE_ORIGIN {
        let mut builder = object
            .into_unbounded_builder()
            .expect("ordinary test object has no admitted aliases");
        builder.insert(SOURCE_ORIGIN.into(), Value::Num((admitted + 1) as f64));
        let object = builder.finish();
        assert!(ImportOptions::decode(None, &Value::Object(object)).is_err());
    }
}

#[test]
fn unrecorded_and_explicit_zero_origins_remain_distinct_on_round_trip() {
    let legacy = ImportOptions::from_legacy(StructValue::new()).unwrap();
    assert_eq!(legacy.source_origin(), None);
    let legacy_value = legacy.to_value(None).unwrap();
    assert_eq!(
        ImportOptions::decode(None, &legacy_value)
            .unwrap()
            .unwrap()
            .source_origin(),
        None
    );

    let detected = ImportOptions::from_detected(StructValue::new(), 0).unwrap();
    let detected_value = detected.to_value(None).unwrap();
    assert_eq!(
        ImportOptions::decode(None, &detected_value)
            .unwrap()
            .unwrap()
            .source_origin(),
        Some(0)
    );
}
