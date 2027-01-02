use super::capabilities::{
    DATETIME_CLASS, DEFAULT_DATETIME_FORMAT, DEFAULT_DATE_FORMAT, FORMAT_FIELD,
    MAX_DATESHIFT_DAY_OCCURRENCE, SECONDS_PER_DAY,
};
use super::*;
use super::{
    business_day_builtins::*, calendar_duration_builtins::*, component_builtins::*,
    dateshift_builtin::*, legacy_builtins::*, operators::*,
};
use runmat_builtins::{BuiltinIntegerInputAvailability, DATESHIFT_INTEGER_INPUTS};

#[path = "tests/second_dateshift.rs"]
mod second_dateshift;

#[path = "tests/cooperation.rs"]
mod cooperation;

#[test]
fn unary_calendar_duration_negates_both_components_without_changing_geometry() {
    use crate::unary_arithmetic::{evaluate, UnaryArithmeticOperation};
    use futures::executor::block_on;
    for shape in [vec![2, 1], vec![2], vec![0, 2]] {
        let empty = shape[0] == 0;
        let months = if empty { vec![] } else { vec![1.0, -2.0] };
        let days = if empty { vec![] } else { vec![3.25, -4.5] };
        let input = calendar_duration_object_from_tensors(
            None,
            Tensor::new(months.clone(), shape.clone()).unwrap(),
            Tensor::new(days.clone(), shape.clone()).unwrap(),
        )
        .unwrap();
        for (operation, sign) in [
            (UnaryArithmeticOperation::Plus, 1.0),
            (UnaryArithmeticOperation::Minus, -1.0),
        ] {
            let output = block_on(evaluate(operation, input.clone())).unwrap();
            assert!(is_calendar_duration_object(&output));
            let (out_months, out_days) = calendar_duration_tensors_from_value(&output).unwrap();
            assert_eq!(out_months.shape(), shape);
            assert_eq!(out_days.shape(), shape);
            assert_eq!(
                out_months.materialize_f64(),
                months.iter().map(|value| sign * value).collect::<Vec<_>>()
            );
            assert_eq!(
                out_days.materialize_f64(),
                days.iter().map(|value| sign * value).collect::<Vec<_>>()
            );
        }
    }
}

async fn datetime_subsref(
    obj: Value,
    kind: String,
    payload: Value,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    let subscript = crate::object::indexing::standard_substruct_fixture_from_parts(&kind, payload)?;
    super::operators::datetime_subsref(None, obj, subscript).await
}

async fn datetime_subsasgn(
    obj: Value,
    kind: String,
    payload: Value,
    rhs: Value,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    let subscript = crate::object::indexing::standard_substruct_fixture_from_parts(&kind, payload)?;
    super::operators::datetime_subsasgn(None, obj, subscript, rhs).await
}

async fn datetime_builtin(args: Vec<Value>) -> crate::BuiltinResult<Value> {
    super::constructor_builtin::datetime_builtin_source(None, args).await
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn owned_clock_drives_current_relative_and_timezone_calendar_consumers() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::context::{DeterministicTimingService, RuntimeContext, RuntimeServicePorts};
    use crate::execution::RuntimeExecutionService;
    use runmat_execution::{cancellation::CancellationSource, host::NativeClockInputs};
    use std::rc::Rc;
    let cancellation = CancellationSource::new();
    let clock = Rc::new(
        DeterministicTimingService::new(
            NativeClockInputs {
                schema_version: runmat_execution::host::NATIVE_CLOCK_INPUTS_SCHEMA_VERSION,
                initial_monotonic_nanos: 0,
                initial_wall_unix_seconds: 1_700_000_000,
                initial_wall_nanosecond: 0,
                read_step_nanos: 1_000_000_000,
                local_offset_seconds: 19_800,
                process_cpu: None,
            },
            cancellation.token(),
        )
        .unwrap(),
    );
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_timing(clock));
    let expected = NaiveDate::from_ymd_opt(2023, 11, 15)
        .unwrap()
        .and_hms_opt(3, 43, 20)
        .unwrap();
    assert_eq!(
        now_builtin(Some(runtime.clone())).unwrap(),
        Value::Num(datenum_from_naive(expected))
    );
    let Value::Tensor(vector) = futures::executor::block_on(datevec_builtin(
        Some(runtime.clone()),
        Value::from("now"),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .unwrap() else {
        panic!("expected calendar vector")
    };
    let components = vector.materialize_f64();
    assert_eq!(&components[..5], &[2023.0, 11.0, 15.0, 3.0, 43.0]);
    assert!((components[5] - 21.0).abs() < 0.0001);
    let object = futures::executor::block_on(super::constructor_builtin::datetime_builtin_source(
        Some(runtime.clone()),
        vec![Value::from("2023-11-14T22:13:20Z")],
    ))
    .unwrap();
    assert_eq!(
        serials_from_datetime_value(&object)
            .unwrap()
            .materialize_f64(),
        vec![datenum_from_naive(expected)]
    );
    assert_eq!(
        current_naive_local(Some(&runtime)).unwrap(),
        expected + Duration::seconds(2),
        "timezone interpretation must not advance current time"
    );
    for (text, seconds, nanos) in [
        ("1969-12-31T23:59:00Z", -60, 0),
        ("2016-12-31T23:59:60.5Z", 1_483_228_799, 1_500_000_000),
    ] {
        let instant =
            crate::context::RuntimeCalendarInstant::from_unix_timestamp(seconds, nanos).unwrap();
        let local = instant.at_fixed_offset(19_800).unwrap();
        let object =
            futures::executor::block_on(super::constructor_builtin::datetime_builtin_source(
                Some(runtime.clone()),
                vec![Value::from(text)],
            ))
            .expect("signed and leap RFC3339 values retain owned calendar conversion");
        assert_eq!(
            serials_from_datetime_value(&object)
                .unwrap()
                .materialize_f64(),
            vec![datenum_from_naive(local)]
        );
    }
    let midnight = expected.date().and_hms_opt(0, 0, 0).unwrap();
    let serial = datenum_from_naive(midnight);
    assert_eq!(
        today_builtin(Some(runtime.clone()), builtin_arguments(vec![])).unwrap(),
        Value::Num(serial)
    );
    assert_eq!(
        today_builtin(
            Some(runtime.clone()),
            builtin_arguments(vec![Value::from("datenum")])
        )
        .unwrap(),
        Value::Num(serial)
    );
    let datetime = today_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![Value::CharArray(CharArray::new_row("datetime"))]),
    )
    .unwrap();
    assert!(is_datetime_object(&datetime));
    assert_eq!(
        serials_from_datetime_value(&datetime)
            .unwrap()
            .materialize_f64(),
        vec![serial]
    );
    assert_eq!(
        current_naive_local(Some(&runtime)).unwrap(),
        expected + Duration::seconds(6),
        "each today form consumes exactly one calendar read"
    );
    for options in [
        vec![Value::from("unsupported")],
        vec![Value::Num(1.0)],
        vec![Value::from("datenum"), Value::from("datetime")],
    ] {
        assert!(today_builtin(Some(runtime.clone()), builtin_arguments(options)).is_err());
    }
    assert_eq!(
        current_naive_local(Some(&runtime)).unwrap(),
        expected + Duration::seconds(7),
        "invalid today options are rejected before reading the clock"
    );
    {
        let _active = runtime.enter();
        let _two_outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        let error = date_builtin(Some(runtime.clone())).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:date:TooManyOutputs"));
    }
    assert_eq!(
        date_builtin(Some(runtime.clone())).unwrap(),
        Value::CharArray(CharArray::new_row("15-Nov-2023"))
    );
    assert_eq!(
        current_naive_local(Some(&runtime)).unwrap(),
        expected + Duration::seconds(9),
        "a valid date call reads the clock once; an invalid call does not"
    );
    let construct = |input, zone, format: &str| {
        futures::executor::block_on(super::constructor_builtin::datetime_builtin_source(
            Some(runtime.clone()),
            vec![
                input,
                Value::from("TimeZone"),
                Value::from(zone),
                Value::from("Format"),
                Value::from(format),
            ],
        ))
    };
    let format = "d-MMM-y HH:mm:ss Z";
    assert!(construct(Value::from("now"), "America/Unknown_City", format).is_err());
    // 01:30 occurs twice on 2024-11-03 in New York; the later (EST) instant
    // is 06:30 UTC.
    let Value::Object(fold) = construct(
        Value::from("2024-11-03 01:30:00"),
        "America/New_York",
        format,
    )
    .unwrap() else {
        panic!("zoned datetime");
    };
    let fold = runmat_value::zoned_datetime::ZonedArray::from_object(&fold)
        .unwrap()
        .unwrap();
    assert_eq!(
        fold.at(0).unwrap().map(|instant| instant.parts()),
        Some((1_730_615_400, 0))
    );
    let zoned = construct(
        Value::CharArray(CharArray::new_row("now")),
        "Asia/Seoul",
        format,
    )
    .unwrap();
    let Value::Object(object) = &zoned else {
        panic!("zoned datetime")
    };
    let dates = runmat_value::zoned_datetime::ZonedArray::from_object(object)
        .unwrap()
        .unwrap();
    assert_eq!(dates.zone(), "Asia/Seoul");
    assert_eq!(dates.shape(), &[1, 1]);
    assert_eq!(dates.at(0).unwrap().unwrap().parts(), (1_700_000_010, 0));
    assert_eq!(
        datetime_display_text(&zoned).unwrap().as_deref(),
        Some("15-Nov-2023 07:13:30 +0900")
    );
    assert_eq!(
        current_naive_local(Some(&runtime)).unwrap(),
        expected + Duration::seconds(11),
        "zoned now reads the selected clock once, and invalid zone/input forms read none"
    );
    for (text, year, month) in [
        ("1-Jan-21", 2021, 1),
        ("0001-01-01", 2001, 1),
        ("0012-01-01", 2001, 12),
        ("2020-01-01", 2020, 1),
        ("1 Jan 2000", 2000, 1),
    ] {
        let serial = parse_datenum_text_borrowed(text, Some(&runtime)).unwrap();
        assert_eq!(serial, serial_for_date(year, month, 1));
    }
    let zones = futures::executor::block_on(parts::timezones_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![Value::from("Australia")]),
    ))
    .unwrap();
    let Value::Object(table) = zones else {
        panic!("expected a time zone table")
    };
    assert_eq!(
        crate::builtins::table::table_variable_names_from_object(&table).unwrap(),
        ["Name", "Area", "UTCOffset", "DSTOffset"]
    );
    assert!(crate::builtins::table::table_height(&table).unwrap() > 0);
    assert!(futures::executor::block_on(parts::timezones_builtin(
        Some(runtime.clone()),
        builtin_arguments(vec![Value::from("notAnArea")])
    ))
    .is_err());
    let iso = "yyyy-MM-dd'T'HH:mm:ssXXX";
    let local = construct(Value::from("now"), "local", iso).unwrap();
    let displayed = datetime_display_text(&local).unwrap().unwrap();
    assert!(
        displayed.starts_with("2023-11-15T03:43:") && displayed.ends_with("+05:30"),
        "{displayed}"
    );
    let utc = construct(Value::from("2023-11-14 22:13:20"), "UTC", iso).unwrap();
    assert_eq!(
        datetime_display_text(&utc).unwrap().as_deref(),
        Some("2023-11-14T22:13:20Z")
    );
    assert!(
        current_naive_local(None).is_err(),
        "context-free embedding must not read ambient time"
    );
}

#[test]
fn unadmitted_selected_clock_rejects_current_and_business_relative_text() {
    use crate::context::{RuntimeContext, RuntimeServicePorts};
    let runtime = RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(RuntimeServicePorts::default().without_timing());
    let error = now_builtin(Some(runtime.clone())).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Clock:ServiceUnavailable"));
    let error = date_builtin(Some(runtime.clone())).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Clock:ServiceUnavailable"));
    let error = futures::executor::block_on(super::constructor_builtin::datetime_builtin_source(
        Some(runtime.clone()),
        vec![
            Value::from("now"),
            Value::from("TimeZone"),
            Value::from("Asia/Seoul"),
        ],
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Clock:ServiceUnavailable"));
    let error = futures::executor::block_on(isbusday_builtin(
        Some(runtime),
        Value::from("today"),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Clock:ServiceUnavailable"));
}

fn run_datetime(args: Vec<Value>) -> Value {
    futures::executor::block_on(datetime_builtin(args)).expect("datetime")
}

fn unregistered_resident(shape: Vec<usize>) -> runmat_accelerate_api::test_support::TestAllocation {
    let allocation = runmat_accelerate_api::test_support::TestAllocationOwner::new()
        .allocate_zeroed(
            shape,
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap();
    assert!(
        crate::builtins::common::gpu_helpers::exact_provider_for_handle(&allocation.handle)
            .is_none()
    );
    allocation
}

fn as_datetime(value: Value) -> ObjectInstance {
    match value {
        Value::Object(object) => object,
        other => panic!("expected datetime object, got {other:?}"),
    }
}

fn serial_for_date(year: i32, month: u32, day: u32) -> f64 {
    datenum_from_naive(midnight(NaiveDate::from_ymd_opt(year, month, day).unwrap()))
}

fn integer_tensor(storage: runmat_value::IntegerStorage, shape: Vec<usize>) -> Value {
    let tensor = Tensor::new_integer(storage, shape).expect("integer tensor");
    Value::Tensor(tensor)
}

#[test]
fn datetime_descriptor_signatures_cover_constructor_and_methods() {
    let labels: Vec<&str> = runmat_builtins::DATETIME_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"t = datetime()"));
    assert!(labels.contains(&"t = datetime(dateVectors)"));
    assert!(labels.contains(&"t = datetime(year, month, day, hour, minute, second)"));
    assert!(labels.contains(&"t = datetime(year, month, day, hour, minute, second, millisecond)"));
    assert!(labels.contains(&"t = datetime(serialDateNumbers, \"ConvertFrom\", \"datenum\")"));

    assert_eq!(DATETIME_YEAR_DESCRIPTOR.signatures[0].label, "X = year(t)");
    assert!(DATETIME_HOUR_DESCRIPTOR
        .signatures
        .iter()
        .any(|signature| signature.label == "X = hour(t, F)"));
    assert_eq!(
        DATETIME_SUBSREF_DESCRIPTOR.signatures[0].label,
        "out = datetime.subsref(obj, S)"
    );
    for operation in [
        runmat_builtins::DatetimeBinaryOperation::Eq,
        runmat_builtins::DatetimeBinaryOperation::Ne,
        runmat_builtins::DatetimeBinaryOperation::Lt,
        runmat_builtins::DatetimeBinaryOperation::Le,
        runmat_builtins::DatetimeBinaryOperation::Gt,
        runmat_builtins::DatetimeBinaryOperation::Ge,
        runmat_builtins::DatetimeBinaryOperation::Plus,
        runmat_builtins::DatetimeBinaryOperation::Minus,
    ] {
        assert_eq!(
            operation.catalog_entry().descriptor.signatures[0].label,
            format!("out = datetime.{}(lhs, rhs)", operation.method())
        );
    }
}

#[test]
fn hour_supports_datetime_legacy_serial_and_formatted_text_shapes() {
    for text in [
        "2000-01-02 08:00",
        "2000/01/02 08:00",
        "02-Jan-2000 08:00",
        "01/02/2000 08:00",
    ] {
        assert_eq!(
            futures::executor::block_on(hour_builtin(
                None,
                Value::from(text),
                crate::builtins::common::test_support::builtin_arguments(Vec::new()),
            ))
            .unwrap(),
            Value::Num(8.0),
        );
    }
    assert_eq!(
        futures::executor::block_on(minute_builtin(
            None,
            Value::from("2024-03-14 09:26"),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .unwrap(),
        Value::Num(26.0),
    );
    let datetime = run_datetime(vec![Value::from("2024-03-14 09:26:53")]);
    assert_eq!(
        futures::executor::block_on(hour_builtin(
            None,
            datetime,
            crate::builtins::common::test_support::builtin_arguments(Vec::new())
        ))
        .unwrap(),
        Value::Num(9.0)
    );

    let serials = Tensor::new(
        vec![
            serial_for_date(2024, 3, 14) + 3.0 / 24.0,
            serial_for_date(2024, 3, 14) + 17.0 / 24.0,
        ],
        vec![1, 2],
    )
    .unwrap();
    let result = futures::executor::block_on(hour_builtin(
        None,
        Value::Tensor(serials),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();
    let Value::Tensor(result) = result else {
        panic!("expected shaped hour result");
    };
    assert_eq!(result.shape(), [1, 2]);
    assert_eq!(result.materialize_f64(), vec![3.0, 17.0]);

    let formatted = futures::executor::block_on(hour_builtin(
        None,
        Value::from("14/03/2024 21:05:00"),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
            "dd/MM/yyyy HH:mm:ss",
        )]),
    ))
    .unwrap();
    assert_eq!(formatted, Value::Num(21.0));

    let documented = futures::executor::block_on(hour_builtin(
        None,
        Value::from("2024/14/03 09:26:53.125"),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
            "yyyy/dd/mm hh:MM:ss.fff",
        )]),
    ))
    .expect("documented datestr format language");
    assert_eq!(documented, Value::Num(9.0));

    let default_fractional = futures::executor::block_on(hour_builtin(
        None,
        Value::from("2024/03/14 17:26:53.125"),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("year-first fractional legacy text");
    assert_eq!(default_fractional, Value::Num(17.0));
}

#[test]
fn hour_gates_uncertain_typed_and_resident_legacy_extensions_before_access() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let typed = futures::executor::block_on(hour_builtin(
        None,
        integer_tensor(runmat_value::IntegerStorage::U32(vec![739_000]), vec![1, 1]),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("typed legacy serial must be gated");
    assert_eq!(
        typed.identifier(),
        Some("RunMat:compatibility:HourTypedLegacySerialExtension")
    );

    let allocation = unregistered_resident(vec![1, 1]);
    let resident = Value::GpuTensor(allocation.handle.clone());
    let resident = futures::executor::block_on(hour_builtin(
        None,
        resident,
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("resident legacy input must gate before provider access");
    assert_eq!(
        resident.identifier(),
        Some("RunMat:compatibility:DatetimeGpuInputExtension")
    );
    assert_eq!(allocation.probe.retirements(), 0);
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn hour_minute_and_month_typed_legacy_serials_cover_every_integer_class() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(true);
    let serial = 42;
    let cases = [
        runmat_value::IntegerStorage::I8(vec![serial as i8]),
        runmat_value::IntegerStorage::I16(vec![serial as i16]),
        runmat_value::IntegerStorage::I32(vec![serial]),
        runmat_value::IntegerStorage::I64(vec![i64::from(serial)]),
        runmat_value::IntegerStorage::U8(vec![serial as u8]),
        runmat_value::IntegerStorage::U16(vec![serial as u16]),
        runmat_value::IntegerStorage::U32(vec![serial as u32]),
        runmat_value::IntegerStorage::U64(vec![serial as u64]),
    ];
    let expected_hour = futures::executor::block_on(hour_builtin(
        None,
        Value::Num(f64::from(serial)),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("double legacy hour");
    let expected_minute = futures::executor::block_on(minute_builtin(
        None,
        Value::Num(f64::from(serial)),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("double legacy minute");
    let expected_month = futures::executor::block_on(month_builtin(
        None,
        Value::Num(f64::from(serial)),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("double legacy month");

    for storage in cases {
        let value = integer_tensor(storage.clone(), vec![1, 1]);
        assert_eq!(
            futures::executor::block_on(hour_builtin(
                None,
                value.clone(),
                crate::builtins::common::test_support::builtin_arguments(Vec::new())
            ))
            .expect("typed legacy hour"),
            expected_hour
        );
        assert_eq!(
            futures::executor::block_on(minute_builtin(
                None,
                value.clone(),
                crate::builtins::common::test_support::builtin_arguments(Vec::new())
            ))
            .expect("typed legacy minute"),
            expected_minute
        );
        assert_eq!(
            futures::executor::block_on(month_builtin(
                None,
                value,
                crate::builtins::common::test_support::builtin_arguments(Vec::new())
            ))
            .expect("typed legacy month"),
            expected_month
        );
    }
}

#[test]
fn minute_and_month_gate_typed_and_resident_extensions_before_access() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    for (result, identifier) in [
        (
            futures::executor::block_on(minute_builtin(
                None,
                integer_tensor(runmat_value::IntegerStorage::U16(vec![42]), vec![1, 1]),
                crate::builtins::common::test_support::builtin_arguments(Vec::new()),
            )),
            "RunMat:compatibility:MinuteTypedLegacySerialExtension",
        ),
        (
            futures::executor::block_on(month_builtin(
                None,
                integer_tensor(runmat_value::IntegerStorage::U16(vec![42]), vec![1, 1]),
                crate::builtins::common::test_support::builtin_arguments(Vec::new()),
            )),
            "RunMat:compatibility:MonthTypedLegacySerialExtension",
        ),
    ] {
        assert_eq!(
            result
                .expect_err("typed legacy input must gate")
                .identifier(),
            Some(identifier)
        );
    }

    let allocation = unregistered_resident(vec![1, 1]);
    for result in [
        futures::executor::block_on(minute_builtin(
            None,
            Value::GpuTensor(allocation.handle.clone()),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        )),
        futures::executor::block_on(month_builtin(
            None,
            Value::GpuTensor(allocation.handle.clone()),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        )),
    ] {
        assert_eq!(
            result
                .expect_err("resident legacy input must gate before provider access")
                .identifier(),
            Some("RunMat:compatibility:DatetimeGpuInputExtension")
        );
    }
    assert_eq!(allocation.probe.retirements(), 0);
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn month_datetime_name_modes_return_shaped_character_cells() {
    let datetime = run_datetime(vec![Value::from("2024-03-14 09:26:53")]);
    for (mode, expected) in [("name", "March"), ("shortname", "Mar")] {
        let options = crate::builtins::common::test_support::builtin_arguments(vec![
            Value::Bool(false),
            Value::from(mode),
        ])
        .into_range(1..)
        .expect("retained logical mode range");
        let result = futures::executor::block_on(month_builtin(None, datetime.clone(), options))
            .expect("month name mode");
        let Value::Cell(cell) = result else {
            panic!("expected month name cell");
        };
        assert_eq!(cell.shape, vec![1, 1]);
        assert_eq!(
            cell.data(),
            vec![Value::CharArray(CharArray::new_row(expected))]
        );
    }
}

#[test]
fn datetime_builds_from_components() {
    let value = run_datetime(vec![Value::Num(2024.0), Value::Num(3.0), Value::Num(14.0)]);
    let object = as_datetime(value);
    assert!(object.class_name().is(DATETIME_CLASS));
    assert_eq!(format_for_object(&object).unwrap(), DEFAULT_DATE_FORMAT);
    let serials = serial_tensor_for_object(&object).expect("serials");
    assert_eq!(serials.materialize_f64().len(), 1);
    let year = futures::executor::block_on(year_builtin(
        None,
        Value::Object(object.clone()),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("year");
    assert_eq!(year, Value::Num(2024.0));
}

#[test]
fn year_typed_legacy_serial_is_separately_gated() {
    let serial = serial_for_date(2024, 1, 1) as i64;
    let input = Value::Int(runmat_value::IntValue::I64(serial));
    let _strict = crate::compatibility::push_runmat_extensions_enabled(false);
    let error = futures::executor::block_on(year_builtin(
        None,
        input.clone(),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect_err("strict gate");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:YearTypedLegacySerialExtension")
    );
    drop(_strict);

    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let result = futures::executor::block_on(year_builtin(
        None,
        input,
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("typed legacy serial");
    assert_eq!(result, Value::Num(2024.0));
}

#[test]
fn datetime_builds_arrays_from_component_vectors() {
    let years = Value::Tensor(Tensor::new(vec![2024.0, 2025.0], vec![1, 2]).unwrap());
    let months = Value::Tensor(Tensor::new(vec![1.0, 6.0], vec![1, 2]).unwrap());
    let days = Value::Tensor(Tensor::new(vec![15.0, 20.0], vec![1, 2]).unwrap());
    let value = run_datetime(vec![years, months, days]);
    let object = as_datetime(value.clone());
    let serials = serial_tensor_for_object(&object).expect("serials");
    assert_eq!(serials.shape(), [1, 2]);
    let rendered = datetime_display_text(&value)
        .expect("display")
        .expect("datetime text");
    assert!(rendered.contains("15-Jan-2024"));
    assert!(rendered.contains("20-Jun-2025"));
}

#[test]
fn datetime_typed_integer_components_and_serials_cross_double_boundary_exactly() {
    let years = integer_tensor(
        runmat_value::IntegerStorage::U16(vec![2024, 2025]),
        vec![1, 2],
    );
    let months = integer_tensor(runmat_value::IntegerStorage::U8(vec![1, 6]), vec![1, 2]);
    let days = integer_tensor(runmat_value::IntegerStorage::I16(vec![15, 20]), vec![1, 2]);
    let value = run_datetime(vec![years, months, days]);
    let rendered = datetime_display_text(&value)
        .expect("display")
        .expect("datetime text");
    assert!(rendered.contains("15-Jan-2024"));
    assert!(rendered.contains("20-Jun-2025"));

    let serial = serial_for_date(2024, 3, 14);
    let object = run_datetime(vec![
        integer_tensor(
            runmat_value::IntegerStorage::U32(vec![serial as u32]),
            vec![1, 1],
        ),
        Value::from("ConvertFrom"),
        Value::from("datenum"),
    ]);
    assert_eq!(
        serials_from_datetime_value(&object)
            .unwrap()
            .materialize_f64(),
        vec![serial.floor()]
    );
    for (kind, rate, year) in [("posixtime", 1.0, 1970), ("epochtime", 1e9, 2000)] {
        let mut args = vec![
            Value::Tensor(
                Tensor::new(vec![-43200.0 * rate, 0.0, 86400.0 * rate], vec![1, 3]).unwrap(),
            ),
            Value::from("ConvertFrom"),
            Value::from(kind),
        ];
        if kind == "epochtime" {
            args.extend([
                Value::from("TicksPerSecond"),
                Value::Num(rate),
                Value::from("Epoch"),
                Value::from("2000-01-01"),
            ]);
        }
        let dates = serials_from_datetime_value(&run_datetime(args)).unwrap();
        let start = serial_for_date(year, 1, 1);
        assert_eq!(dates.shape(), &[1, 3]);
        assert_eq!(
            dates.materialize_f64(),
            vec![start - 0.5, start, start + 1.0]
        );
    }
    for (kind, number, expected) in [
        ("excel", 59.0, serial_for_date(1900, 2, 28)),
        ("excel", 61.5, serial_for_date(1900, 3, 1) + 0.5),
        ("excel1904", 24107.0, serial_for_date(1970, 1, 1)),
        ("yyyymmdd", 20240229.0, serial_for_date(2024, 2, 29)),
        ("juliandate", 2440587.5, serial_for_date(1970, 1, 1)),
        ("modifiedjuliandate", 40587.0, serial_for_date(1970, 1, 1)),
    ] {
        let value = run_datetime(vec![
            Value::Num(number),
            Value::from("ConvertFrom"),
            Value::from(kind),
        ]);
        assert_eq!(
            serials_from_datetime_value(&value)
                .unwrap()
                .materialize_f64(),
            vec![expected],
            "{kind}"
        );
    }
    let Value::Object(object) = run_datetime(vec![
        integer_tensor(
            runmat_value::IntegerStorage::U64(vec![116444735999999999, 116444736000000001]),
            vec![2, 1],
        ),
        Value::from("ConvertFrom"),
        Value::from("ntfs"),
        Value::from("TimeZone"),
        Value::from("UTC"),
    ]) else {
        panic!("expected datetime")
    };
    let instants = runmat_value::zoned_datetime::ZonedArray::from_object(&object)
        .unwrap()
        .unwrap();
    assert_eq!(instants.at(0).unwrap().unwrap().parts(), (-1, 999999900));
    assert_eq!(instants.at(1).unwrap().unwrap().parts(), (0, 100));
    for arguments in [
        vec![
            Value::Num(20230229.0),
            Value::from("ConvertFrom"),
            Value::from("yyyymmdd"),
        ],
        vec![
            Value::Num(0.0),
            Value::from("ConvertFrom"),
            Value::from("epochtime"),
            Value::from("TicksPerSecond"),
            Value::Num(1.5),
        ],
        vec![
            Value::Num(0.0),
            Value::from("ConvertFrom"),
            Value::from("posixtime"),
            Value::from("Epoch"),
            Value::from("2000-01-01"),
        ],
    ] {
        assert!(futures::executor::block_on(datetime_builtin(arguments)).is_err());
    }
}

#[test]
fn datetime_date_vectors_cover_all_integer_classes_and_preaccess_gates() {
    let storages = [
        runmat_value::IntegerStorage::I8(vec![24, 1, 2]),
        runmat_value::IntegerStorage::I16(vec![2024, 1, 2]),
        runmat_value::IntegerStorage::I32(vec![2024, 1, 2]),
        runmat_value::IntegerStorage::I64(vec![2024, 1, 2]),
        runmat_value::IntegerStorage::U8(vec![24, 1, 2]),
        runmat_value::IntegerStorage::U16(vec![2024, 1, 2]),
        runmat_value::IntegerStorage::U32(vec![2024, 1, 2]),
        runmat_value::IntegerStorage::U64(vec![2024, 1, 2]),
    ];
    for storage in storages {
        let small_year = matches!(
            storage,
            runmat_value::IntegerStorage::I8(_) | runmat_value::IntegerStorage::U8(_)
        );
        let value = run_datetime(vec![integer_tensor(storage, vec![1, 3])]);
        assert_eq!(
            datetime_string_array(&value).unwrap().unwrap().data(),
            vec![if small_year {
                "02-Jan-0024"
            } else {
                "02-Jan-2024"
            }
            .to_string()]
        );
    }

    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let logical = futures::executor::block_on(datetime_builtin(vec![Value::Bool(true)]))
        .expect_err("logical input is gated");
    assert_eq!(
        logical.identifier(),
        Some("RunMat:compatibility:DatetimeLogicalInputExtension")
    );
    let implicit_serial =
        futures::executor::block_on(datetime_builtin(vec![Value::Num(739_000.0)]))
            .expect_err("implicit serial input is gated");
    assert_eq!(
        implicit_serial.identifier(),
        Some("RunMat:compatibility:DatetimeImplicitDatenumExtension")
    );
    let legacy_arity = futures::executor::block_on(datetime_builtin(vec![
        Value::Num(2024.0),
        Value::Num(1.0),
        Value::Num(2.0),
        Value::Num(3.0),
    ]))
    .expect_err("four-component constructor is gated");
    assert_eq!(
        legacy_arity.identifier(),
        Some("RunMat:compatibility:DatetimeLegacyComponentArityExtension")
    );
    let allocation = unregistered_resident(vec![1, 3]);
    let resident = Value::GpuTensor(allocation.handle.clone());
    let resident = futures::executor::block_on(datetime_builtin(vec![resident]))
        .expect_err("resident input is gated before provider access");
    assert_eq!(
        resident.identifier(),
        Some("RunMat:compatibility:DatetimeGpuInputExtension")
    );
    assert_eq!(allocation.probe.retirements(), 0);
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn datetime_invalid_options_precede_resident_provider_access() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let allocation = unregistered_resident(vec![1, 3]);
    let resident = Value::GpuTensor(allocation.handle.clone());
    for (arguments, expected) in [
        (
            vec![
                resident.clone(),
                Value::from("ConvertFrom"),
                Value::from("unknown-epoch"),
            ],
            "unsupported ConvertFrom",
        ),
        (
            vec![
                resident.clone(),
                Value::from("TimeZone"),
                Value::from("UTC"),
            ],
            "TimeZone construction does not accept gpuArray inputs",
        ),
        (
            vec![
                resident.clone(),
                Value::from("InputFormat"),
                Value::from("yyyy-MM-dd"),
            ],
            "InputFormat requires exactly one text input",
        ),
        (
            vec![resident.clone(), Value::Num(1.0)],
            "unsupported argument pattern",
        ),
    ] {
        let error = futures::executor::block_on(datetime_builtin(arguments))
            .expect_err("invalid constructor must reject before provider access");
        assert!(error.message().contains(expected), "{error:?}");
        assert_eq!(
            error.identifier(),
            runmat_builtins::DATETIME_ERROR_INVALID_ARGUMENT.identifier
        );
        assert_eq!(allocation.probe.retirements(), 0);
    }
    drop(resident);
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn datetime_parses_cell_array_of_character_vectors_with_its_shape() {
    let dates = ["2024-04-09", "2024-04-10", "2024-04-11", "2024-04-12"]
        .into_iter()
        .map(|text| Value::CharArray(CharArray::new_row(text)))
        .collect();
    let input = Value::Cell(runmat_value::CellArray::new(dates, 2, 2).expect("cellstr"));
    let result = futures::executor::block_on(datetime_builtin(vec![
        input,
        Value::from("InputFormat"),
        Value::from("yyyy-MM-dd"),
    ]))
    .expect("cellstr datetime");
    let object = as_datetime(result);
    assert_eq!(serial_tensor_for_object(&object).unwrap().shape(), [2, 2]);
    let serials = serial_tensor_for_object(&object).unwrap().materialize_f64();
    assert_eq!(serials[0], serial_for_date(2024, 4, 9));
    assert_eq!(serials[3], serial_for_date(2024, 4, 12));
}

#[test]
fn datetime_preserves_empty_cellstr_geometry() {
    for shape in [vec![0, 2], vec![2, 0], vec![2, 0, 3]] {
        let input = Value::Cell(
            runmat_value::CellArray::new_with_shape(Vec::new(), shape.clone())
                .expect("empty cellstr"),
        );
        let result = futures::executor::block_on(datetime_builtin(vec![input]))
            .expect("empty cellstr datetime");
        let object = as_datetime(result);
        assert_eq!(serial_tensor_for_object(&object).unwrap().shape(), shape);
    }
}

#[test]
fn datetime_cellstr_input_format_preserves_unicode_whitespace_trim_boundaries() {
    let text = format!(
        "{}2024-04-09{}",
        "\u{2003}".repeat(1025),
        "\u{00a0}".repeat(1025)
    );
    let input = Value::Cell(
        runmat_value::CellArray::new(vec![Value::CharArray(CharArray::new_row(&text))], 1, 1)
            .unwrap(),
    );
    let object = as_datetime(
        futures::executor::block_on(datetime_builtin(vec![
            input,
            Value::from("InputFormat"),
            Value::from("yyyy-MM-dd"),
        ]))
        .expect("Unicode whitespace is trimmed before date parsing"),
    );
    assert_eq!(
        serial_tensor_for_object(&object).unwrap().materialize_f64(),
        vec![serial_for_date(2024, 4, 9)]
    );
}

#[test]
fn datetime_rejects_noncharacter_and_paged_cell_elements_before_resident_access() {
    let allocation = unregistered_resident(vec![1, 1]);
    let paged = CharArray::from_unicode_scalars_with_shape(vec!['x'; 20], vec![1, 10, 2])
        .expect("paged char");
    for invalid in [
        Value::Num(1.0),
        Value::Cell(runmat_value::CellArray::new(Vec::new(), 0, 0).unwrap()),
        Value::CharArray(paged),
        Value::GpuTensor(allocation.handle.clone()),
    ] {
        let input = Value::Cell(
            runmat_value::CellArray::new(
                vec![Value::CharArray(CharArray::new_row("2024-04-09")), invalid],
                2,
                1,
            )
            .unwrap(),
        );
        let error = futures::executor::block_on(datetime_builtin(vec![
            input,
            Value::from("InputFormat"),
            Value::from("yyyy-MM-dd"),
        ]))
        .expect_err("cell elements must be character vectors");
        assert_eq!(
            error.identifier(),
            runmat_builtins::DATETIME_ERROR_INVALID_ARGUMENT.identifier
        );
        assert!(error.message().contains("cell element 2"));
        assert_eq!(allocation.probe.retirements(), 0);
    }
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 1);
}

#[test]
fn datetime_constructor_value_errors_use_catalog_invalid_input_identifier() {
    let error = futures::executor::block_on(datetime_builtin(vec![
        Value::Num(2024.5),
        Value::Num(2.0),
        Value::Num(30.0),
    ]))
    .expect_err("fractional year must fail; overflowing calendar days normalize");
    assert_eq!(
        error.identifier(),
        runmat_builtins::DATETIME_ERROR_INVALID_INPUT.identifier
    );
}

#[test]
fn wide_integer_serials_are_rejected_before_lossy_conversion() {
    for storage in [
        runmat_value::IntegerStorage::U64(vec![(1_u64 << 53) + 1]),
        runmat_value::IntegerStorage::I64(vec![i64::MIN]),
    ] {
        let explicit = futures::executor::block_on(datetime_builtin(vec![
            integer_tensor(storage.clone(), vec![1, 1]),
            Value::from("ConvertFrom"),
            Value::from("datenum"),
        ]))
        .expect_err("wide explicit serial must be rejected while exact");
        assert!(explicit.message().contains("supported serial-date range"));

        let legacy_day = futures::executor::block_on(day_builtin(
            None,
            integer_tensor(storage, vec![1, 1]),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect_err("wide legacy day serial must be rejected while exact");
        assert!(legacy_day.message().contains("supported serial-date range"));
    }

    let mut bce = String::new();
    text_parsing::write_serial_display(
        &mut bce,
        serial_for_date(-1, 1, 1),
        &format_token_to_strftime("yyyy uuuu"),
    )
    .unwrap();
    assert_eq!(bce, "0002 -0001");
    // Shifting by whole Gregorian cycles preserves leap dates and weekdays.
    for cycles in [-1_000_000_i64, 1_000_000] {
        let serial = serial_for_date(2000, 2, 29) + (146097 * cycles) as f64 + 0.5;
        let year = 2000 + 400 * cycles;
        let mut rendered = String::new();
        text_parsing::write_serial_display(&mut rendered, serial, "%Y-%m-%d %a %H:%M").unwrap();
        let display_year = if year <= 0 { 1 - year } else { year };
        assert_eq!(rendered, format!("{display_year}-02-29 Tue 12:00"));
    }
    let extreme =
        naive_from_datenum(f64::MAX).expect_err("extreme finite serial must not wrap or panic");
    assert!(extreme.message().contains("outside the supported range"));
}

#[test]
fn datetime_parses_text_and_converts_to_strings() {
    let mixed = run_datetime(vec![Value::StringArray(
        runmat_value::StringArray::new(
            vec!["unknown".to_string(), "2000-01-01".to_string()],
            vec![1, 2],
        )
        .unwrap(),
    )]);
    let serials = serials_from_datetime_value(&mixed).unwrap();
    assert_eq!(serials.shape(), &[1, 2]);
    let values = serials.materialize_f64();
    assert!(values[0].is_nan());
    assert_eq!(values[1], 730486.0);
    let value = run_datetime(vec![Value::String(
        "2024-03-14 09:26:53".to_string().into(),
    )]);
    let rendered = datetime_string_array(&value)
        .expect("string array")
        .expect("datetime strings");
    assert_eq!(rendered.data(), vec!["14-Mar-2024 09:26:53".to_string()]);
}

#[test]
fn datetime_missing_serial_renders_as_nat() {
    let value = datetime_object_from_serial_tensor(
        None,
        Tensor::new(vec![f64::NAN], vec![1, 1]).unwrap(),
        DEFAULT_DATETIME_FORMAT,
    )
    .expect("datetime object");
    let rendered = datetime_string_array(&value)
        .expect("string array")
        .expect("datetime strings");
    assert!(rendered.data()[0].is_missing());
    let selected = DatetimeTextView::new(&value, None)
        .expect("valid display storage")
        .expect("datetime display");
    assert_eq!(selected.text(0).unwrap().as_deref(), Some("NaT"));
    assert_eq!(selected.text(1).unwrap(), None);
    assert_eq!(
        datetime_display_text(&value).expect("display"),
        Some("NaT".to_string())
    );
    let year = futures::executor::block_on(year_builtin(
        None,
        value.clone(),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("missing datetime has a missing numeric year");
    assert!(matches!(year, Value::Num(number) if number.is_nan()));
    let second = futures::executor::block_on(super::second_builtin::second_builtin(None, value))
        .expect("missing datetime has a missing numeric second");
    assert!(matches!(second, Value::Num(number) if number.is_nan()));
}

#[test]
fn datetime_accepts_existing_datetime_input() {
    let value = run_datetime(vec![Value::String("2024-03-14".to_string().into())]);
    let converted = run_datetime(vec![
        value.clone(),
        Value::from("Format"),
        Value::from("yyyy-MM-dd"),
    ]);
    assert_eq!(
        serials_from_datetime_value(&converted)
            .unwrap()
            .materialize_f64(),
        serials_from_datetime_value(&value)
            .unwrap()
            .materialize_f64()
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn datetime_posix_mat_round_trip_retains_exact_instants_in_a_new_session() {
    use crate::builtins::common::test_support::builtin_arguments;
    use crate::builtins::introspection::object_serialization as mat_object;
    use crate::builtins::io::mat::matfile::{matfile_builtin, matfile_subsasgn};
    use crate::context::RuntimeContext;
    use crate::execution::RuntimeExecutionService;
    use crate::object::indexing::standard_substruct_fixture_from_parts;
    use futures::executor::block_on;
    use runmat_value::zoned_datetime::ZonedArray;
    use std::rc::Rc;

    let _provider = runmat_filesystem::provider_override_lock();
    let directory = tempfile::tempdir().unwrap();
    let path = Value::string(
        directory
            .path()
            .join("epoch.mat")
            .to_string_lossy()
            .into_owned(),
    );
    let make_runtime = || RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    {
        let writer = make_runtime();
        block_on(writer.scope(async {
            let handle = matfile_builtin(
                Some(writer.clone()),
                path.clone(),
                builtin_arguments(vec![Value::from("Writable"), Value::Bool(true)]),
            )
            .await
            .unwrap();
            let mut stale = runmat_value::UnboundedObjectBuilder::new("datetime");
            stale.insert(
                runmat_types::standard::DATETIME_SERIAL_PROPERTY.to_string(),
                Value::Num(0.),
            );
            stale.insert(
                runmat_types::standard::DATETIME_TIME_ZONE_PROPERTY.to_string(),
                Value::from("UTC"),
            );
            let stale = Value::Object(stale.finish());
            let error = crate::execution::value_codec::encode_durable_value(&stale).unwrap_err();
            assert!(error.to_string().contains("absolute-instant"));
            let error =
                crate::builtins::introspection::object_serialization::prepare_mat_object_element(
                    stale,
                    Some(&writer),
                )
                .await
                .unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:MAT:InvalidZonedDatetime"));
            for (name, seconds, zone) in [
                ("instant", Value::Num(-1e-9), "+05:30"),
                (
                    "series",
                    Value::Tensor(Tensor::new(vec![-1e-9, f64::NAN], vec![2, 1]).unwrap()),
                    "+05:30",
                ),
                (
                    "fold",
                    Value::Tensor(
                        Tensor::new(vec![1_730_611_800.25, 1_730_615_400.25], vec![2, 1]).unwrap(),
                    ),
                    "America/New_York",
                ),
            ] {
                let instant = super::constructor_builtin::datetime_builtin_source(
                    Some(writer.clone()),
                    vec![
                        seconds,
                        Value::from("ConvertFrom"),
                        Value::from("posixtime"),
                        Value::from("TimeZone"),
                        Value::from(zone),
                        Value::from("Format"),
                        Value::from("yyyy-MM-dd HH:mm:ss.SSSSSSSSS Z"),
                    ],
                )
                .await
                .unwrap();
                let error =
                    crate::execution::value_codec::encode_durable_value(&instant).unwrap_err();
                assert!(error.to_string().contains("zoned datetime"));
                if name == "instant" {
                    let (class, product) =
                        mat_object::resolve_mat_object_class("datetime", Some(&writer))
                            .await
                            .unwrap();
                    let read_authority =
                        mat_object::MatDatetimeReadAuthority::capture(Some(&writer));
                    let Value::Object(object) = &instant else {
                        panic!("zoned datetime object")
                    };
                    for (field, invalid) in [
                        ("Format", Value::Num(1.)),
                        ("extra", Value::Num(2.)),
                        ("TimeZone", Value::from("America/Unknown_City")),
                    ] {
                        let mut malformed = object.clone().into_unbounded_builder().unwrap();
                        malformed.insert(field.to_owned(), invalid);
                        let malformed = malformed.finish();
                        let payload =
                            Value::Struct(runmat_value::StructValue::from_fields_unbounded(
                                malformed
                                    .properties()
                                    .iter()
                                    .map(|(name, value)| (name.to_owned(), value.clone())),
                            ));
                        let save_error = mat_object::prepare_mat_object_element(
                            Value::Object(malformed),
                            Some(&writer),
                        )
                        .await
                        .unwrap_err();
                        let load_error = mat_object::restore_mat_object_element(
                            &class,
                            &product,
                            false,
                            payload,
                            Some(&writer),
                            &read_authority,
                        )
                        .await
                        .unwrap_err();
                        assert_eq!(
                            save_error.identifier(),
                            Some("RunMat:MAT:InvalidZonedDatetime")
                        );
                        assert_eq!(save_error.message(), load_error.message());
                    }
                    for fields in [
                        vec![("Format".to_owned(), Value::from("yyyy-MM-dd"))],
                        vec![
                            ("Format".to_owned(), Value::from("yyyy-MM-dd")),
                            ("TimeZone".to_owned(), Value::from("UTC")),
                        ],
                        vec![
                            ("__serial".to_owned(), Value::Num(0.)),
                            ("TimeZone".to_owned(), Value::from("UTC")),
                        ],
                    ] {
                        let mut forged = runmat_value::UnboundedObjectBuilder::new("datetime");
                        for (name, value) in &fields {
                            forged.insert(name.clone(), value.clone());
                        }
                        let saved = mat_object::prepare_mat_object_element(
                            Value::Object(forged.finish()),
                            Some(&writer),
                        )
                        .await
                        .unwrap_err();
                        let loaded = mat_object::restore_mat_object_element(
                            &class,
                            &product,
                            false,
                            Value::Struct(runmat_value::StructValue::from_fields_unbounded(fields)),
                            Some(&writer),
                            &read_authority,
                        )
                        .await
                        .unwrap_err();
                        for error in [saved, loaded] {
                            assert_eq!(error.identifier(), Some("RunMat:MAT:InvalidZonedDatetime"));
                        }
                    }
                    let target = runmat_gc::gc_allocate_rooted(instant.clone()).unwrap();
                    let forged_handle = Value::HandleObject(runmat_value::HandleRef {
                        class_name: object.class_name_owner().clone(),
                        target: target.handle(),
                        valid: true,
                    });
                    let save_error =
                        mat_object::prepare_mat_object_element(forged_handle, Some(&writer))
                            .await
                            .unwrap_err();
                    let encoded =
                        mat_object::prepare_mat_object_element(instant.clone(), Some(&writer))
                            .await
                            .unwrap();
                    let load_error = mat_object::restore_mat_object_element(
                        &class,
                        &product,
                        true,
                        encoded.value().clone(),
                        Some(&writer),
                        &read_authority,
                    )
                    .await
                    .unwrap_err();
                    assert_eq!(
                        save_error.identifier(),
                        Some("RunMat:MAT:InvalidZonedDatetime")
                    );
                    assert_eq!(save_error.message(), load_error.message());
                }
                let member = standard_substruct_fixture_from_parts(".", Value::from(name)).unwrap();
                matfile_subsasgn(
                    Some(writer.clone()),
                    handle.value().clone(),
                    member,
                    instant,
                )
                .await
                .unwrap();
            }
        }));
    }
    let reader = make_runtime();
    reader.set_current_class_product_resolver(Some(Rc::new(|runtime, class| {
        assert!(class.is(runmat_types::standard::DATETIME));
        crate::context::admit_current_class_product_with(&runtime.clone(), move || async move {
            Ok(
                crate::context::CurrentClassProductResolution::RegisteredBuiltin(
                    crate::class_registry::issue_builtin_class_in_context(&runtime, &class)
                        .expect("registered datetime class"),
                ),
            )
        })
    })));
    let restored = block_on(crate::call_builtin_async_in_context(
        &reader,
        "load",
        &[path],
    ))
    .unwrap();
    let Value::Struct(workspace) = restored.value() else {
        panic!("MAT variables");
    };
    for (name, shape) in [("instant", [1, 1]), ("series", [2, 1]), ("fold", [2, 1])] {
        let value = workspace.fields.get(name).unwrap();
        let Value::Object(object) = value else {
            panic!("zoned datetime");
        };
        let dates = ZonedArray::from_object(object).unwrap().unwrap();
        assert_eq!(dates.shape(), &shape);
        let text = datetime_string_array(value).unwrap().unwrap();
        if name == "fold" {
            assert_eq!(dates.zone(), "America/New_York");
            for (index, (seconds, render)) in [
                (1_730_611_800, "2024-11-03 01:30:00.250000000 -0400"),
                (1_730_615_400, "2024-11-03 01:30:00.250000000 -0500"),
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(
                    dates.at(index).unwrap().unwrap().parts(),
                    (seconds, 250_000_000)
                );
                assert_eq!(text.data()[index].as_str(), Some(render));
            }
            continue;
        }
        assert_eq!(dates.zone(), "+05:30");
        assert_eq!(dates.at(0).unwrap().unwrap().parts(), (-1, 999_999_999));
        assert_eq!(
            text.data()[0].as_str(),
            Some("1970-01-01 05:29:59.999999999 +0530")
        );
        if name == "series" {
            assert!(dates.at(1).unwrap().is_none());
            assert!(text.data()[1].is_missing());
        }
    }
}

#[test]
fn datetime_parses_text_with_input_format() {
    for (hour, minute, second, expected) in [
        (3., 4., 5.678, "Thursday 03:04:05.678"),
        (23., 59., 59.999999, "Friday 00:00:00.000"),
    ] {
        let value = run_datetime(vec![
            Value::Num(2020.),
            Value::Num(1.),
            Value::Num(2.),
            Value::Num(hour),
            Value::Num(minute),
            Value::Num(second),
            Value::from("Format"),
            Value::from("eeee HH:mm:ss.SSS"),
        ]);
        let strings = datetime_string_array(&value).unwrap().unwrap();
        assert_eq!(strings.data()[0].as_str(), Some(expected));
    }
    let input = Value::StringArray(
        StringArray::new(
            vec!["2024/03/14".to_string(), "2024/03/15".to_string()],
            vec![2, 1],
        )
        .unwrap(),
    );
    let value = run_datetime(vec![
        input,
        Value::from("InputFormat"),
        Value::from("yyyy/MM/dd"),
        Value::from("Format"),
        Value::from("yyyy-MM-dd"),
    ]);
    let rendered = datetime_string_array(&value)
        .expect("string array")
        .expect("datetime strings");
    assert_eq!(
        rendered.data(),
        vec!["2024-03-14".to_string(), "2024-03-15".to_string()]
    );
}

#[test]
fn dateshift_supports_sunday_start_of_week_and_public_month_end() {
    let input = run_datetime(vec![
        Value::StringArray(
            StringArray::new(
                vec!["2024-03-14".to_string(), "2024-03-18".to_string()],
                vec![2, 1],
            )
            .unwrap(),
        ),
        Value::from("Format"),
        Value::from("yyyy-MM-dd"),
    ]);
    let shifted = futures::executor::block_on(dateshift_builtin(
        None,
        input,
        Value::from("start"),
        Value::from("week"),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("dateshift start week");
    let rendered = datetime_string_array(&shifted)
        .expect("string array")
        .expect("datetime strings");
    assert_eq!(
        rendered.data(),
        vec!["2024-03-10".to_string(), "2024-03-17".to_string()]
    );

    let month_end = futures::executor::block_on(dateshift_builtin(
        None,
        run_datetime(vec![
            Value::from("2024-02-10"),
            Value::from("Format"),
            Value::from("yyyy-MM-dd HH:mm:ss"),
        ]),
        Value::from("end"),
        Value::from("month"),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("dateshift end month");
    let rendered = datetime_string_array(&month_end)
        .expect("string array")
        .expect("datetime strings");
    assert_eq!(rendered.data(), vec!["2024-02-29 00:00:00".to_string()]);
}

#[test]
fn dateshift_rules_follow_current_week_and_boundary_contracts() {
    let input = run_datetime(vec![Value::from("2024-03-14")]);
    let monday = futures::executor::block_on(dateshift_builtin(
        None,
        input.clone(),
        Value::from("dayofweek"),
        Value::from("monday"),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from("current")]),
    ))
    .expect("current-week Monday");
    assert_eq!(
        datetime_string_array(&monday).unwrap().unwrap().data(),
        vec!["11-Mar-2024".to_string()]
    );

    let current_zero = futures::executor::block_on(dateshift_builtin(
        None,
        input.clone(),
        Value::from("dayofweek"),
        Value::from("monday"),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(
            runmat_value::IntValue::I8(0),
        )]),
    ))
    .expect("numeric zero current-week Monday");
    assert_eq!(
        datetime_string_array(&current_zero)
            .unwrap()
            .unwrap()
            .data(),
        vec!["11-Mar-2024".to_string()]
    );

    let next = futures::executor::block_on(dateshift_builtin(
        None,
        run_datetime(vec![Value::from("2024-03-01")]),
        Value::from("start"),
        Value::from("month"),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from("next")]),
    ))
    .expect("next exact boundary");
    assert_eq!(
        datetime_string_array(&next).unwrap().unwrap().data(),
        vec!["01-Apr-2024".to_string()]
    );

    for weekday in [
        runmat_value::IntValue::I8(2),
        runmat_value::IntValue::I16(2),
        runmat_value::IntValue::I32(2),
        runmat_value::IntValue::I64(2),
        runmat_value::IntValue::U8(2),
        runmat_value::IntValue::U16(2),
        runmat_value::IntValue::U32(2),
        runmat_value::IntValue::U64(2),
    ] {
        let shifted = futures::executor::block_on(dateshift_builtin(
            None,
            input.clone(),
            Value::from("dayofweek"),
            Value::Int(weekday),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect("typed weekday");
        assert_eq!(
            datetime_string_array(&shifted).unwrap().unwrap().data(),
            vec!["18-Mar-2024".to_string()]
        );
    }
}

#[test]
fn dateshift_day_occurrences_use_bounded_calendar_arithmetic() {
    let origin = NaiveDate::from_ymd_opt(2024, 3, 14)
        .unwrap()
        .and_hms_opt(12, 30, 0)
        .unwrap();

    let sixth_weekday = shift_day_target(origin, DayTarget::Weekday, DateShiftRule::Occurrence(6))
        .expect("sixth weekday");
    assert_eq!(
        sixth_weekday.date(),
        NaiveDate::from_ymd_opt(2024, 3, 21).unwrap()
    );

    assert_eq!(sixth_weekday.time(), origin.time());
    let monday = shift_day_target(
        origin,
        DayTarget::Exact(Weekday::Mon),
        DateShiftRule::Current,
    )
    .unwrap();
    assert_eq!(monday.time(), origin.time());
    let third_prior_weekend =
        shift_day_target(origin, DayTarget::Weekend, DateShiftRule::Occurrence(-3))
            .expect("third prior weekend day");
    assert_eq!(
        third_prior_weekend.date(),
        NaiveDate::from_ymd_opt(2024, 3, 3).unwrap()
    );

    assert!(shift_day_target(
        origin,
        DayTarget::Exact(Weekday::Mon),
        DateShiftRule::Occurrence(MAX_DATESHIFT_DAY_OCCURRENCE as i64 + 1),
    )
    .is_err());
    assert!(shift_day_target(
        origin,
        DayTarget::Exact(Weekday::Mon),
        DateShiftRule::Occurrence(i64::MIN),
    )
    .is_err());
}

#[test]
fn dateshift_float_integer_conversion_uses_half_open_i64_bounds() {
    const TWO_TO_63: f64 = 9_223_372_036_854_775_808.0;

    assert!(exact_integer_values(&Value::Num(TWO_TO_63), "rule").is_err());
    assert_eq!(
        exact_integer_values(&Value::Num(-TWO_TO_63), "rule")
            .expect("exact i64 minimum")
            .0,
        vec![i64::MIN]
    );

    let values = Value::Tensor(Tensor::new(vec![1.0, TWO_TO_63], vec![1, 2]).unwrap());
    assert!(exact_integer_values(&values, "rule").is_err());
}

#[test]
fn dateshift_boundary_helpers_report_chrono_limits_without_panicking() {
    let maximum = midnight(NaiveDate::MAX);
    assert!(next_unit_start(maximum, DateShiftUnit::Day).is_err());
    assert!(unit_end(maximum, DateShiftUnit::Day).is_err());

    let maximum_year_start = midnight(
        NaiveDate::from_ymd_opt(NaiveDate::MAX.year(), 1, 1)
            .expect("start of Chrono's maximum year"),
    );
    assert!(next_unit_start(maximum_year_start, DateShiftUnit::Year).is_err());
    assert!(unit_end(maximum_year_start, DateShiftUnit::Year).is_err());

    let origin = NaiveDate::from_ymd_opt(2024, 3, 14)
        .unwrap()
        .and_hms_opt(12, 30, 0)
        .unwrap();
    for unit in [
        DateShiftUnit::Week,
        DateShiftUnit::Day,
        DateShiftUnit::Hour,
        DateShiftUnit::Minute,
        DateShiftUnit::Second,
    ] {
        assert!(unit_step(origin, unit, i64::MAX).is_err());
        assert!(unit_step(origin, unit, i64::MIN).is_err());
    }

    let minimum = midnight(NaiveDate::MIN);
    let current = minimum.weekday().num_days_from_monday() as i64;
    let previous_weekday = [
        Weekday::Mon,
        Weekday::Tue,
        Weekday::Wed,
        Weekday::Thu,
        Weekday::Fri,
        Weekday::Sat,
        Weekday::Sun,
    ]
    .into_iter()
    .find(|weekday| (current - weekday.num_days_from_monday() as i64).rem_euclid(7) == 1)
    .expect("a weekday immediately precedes the minimum date");
    assert!(start_of_week(minimum, previous_weekday).is_err());
}

#[test]
fn dateshift_capability_separates_public_form_from_typed_coverage_evidence() {
    let input = &DATESHIFT_INTEGER_INPUTS[0];
    assert_eq!(
        input.availability,
        BuiltinIntegerInputAvailability::Documented
    );
    assert_eq!(input.classes.len(), 8);
    assert!(input.notes.contains("without a per-storage-class table"));
    assert!(input.notes.contains("settled compatibility coverage"));
}

#[test]
fn datetime_date_vectors_normalize_and_day_supports_modern_and_legacy_forms() {
    use crate::builtins::common::test_support::builtin_arguments;
    use futures::executor::block_on;
    let leap = run_datetime(vec![
        Value::Num(2024.),
        Value::Num(2.),
        Value::Num(29.),
        Value::Num(3.),
        Value::Num(4.),
        Value::Num(5.),
    ]);
    assert_eq!(
        block_on(parts::posixtime_builtin(None, leap.clone())).unwrap(),
        Value::Num(1709175845.)
    );
    assert_eq!(
        block_on(parts::quarter_builtin(None, leap.clone())).unwrap(),
        Value::Num(1.)
    );
    assert_eq!(
        block_on(parts::isweekend_builtin(None, leap.clone())).unwrap(),
        Value::Bool(false)
    );
    {
        let _outputs = crate::output_count::push_output_count(Some(3)).unwrap();
        assert_eq!(
            block_on(parts::ymd_builtin(None, leap.clone())).unwrap(),
            Value::output_list(vec![Value::Num(2024.), Value::Num(2.), Value::Num(29.)])
        );
        assert_eq!(
            block_on(parts::hms_builtin(None, leap)).unwrap(),
            Value::output_list(vec![Value::Num(3.), Value::Num(4.), Value::Num(5.)])
        );
    }
    let sunday = run_datetime(vec![Value::Num(2021.), Value::Num(1.), Value::Num(3.)]);
    assert_eq!(
        block_on(parts::isweekend_builtin(None, sunday.clone())).unwrap(),
        Value::Bool(true)
    );
    for (kind, number) in [
        ("weekofyear", 2.),
        ("iso-weekofyear", 53.),
        ("iso-weekofmonth", 5.),
    ] {
        assert_eq!(
            block_on(parts::week_builtin(
                None,
                sunday.clone(),
                builtin_arguments(vec![Value::from(kind)])
            ))
            .unwrap(),
            Value::Num(number)
        );
    }
    assert!(block_on(parts::week_builtin(
        None,
        sunday,
        builtin_arguments(vec![Value::from("invalid")])
    ))
    .is_err());
    for (month, day, hour, elapsed) in [(3., 10., 3., 2.5), (11., 3., 2., 3.5)] {
        let t = run_datetime(vec![
            Value::Num(2024.),
            Value::Num(month),
            Value::Num(day),
            Value::Num(hour),
            Value::Num(30.),
            Value::Num(0.),
            Value::from("TimeZone"),
            Value::from("America/New_York"),
        ]);
        assert_eq!(
            block_on(parts::isdst_builtin(None, t.clone())).unwrap(),
            Value::Bool(month == 3.)
        );
        let delta = block_on(parts::tzoffset_builtin(None, t.clone())).unwrap();
        let duration = block_on(parts::timeofday_builtin(None, t)).unwrap();
        let in_hours =
            |v: &Value| match crate::builtins::duration::duration_host_component(v).unwrap() {
                Value::Num(n) => *n * 24.,
                Value::Tensor(t) => t.as_f64_slice().unwrap()[0] * 24.,
                _ => panic!("expected duration days"),
            };
        assert_eq!(in_hours(&delta), if month == 3. { -4. } else { -5. });
        assert!((in_hours(&duration) - elapsed).abs() < 1e-9);
    }
    let datetime = run_datetime(vec![integer_tensor(
        runmat_value::IntegerStorage::I64(vec![2024, 13, 1]),
        vec![1, 3],
    )]);
    assert_eq!(
        datetime_string_array(&datetime).unwrap().unwrap().data(),
        vec!["01-Jan-2025".to_string()]
    );
    assert_eq!(
        futures::executor::block_on(day_builtin(
            None,
            datetime.clone(),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
                "dayofyear"
            )]),
        ))
        .unwrap(),
        Value::Num(1.0)
    );
    let names = futures::executor::block_on(day_builtin(
        None,
        datetime,
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from("shortname")]),
    ))
    .unwrap();
    let Value::Cell(names) = names else {
        panic!("expected cell names")
    };
    let Value::CharArray(name) = &names.data()[0] else {
        panic!("expected char name")
    };
    assert_eq!(
        runmat_value::decode_utf16_code_units(name.data()).unwrap(),
        "Wed"
    );
    assert_eq!(
        futures::executor::block_on(day_builtin(
            None,
            Value::from("2021/28/09"),
            crate::builtins::common::test_support::builtin_arguments(vec![Value::from(
                "yyyy/dd/mm"
            )]),
        ))
        .unwrap(),
        Value::Num(28.0)
    );
}

#[test]
fn datetime_supports_format_assignment() {
    let value = run_datetime(vec![Value::Num(2024.0), Value::Num(3.0), Value::Num(14.0)]);
    let updated = futures::executor::block_on(datetime_subsasgn(
        value,
        ".".to_string(),
        Value::String(FORMAT_FIELD.to_string().into()),
        Value::String("yyyy-MM-dd".to_string().into()),
    ))
    .expect("subsasgn");
    let rendered = datetime_display_text(&updated)
        .expect("display")
        .expect("datetime text");
    assert_eq!(rendered, "2024-03-14");
}

#[test]
fn datetime_supports_indexing_and_comparison() {
    let years = Value::Tensor(Tensor::new(vec![2024.0, 2025.0], vec![1, 2]).unwrap());
    let months = Value::Tensor(Tensor::new(vec![1.0, 6.0], vec![1, 2]).unwrap());
    let days = Value::Tensor(Tensor::new(vec![15.0, 20.0], vec![1, 2]).unwrap());
    let value = run_datetime(vec![years, months, days]);
    let fourth = Value::Cell(runmat_value::CellArray::new(vec![Value::Num(4.)], 1, 1).unwrap());
    let date = run_datetime(vec![Value::Num(2024.), Value::Num(2.), Value::Num(29.)]);
    let grown =
        futures::executor::block_on(datetime_subsasgn(value.clone(), "()".into(), fourth, date))
            .unwrap();
    grown.with_owned(|result| {
        let Value::Object(object) = result else {
            panic!("expected datetime")
        };
        let serials = serial_tensor_for_object(&object).unwrap();
        assert_eq!(serials.shape(), [1, 4]);
        let days = serials.materialize_f64();
        assert_eq!(days[0], serial_for_date(2024, 1, 15));
        assert!(days[2].is_nan());
        assert_eq!(days[3], serial_for_date(2024, 2, 29));
    });
    let payload = Value::Cell(runmat_value::CellArray::new(vec![Value::Num(2.0)], 1, 1).unwrap());
    let indexed =
        futures::executor::block_on(datetime_subsref(value.clone(), "()".to_string(), payload))
            .expect("subsref");
    let year = indexed
        .with_owned(|value| {
            futures::executor::block_on(year_builtin(
                None,
                value,
                crate::builtins::common::test_support::builtin_arguments(Vec::new()),
            ))
        })
        .expect("year");
    assert_eq!(year, Value::Num(2025.0));

    let lhs = run_datetime(vec![Value::Num(2024.0), Value::Num(1.0), Value::Num(1.0)]);
    let rhs = run_datetime(vec![Value::Num(2024.0), Value::Num(1.0), Value::Num(2.0)]);
    let cmp = futures::executor::block_on(datetime_lt(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![lhs, rhs]),
    ))
    .expect("lt");
    assert_eq!(cmp, Value::Bool(true));
}

#[test]
fn datetime_typed_integer_index_selectors_are_exact() {
    let years = integer_tensor(
        runmat_value::IntegerStorage::U16(vec![2024, 2025]),
        vec![1, 2],
    );
    let months = integer_tensor(runmat_value::IntegerStorage::U8(vec![1, 6]), vec![1, 2]);
    let days = integer_tensor(runmat_value::IntegerStorage::U8(vec![15, 20]), vec![1, 2]);
    let value = run_datetime(vec![years, months, days]);
    let payload = Value::Cell(
        runmat_value::CellArray::new(
            vec![integer_tensor(
                runmat_value::IntegerStorage::U64(vec![2]),
                vec![1, 1],
            )],
            1,
            1,
        )
        .unwrap(),
    );
    let indexed = futures::executor::block_on(datetime_subsref(value, "()".to_string(), payload))
        .expect("subsref");
    let year = indexed
        .with_owned(|value| {
            futures::executor::block_on(year_builtin(
                None,
                value,
                crate::builtins::common::test_support::builtin_arguments(Vec::new()),
            ))
        })
        .expect("year");
    assert_eq!(year, Value::Num(2025.0));
}

#[test]
fn datetime_and_duration_interoperate() {
    let start = run_datetime(
        vec![2024., 2., 29., 23., 59., 59.]
            .into_iter()
            .map(Value::Num)
            .collect(),
    );
    let end = run_datetime(
        vec![2024., 3., 1., 0., 0., 1.]
            .into_iter()
            .map(Value::Num)
            .collect(),
    );
    let elapsed = futures::executor::block_on(datetime_minus(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![end, start]),
    ))
    .unwrap();
    let days = crate::builtins::duration::duration_tensor_from_duration_value(&elapsed).unwrap();
    assert_eq!(days.as_f64_slice().unwrap()[0] * 86400., 2.);
    let before = 739312. - 1. / 86400.;
    let after = 739312. + 1. / 86400.;
    use runmat_value::zoned_datetime::shift_civil_days;
    assert_eq!(shift_civil_days(before, 2. / 86400.), after);
    assert_eq!(shift_civil_days(after, -2. / 86400.), before);
    let fractional = 739311.0_f64.next_up();
    assert_eq!(
        runmat_value::zoned_datetime::elapsed_civil_days(fractional, 739311.),
        fractional - 739311.
    );

    let lhs = run_datetime(vec![Value::Num(2024.0), Value::Num(1.0), Value::Num(1.0)]);
    let rhs = run_datetime(vec![Value::Num(2024.0), Value::Num(1.0), Value::Num(2.0)]);
    let delta = futures::executor::block_on(datetime_minus(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![rhs.clone(), lhs.clone()]),
    ))
    .expect("datetime minus datetime");
    assert!(crate::builtins::duration::is_duration_object(&delta));
    assert_eq!(
        crate::builtins::duration::duration_tensor_from_duration_value(&delta)
            .unwrap()
            .as_f64_slice()
            .unwrap(),
        vec![1.0]
    );

    let duration = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![1.0], vec![1, 1]).unwrap(),
        crate::builtins::duration::DEFAULT_DURATION_FORMAT,
    )
    .expect("duration");

    let round_trip = futures::executor::block_on(datetime_plus(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![
            lhs.clone(),
            duration.clone(),
        ]),
    ))
    .expect("plus");
    let round_trip_text = datetime_display_text(&round_trip)
        .expect("datetime display")
        .expect("datetime text");
    assert_eq!(round_trip_text, "02-Jan-2024");

    let restored = futures::executor::block_on(datetime_minus(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![rhs, duration]),
    ))
    .expect("minus duration");
    let restored_text = datetime_display_text(&restored)
        .expect("datetime display")
        .expect("datetime text");
    assert_eq!(restored_text, "01-Jan-2024");
}

#[test]
fn legacy_date_conversion_and_query_helpers_work() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    use crate::builtins::common::test_support::builtin_arguments;
    for (text, year) in [
        ("01-Mar-49", 2049),
        ("01-Mar-50", 1950),
        ("01-Mar-00", 2000),
    ] {
        let fmt = Value::from("dd-mmm-yy");
        let pivot = Value::Num(1950.0);
        let n = futures::executor::block_on(datenum_builtin_source(vec![
            Value::from(text),
            fmt.clone(),
            pivot.clone(),
        ]))
        .unwrap();
        assert_eq!(n, Value::Num(serial_for_date(year, 3, 1)));
        let parts = futures::executor::block_on(datevec_builtin(
            None,
            Value::from(text),
            builtin_arguments(vec![fmt, pivot]),
        ))
        .unwrap();
        let Value::Tensor(parts) = parts else {
            panic!("expected date vector")
        };
        assert_eq!(&parts.materialize_f64()[..3], &[year as f64, 3.0, 1.0]);
    }
    assert!(futures::executor::block_on(datenum_builtin_source(vec![
        Value::from("29-Feb-00"),
        Value::from("dd-mmm-yy"),
        Value::Num(1900.0)
    ]))
    .is_err());
    let serial = serial_for_date(2024, 3, 14);
    let date_vector = futures::executor::block_on(datevec_builtin(
        None,
        Value::Num(serial),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect("datevec");
    let Value::Tensor(date_vector) = date_vector else {
        panic!("expected datevec tensor");
    };
    assert_eq!(date_vector.shape(), [1, 6]);
    assert_eq!(&date_vector.materialize_f64()[..3], &[2024.0, 3.0, 14.0]);

    let round_trip = futures::executor::block_on(datenum_builtin_source(vec![Value::Tensor(
        date_vector.clone(),
    )]))
    .expect("datenum");
    assert_eq!(round_trip, Value::Num(serial));
    let date_only_round_trip =
        futures::executor::block_on(datenum_builtin_source(vec![Value::Tensor(
            Tensor::new(vec![2024.0, 3.0, 14.0], vec![1, 3]).unwrap(),
        )]))
        .expect("datenum date vector");
    assert_eq!(date_only_round_trip, Value::Num(serial));

    let text = futures::executor::block_on(datestr_builtin_source(
        Value::Num(serial),
        vec![Value::from("yyyy-mm-dd")],
    ))
    .expect("datestr");
    let Value::CharArray(text) = text else {
        panic!("expected datestr char array");
    };
    assert_eq!(
        runmat_value::decode_utf16_code_units(text.data()).unwrap(),
        "2024-03-14"
    );
    let text_from_datevec = futures::executor::block_on(datestr_builtin_source(
        Value::Tensor(Tensor::new(vec![2024.0, 3.0, 14.0], vec![1, 3]).unwrap()),
        vec![Value::from("yyyy-mm-dd")],
    ))
    .expect("datestr date vector");
    let Value::CharArray(text_from_datevec) = text_from_datevec else {
        panic!("expected datestr char array");
    };
    assert_eq!(
        runmat_value::decode_utf16_code_units(text_from_datevec.data()).unwrap(),
        "2024-03-14"
    );

    let january = serial_for_date(2027, 1, 4);
    for (format, expected) in [
        (vec![Value::from("dd-mmm-yyyy")], "04-Jan-2027"),
        (vec![Value::from("yyyy-mm-dd")], "2027-01-04"),
        (vec![Value::Num(1.0)], "04-Jan-2027"),
        (vec![Value::Num(29.0)], "2027-01-04"),
        (vec![Value::from("QQ-YYYY")], "Q1-2027"),
        (vec![Value::Num(27.0)], "Q1-2027"),
        (Vec::new(), "04-Jan-2027"),
        (vec![Value::from("local")], "04-Jan-2027"),
        (vec![Value::Num(29.0), Value::from("local")], "2027-01-04"),
    ] {
        let rendered =
            futures::executor::block_on(datestr_builtin_source(Value::Num(january), format))
                .expect("legacy datestr format");
        let Value::CharArray(rendered) = rendered else {
            panic!("expected datestr character row");
        };
        assert_eq!(
            runmat_value::decode_utf16_code_units(rendered.data()).unwrap(),
            expected
        );
    }
    for format in [Value::from("HH:MM PM"), Value::Num(16.0)] {
        let rendered = futures::executor::block_on(datestr_builtin_source(
            Value::Num(january + 0.25),
            vec![format],
        ))
        .expect("space-padded twelve-hour format");
        let Value::CharArray(rendered) = rendered else {
            panic!("expected datestr character row");
        };
        assert_eq!(
            runmat_value::decode_utf16_code_units(rendered.data()).unwrap(),
            " 6:00 AM"
        );
    }
    let midnight_explicit = futures::executor::block_on(datestr_builtin_source(
        Value::Num(january),
        vec![Value::Num(0.0)],
    ))
    .expect("explicit datestr time");
    let Value::CharArray(midnight_explicit) = midnight_explicit else {
        panic!("expected datestr character row");
    };
    assert_eq!(
        runmat_value::decode_utf16_code_units(midnight_explicit.data()).unwrap(),
        "04-Jan-2027 00:00:00"
    );
    let mixed_default = futures::executor::block_on(datestr_builtin_source(
        Value::Tensor(Tensor::new(vec![january, january + 0.5], vec![1, 2]).unwrap()),
        Vec::new(),
    ))
    .expect("one default format for the whole input");
    let Value::CharArray(mixed_default) = mixed_default else {
        panic!("expected datestr character rows");
    };
    assert_eq!(mixed_default.rows, 2);
    let width = mixed_default.cols;
    assert_eq!(
        runmat_value::decode_utf16_code_units(&mixed_default.data()[..width]).unwrap(),
        "04-Jan-2027 00:00:00"
    );
    assert_eq!(
        runmat_value::decode_utf16_code_units(&mixed_default.data()[width..]).unwrap(),
        "04-Jan-2027 12:00:00"
    );
    let subsecond = futures::executor::block_on(datestr_builtin_source(
        Value::Num(january + 0.001 / 86_400.0),
        Vec::new(),
    ))
    .expect("subsecond midnight retains the default time field");
    let Value::CharArray(subsecond) = subsecond else {
        panic!("expected datestr character row");
    };
    assert_eq!(
        runmat_value::decode_utf16_code_units(subsecond.data()).unwrap(),
        "04-Jan-2027 00:00:00"
    );
    for pattern in ["mm-mm-yyyy", "HH PM PM", "QQ-mm-yyyy", "AM"] {
        assert!(
            futures::executor::block_on(datestr_builtin_source(
                Value::Num(january),
                vec![Value::from(pattern)],
            ))
            .is_err(),
            "{pattern}"
        );
    }
    for code in [-2.0, 32.0, 0.5, f64::NAN, f64::INFINITY] {
        assert!(
            futures::executor::block_on(datestr_builtin_source(
                Value::Num(january),
                vec![Value::Num(code)],
            ))
            .is_err(),
            "invalid format code {code}"
        );
    }
    assert!(futures::executor::block_on(datestr_builtin_source(
        Value::Num(january),
        vec![integer_tensor(
            runmat_value::IntegerStorage::I64(vec![1]),
            vec![1, 1]
        )],
    ))
    .is_err());

    let rendered = futures::executor::block_on(datestr_builtin_source(
        Value::from("01-Mar-49"),
        vec![Value::from("yyyy-mm-dd"), Value::Num(1950.0)],
    ))
    .unwrap();
    let Value::CharArray(rendered) = rendered else {
        panic!("expected date text")
    };
    assert_eq!(
        runmat_value::decode_utf16_code_units(rendered.data()).unwrap(),
        "2049-03-01"
    );
    let weekday = futures::executor::block_on(weekday_builtin_source(
        Value::Num(serial),
        vec![Value::from("long"), Value::from("en_US")],
    ))
    .expect("weekday");
    assert_eq!(weekday, Value::Num(5.0));
    assert_eq!(
        futures::executor::block_on(eomday_builtin(Value::Num(2024.0), Value::Num(2.0)))
            .expect("eomday"),
        Value::Num(29.0)
    );
    assert_eq!(
        futures::executor::block_on(etime_builtin(
            Value::Tensor(Tensor::new(vec![2024.0, 1.0, 2.0, 0.0, 0.0, 0.0], vec![1, 6]).unwrap(),),
            Value::Tensor(Tensor::new(vec![2024.0, 1.0, 1.0, 0.0, 0.0, 0.0], vec![1, 6]).unwrap(),),
        ))
        .expect("etime"),
        Value::Num(SECONDS_PER_DAY)
    );
    assert_eq!(
        futures::executor::block_on(isbetween_builtin(
            None,
            Value::Num(serial),
            Value::Num(serial - 1.0),
            Value::Num(serial + 1.0),
        ))
        .expect("isbetween"),
        Value::Bool(true)
    );
}

#[test]
fn legacy_datevec_single_output_is_a_six_column_matrix() {
    let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
    let serial = serial_for_date(2024, 3, 14);
    let value = futures::executor::block_on(datevec_builtin(
        None,
        Value::Num(serial),
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect("date vector");
    let Value::Tensor(matrix) = value else {
        panic!("single output must be the full date-vector matrix");
    };
    assert_eq!(matrix.shape(), [1, 6]);
    assert_eq!(&matrix.materialize_f64()[..3], &[2024.0, 3.0, 14.0]);
}

#[test]
fn two_by_three_date_vectors_keep_both_rows() {
    let vectors =
        Tensor::new(vec![2024.0, 2024.0, 3.0, 3.0, 14.0, 15.0], vec![2, 3]).expect("date vectors");
    let serials = futures::executor::block_on(datenum_builtin_source(vec![Value::Tensor(vectors)]))
        .expect("two dates");
    let Value::Tensor(serials) = serials else {
        panic!("two input rows must yield two serial dates");
    };
    assert_eq!(serials.shape(), [2, 1]);
    assert_eq!(
        serials.materialize_f64(),
        vec![serial_for_date(2024, 3, 14), serial_for_date(2024, 3, 15)]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn datevec_tensor_preserves_dense_rank_one_row_and_rank_zero_empty_columns() {
    let row = Tensor::new(vec![2024.0, 3.0, 14.0, 0.0, 0.0, 0.0], vec![6]).unwrap();
    let serial = datenum_from_datevec_tensor(&row, "datenum")
        .expect("rank-one six-component date vector is one row");
    assert_eq!(serial.shape(), [1, 1]);
    assert_eq!(serial.materialize_f64(), vec![serial_for_date(2024, 3, 14)]);

    let scalar = Tensor::new(vec![2024.0], Vec::new()).unwrap();
    let error = datenum_from_datevec_tensor(&scalar, "datenum")
        .expect_err("rank-zero date vector has no six-column matrix geometry");
    assert!(error
        .message()
        .contains("date vectors must have six columns"));
}

#[test]
fn legacy_weekday_names_use_short_char_rows_by_default_and_long_on_request() {
    let _outputs = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    let serial = serial_for_date(2024, 3, 14);
    for (options, expected) in [
        (Vec::new(), "Thurs"),
        (vec![Value::from("long")], "Thursday"),
        (vec![Value::from("LONG")], "Thursday"),
    ] {
        let result =
            futures::executor::block_on(weekday_builtin_source(Value::Num(serial), options))
                .expect("weekday names");
        let Value::OutputList(outputs) = result else {
            panic!("two outputs expected");
        };
        assert_eq!(outputs[0], Value::Num(5.0));
        let Value::CharArray(names) = &outputs[1] else {
            panic!("day names must be character rows");
        };
        assert_eq!(
            runmat_value::decode_utf16_code_units(names.data()).unwrap(),
            expected
        );
    }
}

#[test]
fn legacy_date_array_shapes_follow_each_operation_contract() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let years = Value::Tensor(Tensor::new(vec![2024.0, 2025.0], vec![2, 1]).unwrap());
    let months = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap());
    let eomday_error = futures::executor::block_on(eomday_builtin(years, months))
        .expect_err("distinct non-scalar shapes must not broadcast");
    assert!(eomday_error.message().contains("matching sizes"));

    let dates = Value::Tensor(Tensor::new(vec![739_000.0, 739_002.0], vec![2, 1]).unwrap());
    let lower =
        Value::Tensor(Tensor::new(vec![738_999.0, 739_001.0, 739_003.0], vec![1, 3]).unwrap());
    let between =
        futures::executor::block_on(isbetween_builtin(None, dates, lower, Value::Num(739_002.0)))
            .expect("isbetween must implicitly expand compatible shapes");
    let Value::LogicalArray(between) = between else {
        panic!("non-scalar comparison must return a logical array");
    };
    assert_eq!(between.shape, vec![2, 3]);
    assert_eq!(between.data, vec![1, 1, 0, 1, 0, 0]);

    let mismatch = futures::executor::block_on(isbetween_builtin(
        None,
        Value::Tensor(Tensor::new(vec![739_000.0, 739_001.0], vec![2, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![738_999.0; 3], vec![3, 1]).unwrap()),
        Value::Num(739_002.0),
    ))
    .expect_err("incompatible dimension sizes must fail");
    assert!(mismatch.message().contains("size mismatch"));

    let empty = futures::executor::block_on(isbetween_builtin(
        None,
        Value::Tensor(Tensor::new(Vec::new(), vec![0, 1]).unwrap()),
        Value::Tensor(Tensor::new(vec![739_000.0; 3], vec![1, 3]).unwrap()),
        Value::Num(739_002.0),
    ))
    .expect("empty and singleton dimensions are compatible");
    let Value::LogicalArray(empty) = empty else {
        panic!("empty comparison must remain a logical array");
    };
    assert_eq!(empty.shape, vec![0, 3]);
    assert!(empty.data.is_empty());

    let preserved = futures::executor::block_on(isbetween_builtin(
        None,
        Value::Tensor(Tensor::new(Vec::new(), vec![0, 3]).unwrap()),
        Value::Num(739_000.0),
        Value::Num(739_002.0),
    ))
    .expect("empty non-scalar shape must survive scalar bounds");
    let Value::LogicalArray(preserved) = preserved else {
        panic!("empty comparison must remain a logical array");
    };
    assert_eq!(preserved.shape, vec![0, 3]);
}

#[test]
fn legacy_date_extensions_reject_before_provider_access_in_matlab_mode() {
    let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
    let typed = integer_tensor(runmat_value::IntegerStorage::U32(vec![739_000]), vec![1, 1]);
    let typed_error = futures::executor::block_on(datevec_builtin(
        None,
        typed,
        crate::builtins::common::test_support::builtin_arguments(vec![]),
    ))
    .expect_err("typed legacy serial is an extension");
    assert_eq!(
        typed_error.identifier(),
        Some("RunMat:compatibility:LegacyDatetimeTypedNumericExtension")
    );

    let partial = futures::executor::block_on(datenum_builtin_source(vec![
        Value::Num(2024.0),
        Value::Num(3.0),
        Value::Num(14.0),
        Value::Num(1.0),
    ]))
    .expect_err("four-component datenum is an extension");
    assert_eq!(
        partial.identifier(),
        Some("RunMat:compatibility:DatenumPartialComponentsExtension")
    );

    let serial = serial_for_date(2024, 3, 14);
    let between = futures::executor::block_on(isbetween_builtin(
        None,
        Value::Num(serial),
        Value::Num(serial - 1.0),
        Value::Num(serial + 1.0),
    ))
    .expect_err("numeric isbetween is an extension");
    assert_eq!(
        between.identifier(),
        Some("RunMat:compatibility:IsbetweenSerialDateExtension")
    );

    let resident = unregistered_resident(vec![1, 1]);
    let error = futures::executor::block_on(weekday_builtin_source(
        Value::GpuTensor(resident.handle.clone()),
        Vec::new(),
    ))
    .expect_err("resident date is an extension");
    assert_eq!(
        error.identifier(),
        Some("RunMat:compatibility:DatetimeGpuInputExtension")
    );
    let bound =
        datetime_object_from_serials(None, vec![serial], vec![1, 1], DEFAULT_DATETIME_FORMAT)
            .expect("datetime bound");
    let between_error = futures::executor::block_on(isbetween_builtin(
        None,
        Value::GpuTensor(resident.handle.clone()),
        bound.clone(),
        bound,
    ))
    .expect_err("resident date comparison must gate before provider access");
    assert_eq!(
        between_error.identifier(),
        Some("RunMat:compatibility:DatetimeGpuInputExtension")
    );
    assert_eq!(resident.probe.retirements(), 0);
    resident.handle.release().expect("release owner allocation");
    assert_eq!(resident.probe.retirements(), 1);
}

#[test]
fn legacy_date_output_counts_reject_unsupported_requests() {
    let serial = serial_for_date(2024, 3, 14);
    {
        let _outputs = crate::output_count::push_output_count(Some(7)).expect("output-count scope");
        let err = futures::executor::block_on(datevec_builtin(
            None,
            Value::Num(serial),
            crate::builtins::common::test_support::builtin_arguments(vec![]),
        ))
        .expect_err("datevec has six components");
        assert!(err.message().contains("at most six outputs"));
    }
    {
        let _outputs = crate::output_count::push_output_count(Some(3)).expect("output-count scope");
        let err =
            futures::executor::block_on(weekday_builtin_source(Value::Num(serial), Vec::new()))
                .expect_err("weekday has two outputs");
        assert!(err.message().contains("at most two outputs"));
    }
}

#[test]
fn datenum_typed_integer_date_vector_reads_exact_storage() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let serial = serial_for_date(2024, 3, 14);
    let typed_date_vector = Tensor::new_integer(
        runmat_value::IntegerStorage::U16(vec![2024, 3, 14]),
        vec![1, 3],
    )
    .expect("typed date vector");
    let typed_round_trip =
        futures::executor::block_on(datenum_builtin_source(vec![Value::Tensor(
            typed_date_vector,
        )]))
        .expect("datenum typed date vector");
    assert_eq!(typed_round_trip, Value::Num(serial));
}

#[test]
fn datenum_typed_integer_serials_read_exact_storage() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let serial = serial_for_date(2024, 3, 14).floor() as u32;
    let scalar = Tensor::new_integer(runmat_value::IntegerStorage::U32(vec![serial]), vec![1, 1])
        .expect("typed serial");
    let scalar_out =
        futures::executor::block_on(datenum_builtin_source(vec![Value::Tensor(scalar)]))
            .expect("datenum typed scalar serial");
    assert_eq!(scalar_out, Value::Num(f64::from(serial)));

    let vector = Tensor::new_integer(
        runmat_value::IntegerStorage::U32(vec![serial, serial + 1]),
        vec![1, 2],
    )
    .expect("typed serial vector");
    let vector_out =
        futures::executor::block_on(datenum_builtin_source(vec![Value::Tensor(vector)]))
            .expect("datenum typed vector serial");
    let Value::Tensor(vector_out) = vector_out else {
        panic!("expected datenum vector tensor");
    };
    assert_eq!(vector_out.shape(), [1, 2]);
    assert_eq!(
        vector_out.materialize_f64(),
        vec![f64::from(serial), f64::from(serial + 1)]
    );
}

#[test]
fn calendar_duration_helpers_and_datetime_arithmetic_work() {
    let one_month =
        futures::executor::block_on(calmonths_builtin(Value::Num(1.0))).expect("calmonths");
    assert_eq!(
        iscalendarduration_builtin(one_month.clone()).expect("predicate"),
        Value::Bool(true)
    );
    assert_eq!(
        futures::executor::block_on(calmonths_builtin(one_month.clone()))
            .expect("calmonths convert"),
        Value::Num(1.0)
    );

    let jan31 = run_datetime(vec![
        Value::from("2024-01-31"),
        Value::from("Format"),
        Value::from("yyyy-MM-dd"),
    ]);
    let shifted = futures::executor::block_on(datetime_plus(
        None,
        crate::builtins::common::test_support::builtin_arguments(vec![jan31.clone(), one_month]),
    ))
    .expect("plus");
    let rendered = datetime_string_array(&shifted)
        .expect("string array")
        .expect("datetime strings");
    assert_eq!(rendered.data(), vec!["2024-02-29".to_string()]);

    let end = run_datetime(vec![
        Value::from("2024-03-31"),
        Value::from("Format"),
        Value::from("yyyy-MM-dd"),
    ]);
    let opts = crate::builtins::common::test_support::builtin_arguments;
    let step = futures::executor::block_on(super::parts::between_builtin(
        None,
        shifted.clone(),
        end,
        opts(vec![
            Value::from("months"),
            Value::from("ArithmeticMethod"),
            Value::from("endofmonth"),
        ]),
    ))
    .unwrap();
    let restored =
        futures::executor::block_on(datetime_plus(None, opts(vec![shifted.clone(), step])))
            .unwrap();
    assert_eq!(
        datetime_string_array(&restored).unwrap().unwrap().data(),
        vec!["2024-03-31".to_string()]
    );
    let reversed = futures::executor::block_on(super::parts::between_builtin(
        None,
        shifted,
        jan31,
        opts(vec![]),
    ))
    .unwrap();
    let parts = Interval::read(&reversed).unwrap();
    assert_eq!(parts.months.materialize_f64(), vec![0.0]);
    assert_eq!(parts.days.materialize_f64(), vec![-29.0]);
    let times = datetime_object_from_serials(
        None,
        vec![735000., 735002., 735004., 735011.],
        vec![2, 2],
        "yyyy-MM-dd",
    )
    .unwrap();
    let delta = futures::executor::block_on(super::parts::caldiff_builtin(
        None,
        times,
        opts(vec![Value::from("days"), Value::Num(2.)]),
    ))
    .unwrap();
    let delta = Interval::read(&delta).unwrap();
    assert_eq!(delta.days.shape(), &[2, 1]);
    assert_eq!(delta.days.materialize_f64(), vec![4., 9.]);

    let duration = futures::executor::block_on(calendar_duration_builtin_source(
        None,
        vec![Value::Num(1.0), Value::Num(2.0), Value::Num(3.0)],
    ))
    .expect("calendarDuration");
    let (months, days) = calendar_duration_tensors_from_value(&duration).expect("components");
    assert_eq!(months.materialize_f64(), vec![14.0]);
    assert_eq!(days.materialize_f64(), vec![3.0]);

    assert!(futures::executor::block_on(calyears_builtin(Value::Num(f64::MAX))).is_err());
    assert!(
        futures::executor::block_on(calendar_duration_builtin_source(
            None,
            vec![Value::Num(f64::MAX), Value::Num(f64::MAX), Value::Num(0.0),]
        ))
        .is_err()
    );
}

#[test]
fn business_day_helpers_use_weekends_and_holidays() {
    let _runmat = crate::compatibility::push_runmat_extensions_enabled(true);
    let new_year = serial_for_date(2024, 1, 1);
    let friday = serial_for_date(2024, 1, 5);
    let saturday = serial_for_date(2024, 1, 6);
    let business = |date, args| {
        futures::executor::block_on(super::business_day_builtins::busdate_builtin(
            None,
            date,
            crate::builtins::common::test_support::builtin_arguments(args),
        ))
    };
    assert_eq!(
        business(Value::from("3-Jul-2001"), vec![]).unwrap(),
        Value::Num(731037.)
    );
    assert_eq!(
        business(Value::Num(friday), vec![Value::Num(-1.)]).unwrap(),
        Value::Num(friday - 1.)
    );
    assert_eq!(
        business(
            Value::Num(serial_for_date(2024, 5, 31)),
            vec![Value::from("modifiedfollow")]
        )
        .unwrap(),
        Value::Num(serial_for_date(2024, 5, 30))
    );
    assert_eq!(
        business(
            Value::Num(friday),
            vec![Value::Num(1.), Value::Num(friday + 3.)]
        )
        .unwrap(),
        Value::Num(friday + 4.)
    );
    assert!(business(Value::Num(friday), vec![Value::Num(0.)]).is_err());
    let mask = futures::executor::block_on(isbusday_builtin_source(
        Value::Tensor(Tensor::new(vec![new_year, friday, saturday], vec![1, 3]).unwrap()),
        Vec::new(),
    ))
    .expect("isbusday");
    let Value::LogicalArray(mask) = mask else {
        panic!("expected isbusday logical array");
    };
    assert_eq!(mask.data, vec![0, 1, 0]);

    assert_eq!(
        futures::executor::block_on(isbusday_builtin_source(
            Value::Num(friday),
            vec![Value::Num(friday)],
        ))
        .expect("custom holiday"),
        Value::Bool(false)
    );

    assert_eq!(
        futures::executor::block_on(isbusday_builtin_source(
            Value::Num(saturday),
            vec![
                Value::Num(f64::NAN),
                Value::Tensor(
                    Tensor::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![1, 7]).unwrap()
                )
            ],
        ))
        .expect("Saturday trading with custom weekend"),
        Value::Bool(true)
    );

    let business_days = futures::executor::block_on(busdays_builtin_source(
        Value::Num(friday),
        Value::Num(friday + 3.0),
        Vec::new(),
    ))
    .expect("busdays");
    let Value::Tensor(business_days) = business_days else {
        panic!("expected busdays tensor");
    };
    assert_eq!(business_days.materialize_f64(), vec![friday, friday + 3.0]);

    let monthly = futures::executor::block_on(busdays_builtin_source(
        Value::Num(serial_for_date(2024, 1, 5)),
        Value::Num(serial_for_date(2024, 3, 8)),
        vec![Value::String("monthly".into())],
    ))
    .expect("monthly business dates");
    let Value::Tensor(monthly) = monthly else {
        panic!("expected monthly serial dates");
    };
    assert_eq!(monthly.shape(), [3, 1]);
    assert_eq!(
        monthly.materialize_f64(),
        vec![
            serial_for_date(2024, 1, 31),
            serial_for_date(2024, 2, 29),
            serial_for_date(2024, 3, 28)
        ]
    );

    assert_eq!(
        futures::executor::block_on(days252bus_builtin_source(
            Value::Num(friday),
            Value::Num(friday + 3.0),
            Vec::new(),
        ))
        .expect("days252bus"),
        Value::Num(2.0)
    );
    assert_eq!(
        futures::executor::block_on(daysdif_builtin_source(
            Value::Num(friday),
            Value::Num(friday + 3.0),
            Vec::new(),
        ))
        .expect("daysdif"),
        Value::Num(3.0)
    );
    let typed_basis =
        Tensor::new_integer(runmat_value::IntegerStorage::U8(vec![1]), vec![1, 1]).expect("basis");
    assert_eq!(
        futures::executor::block_on(daysdif_builtin_source(
            Value::Num(serial_for_date(2024, 1, 30)),
            Value::Num(serial_for_date(2024, 2, 29)),
            vec![Value::Tensor(typed_basis)],
        ))
        .expect("daysdif typed basis"),
        Value::Num(29.0)
    );
    let sia_basis = || vec![Value::Num(1.0)];
    assert_eq!(
        futures::executor::block_on(daysdif_builtin_source(
            Value::Num(serial_for_date(2023, 2, 28)),
            Value::Num(serial_for_date(2023, 3, 1)),
            sia_basis(),
        ))
        .expect("SIA last-February start"),
        Value::Num(1.0)
    );
    assert_eq!(
        futures::executor::block_on(daysdif_builtin_source(
            Value::Num(serial_for_date(2023, 2, 28)),
            Value::Num(serial_for_date(2024, 2, 29)),
            sia_basis(),
        ))
        .expect("SIA both dates last February"),
        Value::Num(360.0)
    );
    assert!(futures::executor::block_on(daysdif_builtin_source(
        Value::Num(friday),
        Value::Num(friday + 3.0),
        vec![Value::Num(13.0)],
    ))
    .is_err());
    assert!(futures::executor::block_on(daysdif_builtin_source(
        Value::Num(friday),
        Value::Num(friday + 3.0),
        vec![Value::Num(0.5)],
    ))
    .is_err());
    assert_eq!(
        futures::executor::block_on(fbusdate_builtin_source(
            Value::Num(2024.0),
            Value::Num(1.0),
            Vec::new(),
        ))
        .expect("fbusdate"),
        Value::Num(serial_for_date(2024, 1, 2))
    );
    assert_eq!(
        futures::executor::block_on(lbusdate_builtin_source(
            Value::Num(2024.0),
            Value::Num(6.0),
            Vec::new(),
        ))
        .expect("lbusdate"),
        Value::Num(serial_for_date(2024, 6, 28))
    );
    assert_eq!(
        futures::executor::block_on(isbusday_builtin_source(
            Value::Num(serial_for_date(2021, 12, 31)),
            Vec::new(),
        ))
        .expect("NYSE did not observe Saturday New Year's Day on Friday"),
        Value::Bool(true)
    );
    assert_eq!(
        futures::executor::block_on(lbusdate_builtin_source(
            Value::Num(2021.0),
            Value::Num(12.0),
            Vec::new(),
        ))
        .expect("2021 December last business day"),
        Value::Num(serial_for_date(2021, 12, 31))
    );
    let weekend =
        Value::Tensor(Tensor::new(vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], vec![1, 7]).unwrap());
    assert_eq!(
        futures::executor::block_on(fbusdate_builtin_source(
            Value::Num(2003.0),
            Value::Num(3.0),
            vec![
                Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
                weekend
            ],
        ))
        .expect("Saturday trading"),
        Value::Num(serial_for_date(2003, 3, 1))
    );
    let datetime_output = futures::executor::block_on(lbusdate_builtin_source(
        Value::Num(2024.0),
        Value::Num(6.0),
        vec![
            Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
            Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
            Value::String("datetime".into()),
        ],
    ))
    .expect("datetime output type");
    assert!(is_datetime_object(&datetime_output));
    assert_eq!(
        serials_from_datetime_value(&datetime_output)
            .unwrap()
            .materialize_f64(),
        vec![serial_for_date(2024, 6, 28)]
    );

    let holidays = futures::executor::block_on(holidays_builtin_source(vec![Value::Num(2024.0)]))
        .expect("holidays");
    let serials = serials_from_datetime_value(&holidays).expect("holiday serials");
    assert!(serials
        .materialize_f64()
        .contains(&serial_for_date(2024, 1, 1)));

    let serial_holidays = futures::executor::block_on(holidays_builtin_source(vec![
        Value::Num(serial_for_date(2024, 1, 1)),
        Value::Num(serial_for_date(2024, 1, 3)),
    ]))
    .expect("serial holiday range");
    let Value::Tensor(serial_holidays) = serial_holidays else {
        panic!("numeric date range should return serial dates");
    };
    assert_eq!(
        serial_holidays.materialize_f64(),
        vec![serial_for_date(2024, 1, 1)]
    );

    let alternate = futures::executor::block_on(holidays_builtin_source(vec![
        Value::Num(serial_for_date(2024, 1, 1)),
        Value::Num(serial_for_date(2024, 1, 31)),
        Value::Tensor(
            Tensor::new(
                vec![
                    serial_for_date(2023, 12, 31),
                    serial_for_date(2024, 1, 15),
                    serial_for_date(2024, 1, 15),
                    serial_for_date(2024, 2, 1),
                ],
                vec![1, 4],
            )
            .unwrap(),
        ),
    ]))
    .expect("alternate holiday list");
    let Value::Tensor(alternate) = alternate else {
        panic!("numeric alternate holidays should remain serial dates");
    };
    assert_eq!(
        alternate.materialize_f64(),
        vec![serial_for_date(2024, 1, 15)]
    );

    assert!(futures::executor::block_on(fbusdate_builtin_source(
        Value::Num(2024.0),
        Value::Num(2.0),
        vec![Value::Tensor(
            Tensor::new(
                (1..=29).map(|day| serial_for_date(2024, 2, day)).collect(),
                vec![1, 29],
            )
            .unwrap()
        )],
    ))
    .is_err());

    let typed_year =
        Tensor::new_integer(runmat_value::IntegerStorage::U16(vec![2024]), vec![1, 1]).unwrap();
    let holidays =
        futures::executor::block_on(holidays_builtin_source(vec![Value::Tensor(typed_year)]))
            .expect("holidays from typed year");
    let serials = serials_from_datetime_value(&holidays).expect("holiday serials");
    assert!(serials
        .materialize_f64()
        .contains(&serial_for_date(2024, 1, 1)));

    let _matlab = crate::compatibility::push_runmat_extensions_enabled(false);
    assert!(
        futures::executor::block_on(holidays_builtin_source(vec![Value::Num(2024.0)])).is_err()
    );
}

#[test]
fn business_day_extensions_gate_before_resident_access() {
    let _matlab = crate::compatibility::push_runmat_extensions_enabled(false);
    let date = Value::Num(serial_for_date(2024, 1, 2));
    let typed = integer_tensor(runmat_value::IntegerStorage::U32(vec![739_253]), vec![1, 1]);
    let typed_error =
        futures::executor::block_on(daysdif_builtin_source(typed, date.clone(), Vec::new()))
            .expect_err("typed legacy date is an extension");
    assert_eq!(
        typed_error.identifier(),
        Some("RunMat:compatibility:BusinessDayTypedLegacySerialExtension")
    );

    let logical_error = futures::executor::block_on(daysdif_builtin_source(
        date.clone(),
        date.clone(),
        vec![Value::Bool(true)],
    ))
    .expect_err("logical Basis is an extension");
    assert_eq!(
        logical_error.identifier(),
        Some("RunMat:compatibility:DatetimeLogicalInputExtension")
    );

    let allocation = unregistered_resident(vec![1, 1]);
    let resident_error = futures::executor::block_on(isbusday_builtin_source(
        Value::GpuTensor(allocation.handle.clone()),
        Vec::new(),
    ))
    .expect_err("resident date is gated before provider lookup");
    assert_eq!(
        resident_error.identifier(),
        Some("RunMat:compatibility:DatetimeGpuInputExtension")
    );
    assert_eq!(allocation.probe.retirements(), 0);
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 1);

    let weekend = runmat_value::LogicalArray::new(vec![1, 0, 0, 0, 0, 0, 1], vec![1, 7]).unwrap();
    assert!(futures::executor::block_on(isbusday_builtin_source(
        date,
        vec![
            Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
            Value::LogicalArray(weekend)
        ],
    ))
    .is_ok());
}

#[test]
fn every_business_day_entrypoint_rejects_resident_input_before_provider_access() {
    let _matlab = crate::compatibility::push_runmat_extensions_enabled(false);
    let allocation = unregistered_resident(vec![1, 1]);
    let resident = Value::GpuTensor(allocation.handle.clone());
    let date = Value::Num(serial_for_date(2024, 1, 2));
    let cases = [
        futures::executor::block_on(isbusday_builtin_source(resident.clone(), Vec::new())),
        futures::executor::block_on(holidays_builtin_source(vec![
            date.clone(),
            resident.clone(),
        ])),
        futures::executor::block_on(busdays_builtin_source(
            date.clone(),
            resident.clone(),
            Vec::new(),
        )),
        futures::executor::block_on(days252bus_builtin_source(
            date.clone(),
            resident.clone(),
            Vec::new(),
        )),
        futures::executor::block_on(daysdif_builtin_source(
            date.clone(),
            resident.clone(),
            Vec::new(),
        )),
        futures::executor::block_on(fbusdate_builtin_source(
            Value::Num(2024.0),
            resident.clone(),
            Vec::new(),
        )),
        futures::executor::block_on(lbusdate_builtin_source(
            Value::Num(2024.0),
            resident,
            Vec::new(),
        )),
    ];
    for result in cases {
        assert_eq!(
            result
                .expect_err("strict-mode resident input must reject")
                .identifier(),
            Some("RunMat:compatibility:DatetimeGpuInputExtension")
        );
    }
    assert_eq!(allocation.probe.retirements(), 0);
    allocation.handle.release().unwrap();
    assert_eq!(allocation.probe.retirements(), 1);
}

/// MATLAB R2026a isnat: a logical array the size of the datetime input,
/// true at NaT; any other class is an error.
#[test]
fn isnat_marks_nat_elements_with_the_input_shape() {
    let value = datetime_object_from_serial_tensor(
        None,
        Tensor::new(vec![738000.0, f64::NAN, 738100.0, f64::NAN], vec![2, 2]).unwrap(),
        DEFAULT_DATETIME_FORMAT,
    )
    .expect("datetime object");
    let mask = isnat_builtin(None, value).expect("isnat");
    let Value::LogicalArray(mask) = mask else {
        panic!("isnat returns a logical array: {mask:?}")
    };
    assert_eq!(mask.shape, vec![2, 2]);
    assert_eq!(mask.data, vec![0, 1, 0, 1]);
    let empty = datetime_object_from_serial_tensor(
        None,
        Tensor::new(Vec::new(), vec![0, 3]).unwrap(),
        DEFAULT_DATETIME_FORMAT,
    )
    .expect("empty datetime");
    let Value::LogicalArray(mask) = isnat_builtin(None, empty).expect("empty isnat") else {
        panic!("empty isnat returns a logical array")
    };
    assert_eq!(mask.shape, vec![0, 3]);
    for value in [Value::Num(f64::NAN), Value::from("NaT")] {
        let error = isnat_builtin(None, value).expect_err("non-datetime input");
        assert_eq!(error.identifier(), Some("RunMat:isnat:InvalidInput"));
    }
}

#[test]
fn registered_datenum_expands_scalar_components_in_every_position() {
    use crate::value_fact::value_fact;
    use runmat_builtins::{infer_catalog_call, DATENUM_CATALOG_ENTRY};
    use runmat_types::{CallRequest, LiteralContext, OutputSelection, RequestedOutputCount};
    let mut checked = 0;
    for extensions in [false, true] {
        let _mode = crate::compatibility::push_runmat_extensions_enabled(extensions);
        for n in 3..=6 {
            if !extensions && matches!(n, 4 | 5) {
                continue;
            }
            for index in 0..n {
                for logical in [false, true] {
                    if logical && !extensions {
                        continue;
                    }
                    let mut base = vec![Value::Num(1.); n];
                    if index != 0 {
                        base[0] = Value::Num(2024.);
                    }
                    let scalar =
                        futures::executor::block_on(datenum_builtin_source(base.clone())).unwrap();
                    let Value::Num(expected) = scalar else {
                        panic!("expected one date")
                    };
                    for dims in [[1, 3], [3, 1], [2, 3], [3, 3], [0, 1], [1, 0], [0, 0]] {
                        let len = dims[0] * dims[1];
                        let mut args = base.clone();
                        args[index] = if logical {
                            Value::LogicalArray(
                                runmat_value::LogicalArray::new(vec![1; len], dims.to_vec())
                                    .unwrap(),
                            )
                        } else {
                            Value::Tensor(Tensor::new(vec![1.; len], dims.to_vec()).unwrap())
                        };
                        for outputs in [0, 1] {
                            let request = CallRequest {
                                arguments: args.iter().map(value_fact).collect(),
                                literals: LiteralContext::default(),
                                outputs: OutputSelection::new(RequestedOutputCount::Exactly(
                                    outputs,
                                )),
                            };
                            let inferred = infer_catalog_call(&DATENUM_CATALOG_ENTRY, &request);
                            assert!(
                                inferred.diagnostics.is_empty(),
                                "{n} {index} {dims:?}: {:?}",
                                inferred.diagnostics
                            );
                            let actual = futures::executor::block_on(
                                crate::call_builtin_sequence_async_with_outputs(
                                    "datenum", &args, outputs,
                                ),
                            )
                            .unwrap_or_else(|e| {
                                panic!("{n} {index} {dims:?} logical={logical}: {e:?}")
                            });
                            if outputs == 1 {
                                let value = actual.value().iter().next().unwrap();
                                let Value::Tensor(array) = value else {
                                    panic!("expected a date array")
                                };
                                assert_eq!(array.shape(), &dims);
                                assert_eq!(array.materialize_f64(), vec![expected; len]);
                                let observed = value_fact(value);
                                let output = &inferred.outputs[0];
                                assert_eq!(observed.kind, output.kind);
                                assert_eq!(observed.storage, output.storage);
                                assert!(observed.shape.is_proven_equivalent(&output.shape));
                            }
                            checked += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(checked, 630);
}
