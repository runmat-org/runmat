use super::*;
use runmat_builtins::DatetimeBinaryOperation as Op;
use runmat_value::zoned_datetime::ZonedArray;
const OPERATIONS: [Op; 8] = [
    Op::Eq,
    Op::Ne,
    Op::Lt,
    Op::Le,
    Op::Gt,
    Op::Ge,
    Op::Plus,
    Op::Minus,
];
async fn invoke_owned(
    operation: Op,
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    use super::super::*;
    match operation {
        Op::Eq => datetime_eq(runtime, args).await,
        Op::Ne => datetime_ne(runtime, args).await,
        Op::Lt => datetime_lt(runtime, args).await,
        Op::Le => datetime_le(runtime, args).await,
        Op::Gt => datetime_gt(runtime, args).await,
        Op::Ge => datetime_ge(runtime, args).await,
        Op::Plus => datetime_plus(runtime, args).await,
        Op::Minus => datetime_minus(runtime, args).await,
    }
}
fn invoke(operation: Op, values: Vec<Value>) -> BuiltinResult<Value> {
    futures::executor::block_on(invoke_owned(
        operation,
        None,
        crate::builtins::common::test_support::builtin_arguments(values),
    ))
}
fn date(values: Vec<f64>, shape: Vec<usize>) -> Value {
    datetime_object_from_serials(None, values, shape, "yyyy-MM-dd").unwrap()
}
fn scalar(value: f64) -> Value {
    date(vec![value], vec![1, 1])
}
fn serial_tensor(value: &Value) -> Tensor {
    serials_from_datetime_value(value).expect("datetime result")
}
#[test]
fn missing_and_infinite_equality_are_complementary_without_changing_double_or_finite_tolerance() {
    // Primary MathWorks relational rules: NaT is unequal even to NaT;
    // equal-sign infinities are equal. The existing finite tolerance remains.
    for (left, right, expected) in [
        (f64::NAN, 0., false),
        (0., f64::NAN, false),
        (f64::NAN, f64::NAN, false),
        (f64::INFINITY, f64::INFINITY, true),
        (f64::NEG_INFINITY, f64::NEG_INFINITY, true),
        (f64::INFINITY, f64::NEG_INFINITY, false),
        (0., 0., true),
        (0., 0.5e-12, true),
        (0., 2e-12, false),
    ] {
        let lhs = scalar(left);
        let rhs = scalar(right);
        assert_eq!(
            invoke(Op::Eq, vec![lhs.clone(), rhs.clone()]).unwrap(),
            Value::Bool(expected)
        );
        assert_eq!(
            invoke(Op::Ne, vec![lhs, rhs]).unwrap(),
            Value::Bool(!expected)
        );
    }
    for op in [Op::Lt, Op::Le, Op::Gt, Op::Ge] {
        assert_eq!(
            invoke(op, vec![scalar(f64::NAN), scalar(0.)]).unwrap(),
            Value::Bool(false)
        );
    }
}

#[test]
fn fixed_offset_datetime_comparisons_order_instants_at_nanosecond_precision() {
    use crate::builtins::datetime::constructor_builtin::datetime_builtin_source;
    let make = |seconds: Value, zone| {
        futures::executor::block_on(datetime_builtin_source(
            None,
            vec![
                seconds,
                Value::from("ConvertFrom"),
                Value::from("posixtime"),
                Value::from("TimeZone"),
                Value::from(zone),
            ],
        ))
        .unwrap()
    };
    let utc = make(Value::Num(-1e-9), "UTC");
    let other = make(Value::Num(-1e-9), "+05:30");
    let epoch = make(Value::Num(0.), "+05:30");
    let missing = make(Value::Num(f64::NAN), "UTC");
    let Value::Object(object) = &utc else {
        panic!("datetime");
    };
    let instant = ZonedArray::from_object(object)
        .unwrap()
        .unwrap()
        .at(0)
        .unwrap()
        .unwrap();
    assert_eq!(instant.parts(), (-1, 999_999_999));
    let clock = datetime_display_text(&other).unwrap().unwrap();
    assert_eq!(clock, "01-Jan-1970 05:29:59");
    assert_eq!(
        datetime_summary(&other).unwrap().as_deref(),
        Some(clock.as_str())
    );
    let array = make(
        Value::Tensor(Tensor::new(vec![-1e-9, 0., f64::NAN, 1e-9], vec![2, 2, 1]).unwrap()),
        "-08:00",
    );
    let logical = invoke(Op::Lt, vec![array.clone(), epoch.clone()]).unwrap();
    let Value::LogicalArray(logical) = logical else {
        panic!("zoned comparison logical array");
    };
    assert_eq!(logical.shape.as_slice(), &[2, 2, 1]);
    assert_eq!(&logical.data[..], &[1, 0, 0, 0]);
    assert_eq!(
        datetime_summary(&array).unwrap().as_deref(),
        Some("[2x2x1 datetime]")
    );
    for (op, equals, before, unordered) in [
        (Op::Eq, true, false, false),
        (Op::Ne, false, true, true),
        (Op::Lt, false, true, false),
        (Op::Le, true, true, false),
        (Op::Gt, false, false, false),
        (Op::Ge, true, false, false),
    ] {
        for (right, expected) in [(&other, equals), (&epoch, before), (&missing, unordered)] {
            let result = invoke(op, vec![utc.clone(), right.clone()]).unwrap();
            assert_eq!(result, Value::Bool(expected));
        }
    }
    assert!(invoke(Op::Eq, vec![utc.clone(), scalar(0.)])
        .unwrap_err()
        .message()
        .contains("unzoned"));
    assert!(invoke(Op::Eq, vec![scalar(0.), utc.clone()])
        .unwrap_err()
        .message()
        .contains("unzoned"));
    // A number added to a zoned datetime is exact elapsed days: -1 ns + 1 day.
    let Value::Object(shifted) = invoke(Op::Plus, vec![utc, Value::Num(1.)]).unwrap() else {
        panic!("zoned datetime result");
    };
    let shifted = ZonedArray::from_object(&shifted).unwrap().unwrap();
    assert_eq!(shifted.zone(), "UTC");
    assert_eq!(
        shifted.at(0).unwrap().map(|instant| instant.parts()),
        Some((86_399, 999_999_999))
    );
}
#[test]
fn actual_rhs_dispatch_and_format_keep_datetime_and_numeric_day_difference_distinct() {
    let lhs = scalar(739_252.);
    assert_eq!(
        invoke(
            Op::Eq,
            vec![lhs.clone(), Value::String("2024-01-01".into())]
        )
        .unwrap(),
        Value::Bool(true)
    );
    let duration = crate::builtins::duration::duration_object_from_days_tensor(
        None,
        Tensor::new(vec![1.], vec![1, 1]).unwrap(),
        crate::builtins::duration::DEFAULT_DURATION_FORMAT,
    )
    .unwrap();
    let calendar =
        calendar_duration_object_from_components(None, vec![0.], vec![1.], vec![1, 1]).unwrap();
    for rhs in [Value::Num(1.), duration.clone(), calendar.clone()] {
        for (op, expected) in [(Op::Plus, 739_253.), (Op::Minus, 739_251.)] {
            let output = invoke(op, vec![lhs.clone(), rhs.clone()]).unwrap();
            assert_eq!(
                tensor::tensor_value_f64(&serial_tensor(&output), 0),
                expected
            );
            assert_eq!(datetime_format_from_value(&output).unwrap(), "yyyy-MM-dd");
        }
    }
    let elapsed = invoke(Op::Minus, vec![lhs.clone(), scalar(739_250.)]).unwrap();
    assert!(crate::builtins::duration::is_duration_object(&elapsed));
    assert_eq!(
        crate::builtins::duration::duration_tensor_from_duration_value(&elapsed)
            .unwrap()
            .as_f64_slice()
            .unwrap(),
        vec![2.]
    );
    for op in [Op::Eq, Op::Ne, Op::Lt, Op::Le, Op::Gt, Op::Ge] {
        for rhs in [
            duration.clone(),
            calendar.clone(),
            Value::Num(1.),
            Value::Bool(true),
        ] {
            let error = invoke(op, vec![lhs.clone(), rhs]).unwrap_err();
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        }
    }
    assert!(invoke(Op::Plus, vec![lhs, scalar(1.)]).is_err());
}
#[test]
fn full_empty_geometry_native_single_input_and_scalar_or_exact_only_are_retained() {
    for shape in [vec![0, 5], vec![2, 0, 3], vec![0], vec![3]] {
        let count: usize = shape.iter().product();
        let tensor = Tensor::from_f32(vec![1.; count], shape.clone()).unwrap();
        let lhs = datetime_object_from_serial_tensor(None, tensor, "yyyy-MM-dd").unwrap();
        let difference = invoke(Op::Minus, vec![lhs.clone(), lhs.clone()]).unwrap();
        assert!(crate::builtins::duration::is_duration_object(&difference));
        let difference =
            crate::builtins::duration::duration_tensor_from_duration_value(&difference).unwrap();
        assert_eq!(difference.shape(), shape);
        assert_eq!(difference.as_f64_slice().unwrap(), vec![0.; count]);
        for op in OPERATIONS {
            let operand = if op.is_comparison() {
                scalar(1.)
            } else {
                Value::Num(1.)
            };
            let output = invoke(op, vec![lhs.clone(), operand]).unwrap();
            if op.is_comparison() {
                let Value::LogicalArray(array) = output else {
                    panic!("nonscalar logical output")
                };
                assert_eq!(array.shape.to_vec(), shape);
                continue;
            }
            let tensor = serial_tensor(&output);
            assert_eq!(tensor.shape(), shape);
            assert!(
                tensor.as_f64_slice().is_some(),
                "actual native publication is double"
            );
        }
    }
    let scalar_single = datetime_object_from_serial_tensor(
        None,
        Tensor::from_f32(vec![1.], vec![]).unwrap(),
        "yyyy-MM-dd",
    )
    .unwrap();
    assert_eq!(
        invoke(Op::Eq, vec![scalar_single, scalar(1.)]).unwrap(),
        Value::Bool(true)
    );
    let lhs = date(vec![1., 2.], vec![2, 1]);
    let rhs = Value::Tensor(Tensor::new(vec![1., 2., 3.], vec![1, 3]).unwrap());
    for op in OPERATIONS {
        let error = invoke(op, vec![lhs.clone(), rhs.clone()]).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:datetime:InvalidInput"));
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    }
}
#[test]
fn native_integer_rhs_range_logical_extension_and_no_resident_gather_are_truthful() {
    use runmat_value::IntValue;
    let lhs = scalar(0.);
    for integer in [
        IntValue::I8(1),
        IntValue::U8(1),
        IntValue::I16(1),
        IntValue::U16(1),
        IntValue::I32(1),
        IntValue::U32(1),
        IntValue::I64(1),
        IntValue::U64(1),
    ] {
        let output = invoke(Op::Plus, vec![lhs.clone(), Value::Int(integer)]).unwrap();
        assert_eq!(tensor::tensor_value_f64(&serial_tensor(&output), 0), 1.);
    }
    for integer in [IntValue::I64(-1_000_000_001), IntValue::U64(u64::MAX)] {
        assert!(invoke(Op::Plus, vec![lhs.clone(), Value::Int(integer)]).is_err());
    }
    {
        let _compat = crate::compatibility::push_runmat_extensions_enabled(false);
        let error = invoke(Op::Plus, vec![lhs.clone(), Value::Bool(true)]).unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:compatibility:DatetimeLogicalInputExtension")
        );
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    }
    let owner = runmat_accelerate_api::test_support::TestAllocationOwner::new();
    let resident = owner
        .allocate_zeroed(
            vec![1, 1],
            runmat_accelerate_api::NumericElementType::F64,
            runmat_accelerate_api::GpuTensorStorage::Real,
        )
        .unwrap();
    for op in OPERATIONS {
        let error = invoke(
            op,
            vec![lhs.clone(), Value::GpuTensor(resident.handle.clone())],
        )
        .unwrap_err();
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert_eq!(resident.probe.retirements(), 0);
        resident.handle.allocation_lease().validate_live().unwrap();
    }
}
#[test]
fn actual_selected_context_borrowed_arguments_output_preflight_and_cancellation_are_terminal() {
    let source = runmat_execution::cancellation::CancellationSource::new();
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_cancellation_token(source.token());
    for op in OPERATIONS {
        let values = [
            scalar(1.),
            if op.is_comparison() {
                scalar(1.)
            } else {
                Value::Num(1.)
            },
        ];
        let args = crate::call::BuiltinArguments::from_borrowed(&values, Some(&runtime)).unwrap();
        let output =
            futures::executor::block_on(invoke_owned(op, Some(runtime.clone()), args)).unwrap();
        if op.is_comparison() {
            assert!(matches!(output, Value::Bool(_)));
        } else {
            assert!(is_datetime_object(&output));
        }
        let _outputs = crate::output_count::push_output_count(Some(2)).unwrap();
        let error = invoke(op, vec![]).unwrap_err();
        assert_eq!(error.identifier(), op.output_error().identifier);
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
    }
    let values = [scalar(1.), Value::Num(1.)];
    let args = crate::call::BuiltinArguments::from_borrowed(&values, Some(&runtime)).unwrap();
    source.cancel(runmat_execution::CancellationReason::User);
    let error =
        futures::executor::block_on(invoke_owned(Op::Plus, Some(runtime), args)).unwrap_err();
    assert!(error.identifier().unwrap().contains("Cancelled"));
    assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
}
#[test]
fn finite_calendar_method_work_refuses_before_unowned_scratch_and_object_publication() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
        RuntimeParallelService, RuntimeServicePorts,
    };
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
    let ledger = ManagedHostEffectLedger::new(65_536);
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(
        RuntimeServicePorts::default().with_parallel(std::rc::Rc::new(Finite(ledger.clone()))),
    );
    for op in OPERATIONS {
        let args = crate::builtins::common::test_support::builtin_arguments(vec![
            scalar(1.),
            Value::Num(1.),
        ]);
        let error =
            futures::executor::block_on(invoke_owned(op, Some(runtime.clone()), args)).unwrap_err();
        assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
}
