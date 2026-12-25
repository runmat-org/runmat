use super::*;
use crate::console::{reset_thread_buffer, take_thread_buffer};
use futures::executor::block_on;
use runmat_types::{SourceId, Span};
use runmat_value::IntegerStorage;
use runmat_value::{IntValue, ObjectInstance, Tensor};
use std::collections::HashMap;
use std::sync::Arc;

const DISPLAY_HOOK_OBJECT: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("DisplayHookObject");
const DISP_FALLBACK_OBJECT: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("DispFallbackObject");
const DISPLAY_HOOK_CHILD: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("DisplayHookChild");

fn span_of(source: &str, needle: &str) -> Span {
    let start = source.find(needle).expect("needle present");
    Span {
        start,
        end: start + needle.len(),
    }
}

fn stdout_text() -> String {
    take_thread_buffer()
        .into_iter()
        .filter(|entry| entry.stream == ConsoleStream::Stdout)
        .fold(String::new(), |mut text, entry| {
            text.push_str(entry.text.as_str());
            text
        })
}

#[test]
fn display_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = DISPLAY_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"display(X)"));
    assert!(DISPLAY_DESCRIPTOR.signatures[0].outputs.is_empty());
}

#[test]
fn display_rejects_requested_output() {
    let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
    let err = block_on(display_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:display:TooManyOutputs"));
}

#[test]
fn display_retains_bare_double_empty_representation() {
    reset_thread_buffer();
    block_on(display_builtin(
        Value::Tensor(Tensor::zeros(vec![0, 0])),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();
    assert_eq!(stdout_text(), "ans = []\n");
}

#[test]
fn display_reports_typed_integer_empty_class_and_shape() {
    reset_thread_buffer();
    let tensor =
        Tensor::new_integer(IntegerStorage::U8(Vec::new()), vec![0, 5]).expect("typed empty");
    block_on(display_builtin(
        Value::Tensor(tensor),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();
    assert_eq!(stdout_text(), "ans = 0×5 empty uint8 matrix\n");
}

#[test]
fn display_formats_wide_integer_exactly_under_ans_header() {
    reset_thread_buffer();
    block_on(display_builtin(
        Value::Int(IntValue::U64(u64::MAX)),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("display");
    assert_eq!(stdout_text(), format!("ans = uint64\n{}\n", u64::MAX));
}

#[test]
fn display_reports_integer_row_vector_class_and_shape() {
    reset_thread_buffer();
    let tensor = Tensor::new_integer(
        IntegerStorage::U64(vec![72_057_594_037_539_387, 72_057_594_037_927_935]),
        vec![1, 2],
    )
    .expect("integer row vector");
    block_on(display_builtin(
        Value::Tensor(tensor),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();
    assert_eq!(
        stdout_text(),
        "ans = 1×2 uint64 row vector\n   72057594037539387   72057594037927935\n"
    );
}

#[test]
#[cfg(feature = "wgpu")]
fn display_gathers_wgpu_integer_tensor_exactly() {
    let _ = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .expect("register wgpu provider");
    let provider = runmat_accelerate_api::provider().expect("wgpu provider");
    let values = [(1_u64 << 53) + 1, u64::MAX];
    let handle = provider
        .upload_integer(&runmat_accelerate_api::HostIntegerTensorView {
            data: runmat_accelerate_api::HostIntegerDataView::U64(&values),
            shape: &[1, 2],
        })
        .expect("upload integer");
    reset_thread_buffer();
    block_on(display_builtin(
        Value::GpuTensor(handle),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("display");
    let text = stdout_text();
    assert!(text.contains("9007199254740993"));
    assert!(text.contains("18446744073709551615"));
}

#[test]
fn display_uses_simple_callsite_variable_name() {
    let source = "display(alpha);";
    let _catalog_guard = crate::source_context::replace_source_catalog(vec![(
        SourceId(81),
        "/tmp/display_name.m".to_string(),
        source.to_string(),
    )])
    .expect("display source catalog admission");
    let _callsite_guard =
        crate::callsite::push_callsite(Some(SourceId(81)), Some(vec![span_of(source, "alpha")]))
            .expect("display callsite");

    reset_thread_buffer();
    let result = block_on(display_builtin(
        Value::Num(42.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("display");

    assert_eq!(result, Value::Tensor(Tensor::zeros(vec![0, 0])));
    assert_eq!(stdout_text(), "alpha = 42\n");
}

#[test]
fn display_expression_has_no_ans_header() {
    let source = "display(alpha + 1);";
    let _catalog_guard = crate::source_context::replace_source_catalog(vec![(
        SourceId(82),
        "/tmp/display_expr.m".to_string(),
        source.to_string(),
    )])
    .expect("display source catalog admission");
    let _callsite_guard = crate::callsite::push_callsite(
        Some(SourceId(82)),
        Some(vec![span_of(source, "alpha + 1")]),
    )
    .expect("display callsite");

    reset_thread_buffer();
    block_on(display_builtin(
        Value::Num(43.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("display");

    assert_eq!(stdout_text(), "43\n");
}

#[test]
fn display_formats_multiline_values_under_header() {
    reset_thread_buffer();
    let tensor = Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).expect("tensor");
    block_on(display_builtin(
        Value::Tensor(tensor),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("display");

    assert_eq!(stdout_text(), "ans =\n     1     2\n     3     4\n");
}

#[test]
fn display_dispatches_custom_object_display_method() {
    let class_name = "DisplayHookObject".to_string();
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: class_name.clone().into(),
        parent: None,
        properties: HashMap::new(),
        methods: HashMap::from([(
            "display".into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: "display".into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: "DisplayHookObject.customDisplayImpl".into(),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        )]),
    });
    let _resolver =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "DisplayHookObject.customDisplayImpl").then_some(771)
        })))
        .expect("call-port scope");
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
            |function, args, requested_outputs| {
                let args = args.to_vec();
                Box::pin(async move {
                    assert_eq!(function, 771);
                    assert_eq!(requested_outputs, 0);
                    assert!(
                        matches!(args.first(), Some(Value::Object(object)) if object.class_name().is(DISPLAY_HOOK_OBJECT))
                    );
                    record_console_line(ConsoleStream::Stdout, "custom display")?;
                    crate::execution::RootedValueSequence::new(
                        crate::sequence::ValueSequence::empty(),
                    )
                    .map_err(|error| error.into_runtime_error())
                })
            },
        ))).expect("call-port scope");

    reset_thread_buffer();
    block_on(display_builtin(
        Value::Object(ObjectInstance::new(class_name)),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("display");

    assert_eq!(stdout_text(), "custom display\n");
}

#[test]
fn display_falls_back_to_overloaded_disp_method() {
    use runmat_value::{get_display_format, FormatMode};
    use std::{
        future::{poll_fn, Future},
        sync::atomic::{AtomicBool, Ordering},
        task::{Context, Poll},
    };
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ));
    runtime.display_format_owner().set(FormatMode::Long);
    let _selected = runtime.enter();
    let class_name = "DispFallbackObject".to_string();
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: class_name.clone().into(),
        parent: None,
        properties: HashMap::new(),
        methods: HashMap::from([(
            "disp".into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: "disp".into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: "DispFallbackObject.renderDisp".into(),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        )]),
    });
    let _resolver =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "DispFallbackObject.renderDisp").then_some(773)
        })))
        .expect("call-port scope");
    let suspended = Arc::new(AtomicBool::new(false));
    let observer = suspended.clone();
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
            move |function, args, requested_outputs| {
                let args = args.to_vec();
                let observer = observer.clone();
                Box::pin(async move {
                    assert_eq!(function, 773);
                    assert_eq!(requested_outputs, 0);
                    assert!(
                        matches!(args.first(), Some(Value::Object(object)) if object.class_name().is(DISP_FALLBACK_OBJECT))
                    );
                    record_console_line(ConsoleStream::Stdout, "custom disp")?;
                    if get_display_format() == FormatMode::Bank {
                        let mut pause = true;
                        poll_fn(|cx| {
                            if std::mem::take(&mut pause) {
                                observer.store(true, Ordering::Release);
                                cx.waker().wake_by_ref();
                                Poll::Pending
                            } else {
                                Poll::Ready(())
                            }
                        }).await;
                        assert_eq!(get_display_format(), FormatMode::Bank);
                        record_console_line(ConsoleStream::Stdout, "after suspension")?;
                    }
                    crate::execution::RootedValueSequence::new(
                        crate::sequence::ValueSequence::empty(),
                    )
                    .map_err(|error| error.into_runtime_error())
                })
            },
        ))).expect("call-port scope");
    reset_thread_buffer();
    block_on(display_builtin(
        Value::Object(ObjectInstance::new(class_name.clone())),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("display through disp");
    assert_eq!(stdout_text(), "custom disp\n");

    let arguments = [
        Value::Object(ObjectInstance::new(class_name)),
        Value::string("NumericFormat"),
        Value::string("bank"),
    ];
    let formatted = crate::dispatcher::call_builtin_async_with_outputs_in_context(
        &runtime,
        "formattedDisplayText",
        &arguments,
        1,
    );
    let mut formatted = std::pin::pin!(formatted);
    let mut cx = Context::from_waker(futures::task::noop_waker_ref());
    for _ in 0..16 {
        assert!(formatted.as_mut().poll(&mut cx).is_pending());
        if suspended.load(Ordering::Acquire) {
            break;
        }
    }
    assert!(
        suspended.load(Ordering::Acquire),
        "entered the authored body"
    );
    assert_eq!(get_display_format(), FormatMode::Long);
    assert!(stdout_text().is_empty());
    record_console_line(ConsoleStream::Stdout, "sibling console line").unwrap();
    assert_eq!(
        block_on(formatted.as_mut()).unwrap().value(),
        &Value::string("custom disp\nafter suspension\n")
    );
    assert_eq!(stdout_text(), "sibling console line\n");
    assert_eq!(get_display_format(), FormatMode::Long);
}

#[test]
fn display_dispatches_inherited_custom_object_display_method() {
    let parent_class_name = "DisplayHookParent".to_string();
    let child_class_name = "DisplayHookChild".to_string();
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: parent_class_name.clone().into(),
        parent: None,
        properties: HashMap::new(),
        methods: HashMap::from([(
            "display".into(),
            crate::class_registry::RuntimeMethod {
                display: None,
                name: "display".into(),
                is_static: false,
                is_abstract: false,
                is_sealed: false,
                access: MemberAccess::Public,
                function_name: "DisplayHookParent.renderDisplay".into(),
                implicit_class_argument: None,
                role: runmat_types::ClassMethodRole::Ordinary,
            },
        )]),
    });
    crate::class_registry::register_class(crate::class_registry::RuntimeClass {
        display: None,
        events: Default::default(),
        name: child_class_name.clone().into(),
        parent: Some(parent_class_name.into()),
        properties: HashMap::new(),
        methods: HashMap::new(),
    });
    let _resolver =
        crate::user_functions::install_semantic_function_resolver(Some(Arc::new(|name| {
            (name == "DisplayHookParent.renderDisplay").then_some(772)
        })))
        .expect("call-port scope");
    let _invoker = crate::user_functions::install_semantic_function_invoker(Some(Arc::new(
            |function, args, requested_outputs| {
                let args = args.to_vec();
                Box::pin(async move {
                    assert_eq!(function, 772);
                    assert_eq!(requested_outputs, 0);
                    assert!(
                        matches!(args.first(), Some(Value::Object(object)) if object.class_name().is(DISPLAY_HOOK_CHILD))
                    );
                    record_console_line(ConsoleStream::Stdout, "inherited display")?;
                    crate::execution::RootedValueSequence::new(
                        crate::sequence::ValueSequence::empty(),
                    )
                    .map_err(|error| error.into_runtime_error())
                })
            },
        ))).expect("call-port scope");

    reset_thread_buffer();
    block_on(display_builtin(
        Value::Object(ObjectInstance::new(child_class_name)),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("display");

    assert_eq!(stdout_text(), "inherited display\n");
}

#[test]
fn display_rejects_extra_arguments() {
    let err = block_on(display_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Num(2.0)]),
    ))
    .expect_err("extra argument should fail");
    assert_eq!(err.identifier(), DISPLAY_ERROR_ARG_CONFIG.identifier);
}
