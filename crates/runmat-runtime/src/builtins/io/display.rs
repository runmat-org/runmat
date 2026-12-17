//! MATLAB-compatible `display` builtin for Command Window variable output.
#[cfg(test)]
use runmat_types::MemberAccess;

#[cfg(test)]
use runmat_builtins::DISPLAY_DESCRIPTOR;
use runmat_builtins::{
    BuiltinErrorDescriptor, DISPLAY_ERROR_ARG_CONFIG, DISPLAY_ERROR_GATHER,
    DISPLAY_ERROR_TOO_MANY_OUTPUTS,
};
use runmat_macros::runtime_builtin;
use runmat_value::Value;

use crate::console::{record_console_line, ConsoleStream};
use crate::gather_if_needed_async;

use super::disp::{empty_return_value, format_for_display};

fn display_error(error: &'static BuiltinErrorDescriptor) -> crate::RuntimeError {
    display_error_with(error, error.message)
}

fn display_error_with(
    error: &'static BuiltinErrorDescriptor,
    message: impl Into<String>,
) -> crate::RuntimeError {
    let mut builder = crate::build_runtime_error(message).with_builtin("display");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn display_gather_error(source: crate::RuntimeError) -> crate::RuntimeError {
    let mut builder = crate::build_runtime_error(format!("display: {source}"))
        .with_builtin("display")
        .with_source(source);
    if let Some(identifier) = DISPLAY_ERROR_GATHER.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "display",
    binding_variant = "default",
    builtin_path = "crate::builtins::io::display"
)]
pub async fn display_builtin(
    value: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    if matches!(crate::output_count::current_output_count(), Some(n) if n > 0) {
        return Err(display_error(&DISPLAY_ERROR_TOO_MANY_OUTPUTS));
    }
    if !rest.is_empty() {
        return Err(display_error(&DISPLAY_ERROR_ARG_CONFIG));
    }

    if dispatch_custom_display(&value, None).await? {
        return Ok(empty_return_value());
    }

    let settings_lines = match crate::context::legacy::active() {
        Some(runtime) => match super::disp::render::compact_lines(&runtime, &value).await? {
            Some(lines) => Some(lines),
            None => crate::context::settings::language::display_lines(&runtime, &value)
                .await
                .transpose()?,
        },
        None => None,
    };
    let host_value = gather_if_needed_async(&value)
        .await
        .map_err(display_gather_error)?;
    let mut lines = settings_lines
        .or_else(|| crate::builtins::deep_learning::display::display_lines(&host_value))
        .unwrap_or_else(|| format_for_display(&host_value));
    // display shows a scalar inline (`x = 42`); the disp field width applies
    // to the line only when it stands alone.
    if lines.len() == 1
        && super::disp::display_atom(&host_value, runmat_value::get_display_presentation())
            .is_some()
    {
        lines[0] = lines[0].trim_start().to_string();
    }
    if !lines.is_empty() {
        let body = match display_label() {
            Some(label) => format_display_body(&label, &host_value, &lines),
            None => lines.join("\n"),
        };
        record_console_line(ConsoleStream::Stdout, body)?;
    }
    Ok(empty_return_value())
}

const PLAIN_TEXT: &str = "matlab.display.PlainTextRepresentation";
const CONFIG: &str = "matlab.display.DisplayConfiguration";

#[runtime_builtin(
    name = "matlab.display.PlainTextRepresentation",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::io::display"
)]
async fn plain_text_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<crate::execution::RootedValue> {
    if args.len() != 3
        || !matches!(&args[2], Value::Object(c) if c.class_name().display_name()==CONFIG)
        || crate::output_count::current_output_count().is_some_and(|n| n > 1)
    {
        return Err(crate::build_runtime_error(
            "Expected an object, text and display configuration",
        )
        .with_builtin(PLAIN_TEXT)
        .build());
    }
    crate::execution::object::construct_object_from_borrowed_fields(
        runtime.as_ref(),
        PLAIN_TEXT,
        [
            ("Representation", &args[1]),
            ("DisplayConfiguration", &args[2]),
        ]
        .into_iter(),
    )
}

pub(super) async fn compact_member(
    runtime: &crate::context::RuntimeContext,
    value: &Value,
    width: usize,
) -> crate::BuiltinResult<Option<String>> {
    if !matches!(
        value,
        Value::Object(_) | Value::HandleObject(_) | Value::ObjectArray(_)
    ) {
        return Ok(None);
    }
    let Some(facts) = crate::object::protocol::selected_receiver_facts(value)? else {
        return Ok(None);
    };
    let hook = "compactRepresentationForSingleLine";
    let Some(method) = facts.method_named(hook) else {
        return Ok(None);
    };
    if !matches!(
        method.access,
        runmat_types::MemberAccess::Public | runmat_types::MemberAccess::Protected
    ) || !crate::class_registry::checked_receiver_facts(&facts)?.class_is_or_subclass(
        facts.class(),
        &runmat_types::standard::MIXIN_CUSTOM_COMPACT_DISPLAY_PROVIDER.owned(),
    ) {
        return Ok(None);
    }
    let markup = Value::Bool(runmat_value::get_display_presentation().markup);
    let config = crate::execution::object::construct_object_from_borrowed_fields(
        Some(runtime),
        CONFIG,
        [("Markup", &markup)].into_iter(),
    )?;
    let result = crate::object::dispatch::call_receiver_method_from_base_in_context(
        runtime,
        value.clone(),
        hook,
        vec![config.value().clone(), Value::Num(width as f64)],
        1,
        None,
    )
    .await?
    .try_into_single()?;
    if let Value::Object(o) = result.value() {
        if o.class_name().display_name() == PLAIN_TEXT {
            if let Some(text) = o
                .property("Representation")
                .and_then(crate::builtins::common::validation::value_text_scalar_string)
            {
                return Ok(Some(text));
            }
        }
    }
    Err(
        crate::build_runtime_error("Expected a compact single-line text representation")
            .with_builtin(hook)
            .build(),
    )
}

/// Select a protected CustomDisplay override only for a declared mixin receiver.
pub(crate) async fn try_custom_display_hook(
    value: &Value,
    runtime: &crate::context::RuntimeContext,
) -> crate::BuiltinResult<bool> {
    let hook = match value {
        Value::Object(_) | Value::HandleObject(_) => "displayScalarObject",
        Value::ObjectArray(a) if a.builtin_family_for_projection().is_none() => match a.len() {
            0 => "displayEmptyObject",
            1 => "displayScalarObject",
            _ => "displayNonScalarObject",
        },
        _ => return Ok(false),
    };
    let Some(facts) = crate::object::protocol::selected_receiver_facts(value)? else {
        return Ok(false);
    };
    let Some(method) = facts.method_named(hook) else {
        return Ok(false);
    };
    if !matches!(
        method.access,
        runmat_types::MemberAccess::Protected | runmat_types::MemberAccess::Public
    ) || !crate::class_registry::checked_receiver_facts(&facts)?.class_is_or_subclass(
        facts.class(),
        &runmat_types::standard::MIXIN_CUSTOM_DISPLAY.owned(),
    ) {
        return Ok(false);
    }
    crate::object::dispatch::call_receiver_method_from_base_in_context(
        runtime,
        value.clone(),
        hook,
        Vec::new(),
        0,
        None,
    )
    .await?;
    Ok(true)
}

pub(crate) async fn dispatch_custom_display(
    value: &Value,
    runtime: Option<&crate::context::RuntimeContext>,
) -> crate::BuiltinResult<bool> {
    if !matches!(
        value,
        Value::Object(_) | Value::HandleObject(_) | Value::ObjectArray(_)
    ) {
        return Ok(false);
    }
    for name in ["display", "disp"] {
        if crate::dispatcher::try_call_registered_instance_method(
            name,
            std::slice::from_ref(value),
            Some(0),
            runtime,
        )
        .await?
        .is_some()
        {
            return Ok(true);
        }
    }
    if let Some(runtime) = runtime.cloned().or_else(crate::context::legacy::active) {
        return try_custom_display_hook(value, &runtime).await;
    }
    Ok(false)
}

fn display_label() -> Option<String> {
    match crate::callsite::arg_text(0) {
        Some(text) => is_simple_identifier(text.trim()).then(|| text.trim().to_string()),
        None => Some("ans".to_string()),
    }
}

fn is_simple_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first == '_' || first.is_ascii_alphabetic())
        && chars.all(|ch| ch == '_' || ch.is_ascii_alphanumeric())
}

fn format_display_body(label: &str, value: &Value, lines: &[String]) -> String {
    if let Some(summary) = implicit_integer_summary(value) {
        return format!("{label} = {summary}\n{}", lines.join("\n"));
    }
    match lines {
        [] => format!("{label} ="),
        [single] if !single.contains('\n') => format!("{label} = {single}"),
        _ => format!("{label} =\n{}", lines.join("\n")),
    }
}

fn implicit_integer_summary(value: &Value) -> Option<String> {
    match value {
        Value::Int(value) => Some(value.class_name().to_string()),
        Value::Tensor(tensor) if tensor.integer_storage().is_some() && !tensor.is_empty() => {
            if tensor.len() == 1 {
                return Some(tensor.numeric_dtype().class_name().to_string());
            }
            let shape = tensor.shape();
            let dimensions = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("×");
            let kind = match shape {
                [1, columns] if *columns > 1 => " row vector",
                [rows, 1] if *rows > 1 => " column vector",
                _ if shape.len() > 2 => " array",
                _ => "",
            };
            Some(format!(
                "{dimensions} {}{kind}",
                tensor.numeric_dtype().class_name()
            ))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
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
        let _callsite_guard = crate::callsite::push_callsite(
            Some(SourceId(81)),
            Some(vec![span_of(source, "alpha")]),
        )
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
        let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let _selected = runtime.enter();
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

        let object = Value::Object(ObjectInstance::new(class_name));
        reset_thread_buffer();
        block_on(display_builtin(
            object.clone(),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect("display");

        assert_eq!(stdout_text(), "custom display\n");

        reset_thread_buffer();
        block_on(crate::console::emit_statement_value(
            &runtime,
            Some("obj"),
            &object,
        ))
        .expect("implicit display");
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
}
