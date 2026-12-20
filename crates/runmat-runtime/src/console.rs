use once_cell::sync::OnceCell;
use runmat_thread_local::runmat_thread_local;
use runmat_time::unix_timestamp_ms;
use runmat_value::Value;
use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::{Arc, RwLock};

mod buffer;
mod capture_projection;
mod diary;
mod entries;
#[cfg(test)]
mod tests;
mod text;
use crate::context::host_allocation::{
    CapturedHostAllocation, HostAllocationError, HostAllocationPlan, HostAllocationPolicy,
    HostAllocationReceipt, HostTextError,
};
use crate::context::overlay_storage::AdmittedOverlayVec;
use buffer::append_buffer_entry;
pub use buffer::{append_thread_buffer, reset_thread_buffer, take_thread_buffer};
pub(crate) use capture_projection::{CaptureLease, ConsoleCaptureProjection};
pub use diary::{
    diary_enabled, diary_filename, ensure_diary_writable, record_diary_command, set_diary_enabled,
    set_diary_enabled_checked, set_diary_filename, set_diary_filename_checked, take_diary_error,
    toggle_diary,
};
use diary::{write_diary_entry, DiaryState};
pub use entries::{CapturedConsoleEntries, CapturedConsoleEntriesIter};
pub use text::ConsoleText;

pub use runmat_execution::console::ConsoleStream;

/// Single console write (line or chunk) captured during execution.
#[derive(Clone, Debug)]
pub struct ConsoleEntry {
    pub stream: ConsoleStream,
    pub text: ConsoleText,
    pub timestamp_ms: u64,
}

type StreamForwarder = dyn Fn(&ConsoleEntry) + Send + Sync + 'static;

runmat_thread_local! {
    static FALLBACK_STATE: RefCell<ConsoleState> = RefCell::new(ConsoleState::default());
}

static FORWARDER: OnceCell<RwLock<Option<Arc<StreamForwarder>>>> = OnceCell::new();

/// Guard for a dynamic command-window capture scope such as `evalc`.
pub struct ConsoleCaptureGuard {
    active: bool,
    state: Option<std::rc::Rc<crate::context::RuntimeContextState>>,
    projection: Option<CaptureLease>,
}

pub(crate) struct ConsoleState {
    buffer: AdmittedOverlayVec<ConsoleEntry>,
    last_value_output: Option<Value>,
    captures: Vec<Vec<ConsoleEntry>>,
    diary: DiaryState,
}

impl Default for ConsoleState {
    fn default() -> Self {
        Self {
            buffer: AdmittedOverlayVec::unbounded(),
            last_value_output: None,
            captures: Vec::new(),
            diary: DiaryState::default(),
        }
    }
}

impl std::fmt::Debug for ConsoleState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ConsoleState")
            .field("buffer_entries", &self.buffer.len())
            .field("capture_depth", &self.captures.len())
            .field("has_last_value_output", &self.last_value_output.is_some())
            .field("diary", &self.diary)
            .finish()
    }
}

fn now_ms() -> u64 {
    unix_timestamp_ms().min(u64::MAX as u128) as u64
}

/// Record console output for the current thread while also forwarding it to any
/// registered listener (used by wasm bindings for live streaming).
pub fn record_console_output<'a>(
    stream: ConsoleStream,
    text: impl Into<Cow<'a, str>>,
) -> Result<(), crate::RuntimeError> {
    record_console_text(stream, text.into(), false, None)
}

type ConsoleCommitCheck<'a> = Option<&'a dyn Fn() -> Result<(), HostAllocationError>>;

fn check_console_commit(check: ConsoleCommitCheck<'_>) -> Result<(), HostAllocationError> {
    check.map_or(Ok(()), |check| check())
}

fn record_console_text(
    stream: ConsoleStream,
    text: Cow<'_, str>,
    append_newline: bool,
    commit_check: ConsoleCommitCheck<'_>,
) -> Result<(), crate::RuntimeError> {
    let needs_newline = append_newline && !text.ends_with('\n');
    let text_len = text
        .len()
        .checked_add(usize::from(needs_newline))
        .ok_or_else(|| console_admission(None, HostAllocationError::Overflow))?;
    let runtime = crate::context::legacy::active();
    check_console_commit(commit_check)
        .map_err(|error| console_admission(runtime.as_ref(), error))?;
    let text = if let Some(runtime) = runtime.as_ref() {
        if HostAllocationReceipt::policy(Some(runtime))
            .map_err(|error| console_admission(Some(runtime), error))?
            == HostAllocationPolicy::Managed
        {
            let adopt_existing = matches!(&text, Cow::Owned(owned) if owned.capacity() >= text_len);
            let retained = ConsoleText::retained_bytes(match &text {
                Cow::Owned(owned) if adopt_existing => owned.capacity(),
                _ => text_len,
            })
            .map_err(|error| console_admission(Some(runtime), error))?;
            check_console_commit(commit_check)
                .map_err(|error| console_admission(Some(runtime), error))?;
            let receipt = HostAllocationReceipt::admit(
                Some(runtime),
                HostAllocationPlan::new(0, retained)
                    .map_err(|error| console_admission(Some(runtime), error))?,
            )
            .map_err(|error| console_admission(Some(runtime), error))?
            .ok_or_else(|| {
                console_admission(Some(runtime), HostAllocationError::MissingManagedOwner)
            })?;
            let permit = receipt
                .output_permit(runtime)
                .map_err(|error| console_admission(Some(runtime), error))?;
            let prepared = match text {
                Cow::Owned(owned) if adopt_existing => {
                    if needs_newline {
                        ConsoleText::try_adopt_owned_line(owned, &permit)
                    } else {
                        ConsoleText::try_adopt_owned(owned, &permit)
                    }
                }
                text => ConsoleText::try_initialize(text_len, &permit, |writer| {
                    std::fmt::Write::write_str(writer, text.as_ref())?;
                    if needs_newline {
                        std::fmt::Write::write_char(writer, '\n')?;
                    }
                    Ok(())
                }),
            };
            receipt
                .checkpoint(runtime)
                .map_err(|error| console_admission(Some(runtime), error))?;
            prepared.map_err(|error| console_text_error(runtime, error))?
        } else {
            let mut text = text.into_owned();
            if needs_newline {
                text.push('\n');
            }
            ConsoleText::from(text)
        }
    } else {
        let mut text = text.into_owned();
        if needs_newline {
            text.push('\n');
        }
        ConsoleText::from(text)
    };
    publish_console_text(runtime.as_ref(), stream, text, commit_check)
}

/// Render twice without allocating text in the first pass. The renderer must
/// be deterministic over the input and must not call out to user or host code.
pub(crate) fn record_measured_output(
    runtime: &crate::context::RuntimeContext,
    authority: &CapturedHostAllocation,
    stream: ConsoleStream,
    render: impl FnMut(&mut dyn std::fmt::Write) -> std::fmt::Result,
) -> crate::BuiltinResult<()> {
    record_measured_output_guarded(runtime, authority, stream, || Ok(()), render)
}

/// As for measured output, with an additional selected receiver check at
/// the console's existing commit boundaries. It must not retain domain locks.
pub(crate) fn record_measured_output_guarded(
    runtime: &crate::context::RuntimeContext,
    authority: &CapturedHostAllocation,
    stream: ConsoleStream,
    check_receiver: impl Fn() -> Result<(), HostAllocationError>,
    mut render: impl FnMut(&mut dyn std::fmt::Write) -> std::fmt::Result,
) -> crate::BuiltinResult<()> {
    use runmat_execution::console::MAX_CONSOLE_TEXT_BYTES;
    let check = || {
        authority.check(runtime)?;
        check_receiver()
    };
    let admission = |error| console_admission(Some(runtime), error);
    check().map_err(admission)?;
    let limit = runtime
        .service_ports()
        .host()
        .and_then(|host| host.console_limits())
        .map_or(MAX_CONSOLE_TEXT_BYTES, |limits| {
            limits.max_text_bytes.min(MAX_CONSOLE_TEXT_BYTES)
        });
    check().map_err(admission)?;
    let mut counter = ConsoleByteCounter {
        bytes: 0,
        limit: usize::try_from(limit).map_err(|_| admission(HostAllocationError::Overflow))?,
        exceeded: false,
    };
    let measured = render(&mut counter);
    if counter.exceeded {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:console:TextOutput",
            "console text exceeds the selected output limit",
        ));
    }
    measured.map_err(|_| console_text_error(runtime, HostTextError::FormattingFailed))?;
    check().map_err(admission)?;
    if counter.bytes == 0 {
        return Ok(());
    }
    let retained = ConsoleText::retained_bytes(counter.bytes).map_err(admission)?;
    let receipt = authority
        .admit(
            runtime,
            HostAllocationPlan::new(0, retained).map_err(admission)?,
        )
        .map_err(admission)?
        .ok_or_else(|| admission(HostAllocationError::MissingManagedOwner))?;
    let permit = receipt.output_permit(runtime).map_err(admission)?;
    let text = ConsoleText::try_initialize(counter.bytes, &permit, render)
        .map_err(|error| console_text_error(runtime, error))?;
    if text.as_str().len() != counter.bytes {
        return Err(console_text_error(runtime, HostTextError::FormattingFailed));
    }
    let _scope = runtime.enter();
    publish_console_text(Some(runtime), stream, text, Some(&check))
}

struct ConsoleByteCounter {
    bytes: usize,
    limit: usize,
    exceeded: bool,
}

impl std::fmt::Write for ConsoleByteCounter {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        match self.bytes.checked_add(text.len()) {
            Some(bytes) if !self.exceeded && bytes <= self.limit => {
                self.bytes = bytes;
                Ok(())
            }
            _ => {
                self.exceeded = true;
                Err(std::fmt::Error)
            }
        }
    }
}

fn publish_console_text(
    runtime: Option<&crate::context::RuntimeContext>,
    stream: ConsoleStream,
    text: ConsoleText,
    commit_check: ConsoleCommitCheck<'_>,
) -> crate::BuiltinResult<()> {
    check_console_commit(commit_check).map_err(|error| console_admission(runtime, error))?;
    let entry = ConsoleEntry {
        stream,
        text,
        timestamp_ms: now_ms(),
    };
    let entry = if let Some(runtime) = runtime {
        match ConsoleCaptureProjection::record(
            runtime.console_capture_projection(),
            entry,
            runtime,
            commit_check,
        )
        .map_err(|error| console_admission(Some(runtime), error))?
        {
            capture_projection::CaptureRoute::Captured => return Ok(()),
            capture_projection::CaptureRoute::Uncaptured(entry) => entry,
        }
    } else {
        entry
    };
    check_console_commit(commit_check).map_err(|error| console_admission(runtime, error))?;
    let entry = match with_console_state(|state| {
        if let Some(current) = state.captures.last_mut() {
            current.push(entry);
            capture_projection::CaptureRoute::Captured
        } else {
            capture_projection::CaptureRoute::Uncaptured(entry)
        }
    }) {
        capture_projection::CaptureRoute::Captured => return Ok(()),
        capture_projection::CaptureRoute::Uncaptured(entry) => entry,
    };

    // A retaining host (remote execution) owns the console inventory itself.
    let host = runtime.and_then(|context| context.service_ports().host().cloned());
    if host
        .as_ref()
        .is_none_or(|host| !host.owns_console_retention())
    {
        append_buffer_entry(entry.clone(), runtime, commit_check)?;
    } else {
        check_console_commit(commit_check).map_err(|error| console_admission(runtime, error))?;
    }
    write_diary_entry(&entry);
    // Diary filesystem callbacks can reenter the session. A subsequent live
    // sink must still belong to the original rendering invocation.
    check_console_commit(commit_check).map_err(|error| console_admission(runtime, error))?;

    if let Some(host) = host {
        host.console(entry.stream, entry.text);
        return Ok(());
    }

    forward_to_registered(&entry);
    Ok(())
}

fn forward_to_registered(entry: &ConsoleEntry) {
    if let Some(forwarder) = FORWARDER
        .get()
        .and_then(|lock| lock.read().ok().map(|guard| guard.as_ref().cloned()))
        .flatten()
    {
        forwarder(entry);
    }
}

/// The stock hosted-console port forwards the already-admitted text through
/// the same invocation listener as the ordinary no-host route. It does not
/// allocate a second capture or replace the managed thread-buffer owner.
pub(crate) fn forward_host_text(stream: ConsoleStream, text: ConsoleText) {
    let entry = ConsoleEntry {
        stream,
        text,
        timestamp_ms: now_ms(),
    };
    forward_to_registered(&entry);
}

pub(super) fn console_admission(
    runtime: Option<&crate::context::RuntimeContext>,
    error: HostAllocationError,
) -> crate::RuntimeError {
    let cancellation = runtime.map(crate::context::RuntimeContext::cancellation_context);
    crate::builtin::builtin_control_error(cancellation.as_ref(), "console", error)
}

pub(super) fn console_text_error(
    runtime: &crate::context::RuntimeContext,
    error: HostTextError,
) -> crate::RuntimeError {
    match error {
        HostTextError::Allocation(error) => {
            console_admission(Some(runtime), HostAllocationError::Numeric(error))
        }
        other => {
            crate::runtime_error::semantic_error("RunMat:console:TextOutput", other.to_string())
        }
    }
}

/// Forward an entry that the Runtime host port received after the canonical
/// buffer and diary owners already recorded it. Host adapters use this to
/// preserve installed live-stream listeners without recursively recording.
pub fn forward_recorded_console_output(stream: ConsoleStream, text: ConsoleText) {
    let entry = ConsoleEntry {
        stream,
        text,
        timestamp_ms: now_ms(),
    };
    if let Some(forwarder) = FORWARDER
        .get()
        .and_then(|lock| lock.read().ok().map(|guard| guard.as_ref().cloned()))
        .flatten()
    {
        forwarder(&entry);
    }
}

/// Record a control event that asks the host to clear the visible console.
pub fn record_clear_screen() -> Result<(), crate::RuntimeError> {
    record_console_output(ConsoleStream::ClearScreen, String::new())
}

/// Record a line-oriented console entry, ensuring the stream text ends with a newline.
pub fn record_console_line<'a>(
    stream: ConsoleStream,
    text: impl Into<Cow<'a, str>>,
) -> Result<(), crate::RuntimeError> {
    record_console_text(stream, text.into(), true, None)
}

/// Emit through the standard console owner only while the caller's original
/// authority still permits publication after console admission.
pub(crate) fn record_console_line_guarded(
    stream: ConsoleStream,
    text: String,
    commit_check: &dyn Fn() -> Result<(), HostAllocationError>,
) -> Result<(), crate::RuntimeError> {
    record_console_text(stream, Cow::Owned(text), true, Some(commit_check))
}

/// Install (or remove) a global forwarder for console output. Passing `None`
/// removes the current listener.
pub fn install_forwarder(forwarder: Option<Arc<StreamForwarder>>) {
    let lock = FORWARDER.get_or_init(|| RwLock::new(None));
    if let Ok(mut guard) = lock.write() {
        *guard = forwarder;
    }
}

/// Convenience helper to record formatted value output (matching MATLAB's `name = value` layout).
/// A scalar struct's statement display opens with the documented header line
/// (`struct with fields:` and a blank line, or `struct with no fields.`) before
/// the field rows that `disp` prints alone.
fn struct_statement_display(no_fields: bool, value: &Value) -> String {
    if no_fields {
        return "  struct with no fields.".to_string();
    }
    let mut lines = vec!["  struct with fields:".to_string(), String::new()];
    lines.extend(crate::builtins::io::disp::format_for_display(value));
    lines.join("\n")
}

fn statement_header(shape: &[usize], class: &str) -> String {
    let kind = match shape {
        [1, 1] => return class.to_owned(),
        [1, _] => "row vector",
        [_, 1] => "column vector",
        [_, _] => "matrix",
        _ => "array",
    };
    let dims = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join("×");
    format!("{dims} {class} {kind}")
}

pub fn record_value_output(label: Option<&str>, value: &Value) -> Result<(), crate::RuntimeError> {
    // Keep the concise scalar prompt in native sessions. Both the command
    // window and evalc route named MATLAB statements through this path.
    if label.is_some() && !crate::compatibility::runmat_extensions_enabled() {
        use crate::builtins::io::disp;
        let body = || disp::format_for_display(value).join("\n");
        let header = match value {
            Value::Num(_) | Value::Complex(..) => {
                return record_value_text(label, value, format!("\n{}", body()))
            }
            Value::Bool(_) => Some("logical".to_owned()),
            Value::Int(n) => Some(n.class_name().to_owned()),
            Value::String(_) => return record_value_text(label, value, format!("\n    {value}")),
            Value::StringArray(a) if a.data().len() == 1 => {
                return record_value_text(label, value, format!("\n    {value}"))
            }
            Value::StringArray(a) if a.shape.len() == 2 && !a.data().is_empty() => {
                let lines = disp::render::statement_strings(a).join("\n");
                let title = format!("{}×{} string array", a.shape[0], a.shape[1]);
                return record_value_text(label, value, format!("\n  {title}\n{lines}"));
            }
            Value::LogicalArray(a) if !a.shape.contains(&0) => {
                Some(statement_header(&a.shape, "logical"))
            }
            Value::Tensor(a)
                if !a.shape().contains(&0)
                    && a.numeric_dtype() != runmat_value::NumericDType::F64 =>
            {
                Some(statement_header(a.shape(), a.numeric_dtype().class_name()))
            }
            Value::Tensor(a) if a.shape() == [1, 1] => {
                return record_value_text(label, value, format!("\n{}", body()))
            }
            _ => None,
        };
        if let Some(header) = header {
            return record_value_text(label, value, format!("\n  {header}\n{}", body()));
        }
    }
    let value_text = match value {
        Value::Struct(fields) => struct_statement_display(fields.fields.is_empty(), value),
        Value::Cell(cell) => {
            // MATLAB names the cell's size and class above the elements
            // (`c =`, `  1×2 cell array`, `    {0×0 char}    {'a'}`).
            let lines = crate::builtins::io::disp::format_for_display(value);
            let empty = cell.shape.contains(&0);
            let text = if empty || cell.shape.len() > 2 {
                let dims = cell
                    .shape
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join("×");
                if empty {
                    format!("\n  {dims} empty cell array")
                } else {
                    format!("\n  {dims} cell array")
                }
            } else {
                format!(
                    "\n  {}×{} cell array\n{}",
                    cell.rows,
                    cell.cols,
                    lines.join("\n")
                )
            };
            return record_value_text(label, value, text);
        }
        Value::CharArray(array) if array.rows == 0 || array.cols == 0 => {
            // MATLAB describes an empty character array below its name
            // (`a =` then `  0×0 empty char array`).
            let text = crate::builtins::io::disp::format_for_display(value).join("\n");
            return record_value_text(label, value, format!("\n  {text}"));
        }
        Value::CharArray(array) if array.rows == 1 && array.shape.len() <= 2 => {
            // MATLAB shows a character row quoted below its name
            // (`c =` then `    'abc'`).
            let rendered = value.to_string();
            let text = rendered.strip_prefix("\n  ").unwrap_or(&rendered);
            return record_value_text(label, value, format!("\n    '{text}'"));
        }
        Value::Object(obj) if obj.is_class(runmat_types::standard::DATETIME) => {
            crate::builtins::datetime::datetime_display_text(value)
                .ok()
                .flatten()
                .unwrap_or_else(|| value.to_string())
        }
        Value::Object(obj) if obj.is_class(runmat_types::standard::DURATION) => {
            crate::builtins::duration::duration_display_text(value)
                .ok()
                .flatten()
                .unwrap_or_else(|| value.to_string())
        }
        Value::Object(obj) if obj.is_class(runmat_types::standard::CALENDAR_DURATION) => {
            let text = crate::builtins::datetime::calendar_duration_display_text(value)
                .ok()
                .flatten();
            match text {
                // A scalar shows its class on the name line and its text
                // below (calendarduration.html: `L = calendarDuration` then
                // `   1y 3mo 15d`).
                Some(text)
                    if crate::builtins::datetime::is_scalar_calendar_duration(value)
                        .unwrap_or(false) =>
                {
                    let body = format!("   {}", text.trim());
                    return record_headed_value_text(label, value, "calendarDuration", body);
                }
                Some(text) => text,
                None => value.to_string(),
            }
        }
        Value::Object(_) if crate::builtins::table::is_categorical_operand(value) => {
            crate::builtins::table::categorical_display_text(value)
                .ok()
                .flatten()
                .unwrap_or_else(|| value.to_string())
        }
        Value::Tensor(a) if a.shape().contains(&0) => {
            let text = crate::builtins::io::disp::format_for_display(value).join("\n");
            return record_value_text(label, value, format!("\n  {text}"));
        }
        Value::Tensor(_) | Value::ComplexTensor(_) | Value::LogicalArray(_) => {
            // An array with more than one element shows below its name, as
            // disp lays it out (`y =` then `     1     2     3`).
            match crate::builtins::io::disp::dense_array_display_text(value) {
                Some(text) => return record_value_text(label, value, format!("\n{text}")),
                None => value.to_string(),
            }
        }
        _ => value.to_string(),
    };
    record_value_text(label, value, value_text)
}

fn retain_last_value(value: &Value) {
    let retained = value.clone();
    let displaced = with_console_state(|state| state.last_value_output.replace(retained));
    drop(displaced);
}

/// Publish a display whose name line carries a class header
/// (`name = calendarDuration`) above an indented body.
fn record_headed_value_text(
    label: Option<&str>,
    value: &Value,
    header: &str,
    body: String,
) -> Result<(), crate::RuntimeError> {
    retain_last_value(value);
    let text = match label {
        Some(name) => format!("{name} = {header}\n{body}"),
        None => body,
    };
    record_console_line(ConsoleStream::Stdout, text)
}

/// Publish an owner-rendered display body with the same `name =` layout and
/// last-value bookkeeping as [`record_value_output`].
fn record_value_text(
    label: Option<&str>,
    value: &Value,
    value_text: String,
) -> Result<(), crate::RuntimeError> {
    retain_last_value(value);
    let text = if let Some(name) = label {
        if is_unlabeled_nd_page_display(&value_text) {
            inject_label_into_nd_page_headers(name, &value_text)
        } else if let Some(below) = value_text.strip_prefix('\n') {
            format!("{name} =\n{below}")
        } else if value_text.contains('\n') || matches!(value, Value::Struct(_)) {
            format!("{name} =\n{value_text}")
        } else {
            format!("{name} = {value_text}")
        }
    } else {
        match value_text.strip_prefix('\n') {
            Some(below) => below.to_owned(),
            None => value_text,
        }
    };
    record_console_line(ConsoleStream::Stdout, text)
}

/// One statement-ordered value effect shared by bytecode and native execution.
/// The selected provider's gather completes before any console publication.
pub async fn emit_statement_value(
    runtime: &crate::context::RuntimeContext,
    label: Option<&str>,
    value: &Value,
) -> Result<(), crate::RuntimeError> {
    let mut cooperation = runtime.cpu_cooperation();
    let control = |cause: crate::execution::ExecutionServiceError| {
        cause.into_runtime_error_in_context(Some(runtime))
    };
    cooperation.checkpoint(0).await.map_err(control)?;
    if crate::builtins::io::display::dispatch_custom_display(value, Some(runtime)).await? {
        retain_last_value(value);
        return Ok(());
    }
    // Poll cancellation before constructing/polling the gather. The selected
    // provider's physical callback keeps its own original download claims if
    // cancellation drops this logical waiter; no later statement can overtake
    // an output whose gather is still pending.
    let host_value = cooperation
        .await_cancellable(async {
            crate::dispatcher::gather_if_needed_in_context_async(value, Some(runtime)).await
        })
        .await
        .map_err(control)??;
    cooperation.checkpoint(0).await.map_err(control)?;
    if let Some(lines) =
        crate::context::settings::language::display_lines(runtime, &host_value).await
    {
        return record_value_text(label, &host_value, lines?.join("\n"));
    }
    if let Some(lines) = crate::builtins::deep_learning::display::display_lines(&host_value) {
        return record_value_text(label, &host_value, lines.join("\n"));
    }
    if let Some(lines) =
        crate::builtins::io::disp::default_object_display_lines(runtime, &host_value).await
    {
        return record_value_text(label, &host_value, lines?.join("\n"));
    }
    if let Some(lines) =
        crate::builtins::io::disp::render::compact_lines(runtime, &host_value).await?
    {
        let body = lines.join("\n");
        let text = match &host_value {
            Value::Struct(_) => format!("  struct with fields:\n\n{body}"),
            Value::Cell(cell) => format!("\n  {}×{} cell array\n{body}", cell.rows, cell.cols),
            _ => body,
        };
        return record_value_text(label, &host_value, text);
    }
    record_value_output(label, &host_value)?;
    Ok(())
}

pub fn take_last_value_output() -> Option<Value> {
    with_console_state(|state| state.last_value_output.take())
}

/// Begin capturing command-window text for the current execution context.
///
/// While a capture is active, stdout/stderr entries are diverted into the
/// capture buffer instead of the normal execution stream, live forwarder, or
/// diary log. This matches MATLAB's `evalc` behavior, where `diary` is disabled
/// inside the captured evaluation.
pub fn begin_capture() -> Result<ConsoleCaptureGuard, crate::RuntimeError> {
    if let Some(runtime) = crate::context::legacy::active() {
        return Ok(ConsoleCaptureGuard {
            active: true,
            state: None,
            projection: Some(
                ConsoleCaptureProjection::begin(runtime.console_capture_projection(), &runtime)
                    .map_err(|error| console_admission(Some(&runtime), error))?,
            ),
        });
    }
    let state = active_state();
    if let Some(state) = &state {
        state.console.borrow_mut().captures.push(Vec::new());
    } else {
        FALLBACK_STATE.with(|fallback| fallback.borrow_mut().captures.push(Vec::new()));
    }
    Ok(ConsoleCaptureGuard {
        active: true,
        state,
        projection: None,
    })
}

impl ConsoleCaptureGuard {
    pub fn finish(mut self) -> Result<String, crate::RuntimeError> {
        captured_text(self.take_entries())
    }

    /// Finish this capture and retain the stream identity of every entry.
    ///
    /// Foreign engine adapters use this form when the caller supplied
    /// distinct standard-output and standard-error stream buffers.
    pub fn finish_entries(mut self) -> CapturedConsoleEntries {
        self.take_entries()
    }

    fn take_entries(&mut self) -> CapturedConsoleEntries {
        self.active = false;
        if let Some(projection) = self.projection.take() {
            return projection.finish();
        }
        let entries = if let Some(state) = &self.state {
            state
                .console
                .borrow_mut()
                .captures
                .pop()
                .unwrap_or_default()
        } else {
            FALLBACK_STATE.with(|fallback| fallback.borrow_mut().captures.pop().unwrap_or_default())
        };
        entries.into()
    }
}

impl Drop for ConsoleCaptureGuard {
    fn drop(&mut self) {
        if self.active {
            if self.projection.take().is_some() {
                return;
            }
            let retired = if let Some(state) = &self.state {
                state.console.borrow_mut().captures.pop()
            } else {
                FALLBACK_STATE.with(|fallback| fallback.borrow_mut().captures.pop())
            };
            drop(retired);
        }
    }
}

fn captured_text(entries: CapturedConsoleEntries) -> Result<String, crate::RuntimeError> {
    if entries.iter().any(|entry| entry.text.has_managed_backing()) {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:console:ManagedTextMaterialization",
            "captured managed console text requires an admitted language output owner",
        ));
    }
    let mut out = String::new();
    entries
        .write_text(&mut out)
        .expect("writing captured text to a String");
    Ok(out)
}

fn active_state() -> Option<std::rc::Rc<crate::context::RuntimeContextState>> {
    crate::context::legacy::active().map(|context| std::rc::Rc::clone(context.state()))
}

pub(super) fn with_console_state<R>(callback: impl FnOnce(&mut ConsoleState) -> R) -> R {
    if let Some(state) = active_state() {
        callback(&mut state.console.borrow_mut())
    } else {
        FALLBACK_STATE.with(|state| callback(&mut state.borrow_mut()))
    }
}

fn is_nd_page_header(line: &str) -> bool {
    let line = line.trim();
    line.starts_with("(:,:,") && line.ends_with(") =")
}

fn is_unlabeled_nd_page_display(text: &str) -> bool {
    text.lines().any(is_nd_page_header)
}

fn inject_label_into_nd_page_headers(label: &str, text: &str) -> String {
    // MATLAB names each page (`x(:,:,1) =`) and prints no separate `x =`.
    let text = text.strip_prefix('\n').unwrap_or(text);
    let mut out = String::new();
    for (idx, line) in text.lines().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        if is_nd_page_header(line) {
            out.push_str(label);
            out.push_str(line.trim());
        } else {
            out.push_str(line);
        }
    }
    out
}
