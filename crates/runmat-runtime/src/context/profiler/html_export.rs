//! Publish a complete profiler report through the selected filesystem.

#[cfg(not(target_arch = "wasm32"))]
use crate::call::BuiltinArguments;
use crate::context::host_allocation::{CapturedHostAllocation, HostAllocationError};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, RootedValue};
use crate::{BuiltinResult, RuntimeError};
use runmat_filesystem::{self as fs, AtomicReplaceOutcome, CapturedFsResourceLease, FsProvider};
use runmat_value::{StructArray, StructValue, Value};
use sha2::{Digest, Sha256};
use std::fmt::{self, Write};
use std::future::{poll_fn, Future};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::task::Poll;

const BUILTIN: &str = "profsave";
const MAX_FUNCTIONS: usize = 4096;
const MAX_REPORT_BYTES: usize = 16 * 1024 * 1024;

impl RuntimeContext {
    /// Export an existing rooted report to the selected filesystem. The
    /// summary is installed last; it references complete immutable pages.
    /// This operation neither stops the profiler nor opens a viewer.
    pub async fn export_profiler_html(
        &self,
        report: &RootedValue,
        directory: &Path,
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        let captured = self.capture_profiler_export_workspace()?;
        SelectedExport::capture(self, captured, directory)?
            .export(self, report.value())
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) async fn dispatch_profsave_arguments(
        &self,
        args: BuiltinArguments,
        requested_outputs: usize,
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        if requested_outputs != 0 || args.len() > 2 {
            return Err(invalid("expected zero outputs and up to two arguments"));
        }
        let captured = self.capture_profiler_export_workspace()?;
        let arguments = args.view();
        let folder = match arguments.get(1) {
            None => None,
            Some(value @ (Value::String(_) | Value::StringArray(_) | Value::CharArray(_))) => {
                let folder = crate::call::argument_text::convert_captured(value, self, &captured)?;
                if folder.as_str().is_empty() || folder.as_str().contains('\0') {
                    return Err(invalid("folder name must be nonempty text without NUL"));
                }
                Some(folder)
            }
            Some(_) => {
                return Err(invalid(
                    "folder name must be a string scalar or character vector",
                ))
            }
        };
        let folder = Path::new(
            folder
                .as_ref()
                .map_or("profile_results", |text| text.as_str()),
        );
        let selected = SelectedExport::capture(self, captured, folder)?;
        if let Some(report) = arguments.get(0) {
            return selected.export(self, report).await;
        }
        selected.export_current(self).await
    }

    fn capture_profiler_export_workspace(&self) -> BuiltinResult<CapturedHostAllocation> {
        let captured =
            CapturedHostAllocation::capture(self).map_err(|source| allocation(self, source))?;
        if captured.control_owner().is_some() {
            return Err(allocation(
                self,
                HostAllocationError::Resource(
                    crate::context::host_effect::HostEffectAllocationError::Unavailable,
                ),
            ));
        }
        Ok(captured)
    }
}

struct SelectedExport {
    captured: CapturedHostAllocation,
    provider: Arc<dyn FsProvider>,
    path: PathBuf,
    lease: Option<CapturedFsResourceLease>,
}

impl SelectedExport {
    fn capture(
        runtime: &RuntimeContext,
        captured: CapturedHostAllocation,
        directory: &Path,
    ) -> BuiltinResult<Self> {
        let selected = {
            let _scope = runtime.enter();
            let (provider, path) = fs::capture_provider_path(directory).map_err(filesystem)?;
            let lease =
                fs::capture_resource_lease_for_effect(provider.clone()).map_err(filesystem)?;
            SelectedExport {
                captured,
                provider,
                path,
                lease,
            }
        };
        selected.check(runtime)?;
        selected.check_publication()?;
        Ok(selected)
    }

    async fn export(
        &self,
        runtime: &RuntimeContext,
        report: &Value,
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        self.check(runtime)?;
        let rendered = prepare(runtime, self, report).await?;
        self.publish(runtime, rendered).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn export_current(
        &self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        self.check(runtime)?;
        // The same stopped snapshot as profile('info') is required. Leave
        // the selected filesystem untouched if the full projection refuses.
        let projection = runtime
            .dispatch_current_profiler_report_captured(&self.captured)
            .await;
        self.check(runtime)?;
        let report = projection?
            .into_language_value()?
            .ok_or_else(|| invalid("the selected profiler did not return a report"))?;
        self.export(runtime, report.value()).await
    }

    fn check_publication(&self) -> BuiltinResult<()> {
        if !self.provider.supports_atomic_replace() {
            return Err(filesystem(io::Error::new(
                io::ErrorKind::Unsupported,
                "selected filesystem does not support atomic report publication",
            )));
        }
        Ok(())
    }

    fn check(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        self.captured
            .check(runtime)
            .map_err(|source| allocation(runtime, source))?;
        if self.lease.as_ref().is_some_and(|lease| !lease.is_valid()) {
            return Err(filesystem(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "selected report filesystem retired",
            )));
        }
        Ok(())
    }

    async fn io<T>(
        &self,
        runtime: &RuntimeContext,
        operation: impl Future<Output = io::Result<T>>,
    ) -> BuiltinResult<T> {
        let mut operation = std::pin::pin!(operation);
        let cooperation = runtime.cpu_cooperation();
        let mut terminal = None;
        let result = cooperation
            .await_cancellable(poll_fn(|cx| -> Poll<BuiltinResult<()>> {
                self.check(runtime)?;
                let _scope = runtime.enter();
                match operation.as_mut().poll(cx) {
                    Poll::Pending => Poll::Pending,
                    Poll::Ready(result) => {
                        terminal = Some(result);
                        Poll::Ready(Ok(()))
                    }
                }
            }))
            .await;
        // A provider's terminal result records whether publication happened.
        // A late cancellation cannot turn a published index into a refusal.
        if let Some(result) = terminal {
            return result.map_err(filesystem);
        }
        result.map_err(|source| source.into_runtime_error_in_context(Some(runtime)))??;
        Err(filesystem(io::Error::other(
            "report output did not return a receipt",
        )))
    }

    async fn publish(
        &self,
        runtime: &RuntimeContext,
        rendered: RenderedReport,
    ) -> BuiltinResult<AtomicReplaceOutcome> {
        self.check(runtime)?;
        self.check_publication()?;
        self.io(runtime, self.provider.create_dir_all(&self.path))
            .await?;
        for page in &rendered.functions {
            let path = self.path.join(&page.filename);
            self.io(
                runtime,
                self.provider.atomic_replace(&path, page.html.as_bytes()),
            )
            .await?;
        }
        let index = self.path.join("index.html");
        self.io(
            runtime,
            self.provider
                .atomic_replace(&index, rendered.index.as_bytes()),
        )
        .await
    }
}

struct FunctionPage {
    filename: String,
    html: String,
}

struct RenderedReport {
    functions: Vec<FunctionPage>,
    index: String,
}

enum Table<'a> {
    Single(&'a StructValue),
    Many(&'a StructArray),
}

impl<'a> Table<'a> {
    fn for_report(report: &'a Value) -> BuiltinResult<Self> {
        let table = match report {
            Value::Struct(report) => report.fields.get("FunctionTable"),
            Value::StructArray(report) if report.len() == 1 => report
                .field_values("FunctionTable")
                .and_then(|field| field.first()),
            _ => None,
        };
        table.and_then(Self::from_structure).ok_or_else(|| {
            invalid("expected a scalar profiler report with a structure FunctionTable")
        })
    }

    fn from_structure(value: &'a Value) -> Option<Self> {
        match value {
            Value::Struct(table) => Some(Self::Single(table)),
            Value::StructArray(table) => Some(Self::Many(table)),
            _ => None,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Many(table) => table.len(),
        }
    }

    fn field(&self, row: usize, key: &str) -> Option<&'a Value> {
        match self {
            Self::Single(table) => table.fields.get(key),
            Self::Many(table) => table.field_values(key).and_then(|field| field.get(row)),
        }
    }
}

struct RenderChecks<'a> {
    runtime: &'a RuntimeContext,
    selected: &'a SelectedExport,
    cooperation: CpuCooperationBudget,
}

impl RenderChecks<'_> {
    async fn checkpoint(&mut self, units: u64) -> BuiltinResult<()> {
        self.cooperation
            .checkpoint(units)
            .await
            .map_err(|source| source.into_runtime_error_in_context(Some(self.runtime)))?;
        self.selected.check(self.runtime)
    }
}

async fn prepare(
    runtime: &RuntimeContext,
    selected: &SelectedExport,
    report: &Value,
) -> BuiltinResult<RenderedReport> {
    let table = Table::for_report(report)?;
    if table.len() > MAX_FUNCTIONS {
        return Err(invalid(
            "FunctionTable exceeds the HTML report function limit",
        ));
    }
    let mut functions = Vec::new();
    functions
        .try_reserve_exact(table.len())
        .map_err(|_| too_large())?;
    let mut remaining = MAX_REPORT_BYTES;
    let mut index = Page::new(MAX_REPORT_BYTES);
    index.write_str("<!doctype html><meta charset=utf-8><title>Profile results</title><h1>Profile results</h1><table><thead><tr><th>Function</th><th>Calls</th><th>Total seconds</th></tr></thead><tbody>").map_err(|_| too_large())?;
    let mut checks = RenderChecks {
        runtime,
        selected,
        cooperation: runtime.cpu_cooperation(),
    };
    for row in 0..table.len() {
        checks.checkpoint(1).await?;
        let name = table
            .field(row, "FunctionName")
            .ok_or_else(|| invalid("missing FunctionName"))?;
        let calls = whole_statistic(table.field(row, "NumCalls"), "NumCalls")?;
        let seconds = statistic(table.field(row, "TotalTime"), "TotalTime")?;
        let mut page = Page::new(
            remaining
                .checked_sub(index.text.len())
                .ok_or_else(too_large)?,
        );
        page.write_str("<!doctype html><meta charset=utf-8><title>Profile function</title><p><a href=\"index.html\">Profile results</a></p><h1>").map_err(|_| too_large())?;
        write_text(&mut page, name, &mut checks).await?;
        write!(
            page,
            "</h1><dl><dt>Calls</dt><dd>{calls}</dd><dt>Total seconds</dt><dd>{seconds}</dd></dl>"
        )
        .map_err(|_| too_large())?;
        if let Some(lines) = table.field(row, "ExecutedLines") {
            write_lines(&mut page, lines, &mut checks).await?;
        }
        for kind in [Relation::Parent, Relation::Child] {
            if let Some(relations) = table.field(row, kind.field()) {
                write_relations(&mut page, &table, kind, relations, &mut checks).await?;
            }
        }
        let html = page.text;
        remaining = remaining.checked_sub(html.len()).ok_or_else(too_large)?;
        let filename = format!(
            "function-{}-{}.html",
            row + 1,
            hex::encode(Sha256::digest(html.as_bytes()))
        );
        index.limit = remaining;
        write!(index, "<tr><td><a href=\"{filename}\">").map_err(|_| too_large())?;
        write_text(&mut index, name, &mut checks).await?;
        write!(index, "</a></td><td>{calls}</td><td>{seconds}</td></tr>")
            .map_err(|_| too_large())?;
        functions.push(FunctionPage { filename, html });
    }
    index
        .write_str("</tbody></table>")
        .map_err(|_| too_large())?;
    checks.checkpoint(0).await?;
    Ok(RenderedReport {
        functions,
        index: index.text,
    })
}

async fn write_lines(
    page: &mut Page,
    lines: &Value,
    checks: &mut RenderChecks<'_>,
) -> BuiltinResult<()> {
    let Value::Tensor(tensor) = lines else {
        return Err(invalid("ExecutedLines must be a double matrix"));
    };
    let data = tensor
        .as_f64_slice()
        .ok_or_else(|| invalid("ExecutedLines must be double"))?;
    if data.is_empty() {
        return Ok(());
    }
    let [rows, 3] = tensor.shape() else {
        return Err(invalid("ExecutedLines must have three columns"));
    };
    page.write_str("<h2>Executed lines</h2><table><thead><tr><th>Line</th><th>Calls</th><th>Total seconds</th></tr></thead><tbody>").map_err(|_| too_large())?;
    for row in 0..*rows {
        checks.checkpoint(1).await?;
        let (line, calls, seconds) = (data[row], data[row + rows], data[row + rows * 2]);
        if !line.is_finite()
            || line < 1.
            || line.fract() != 0.
            || !calls.is_finite()
            || calls < 0.
            || calls.fract() != 0.
            || !seconds.is_finite()
            || seconds < 0.
        {
            return Err(invalid("ExecutedLines contains invalid line statistics"));
        }
        write!(
            page,
            "<tr><td>{line}</td><td>{calls}</td><td>{seconds}</td></tr>"
        )
        .map_err(|_| too_large())?;
    }
    page.write_str("</tbody></table>").map_err(|_| too_large())
}

#[derive(Clone, Copy)]
enum Relation {
    Parent,
    Child,
}

impl Relation {
    fn field(self) -> &'static str {
        match self {
            Self::Parent => "Parents",
            Self::Child => "Children",
        }
    }
}

async fn write_relations(
    page: &mut Page,
    functions: &Table<'_>,
    relation: Relation,
    value: &Value,
    checks: &mut RenderChecks<'_>,
) -> BuiltinResult<()> {
    let field = relation.field();
    // A supplied report can use plain [] for no rows. It supplies no facts.
    if matches!(value, Value::Tensor(empty)
        if empty.shape() == [0, 0] && empty.as_f64_slice().is_some())
    {
        return Ok(());
    }
    let rows = Table::from_structure(value)
        .ok_or_else(|| invalid(format!("{field} must contain structures")))?;
    let count = rows.len();
    if count == 0 {
        return Ok(());
    }
    write!(
        page,
        "<h2>{field}</h2><table><thead><tr><th>Index</th><th>Function</th><th>Calls</th>"
    )
    .map_err(|_| too_large())?;
    if matches!(relation, Relation::Child) {
        page.write_str("<th>Total seconds</th>")
            .map_err(|_| too_large())?;
    }
    page.write_str("</tr></thead><tbody>")
        .map_err(|_| too_large())?;
    for row in 0..count {
        checks.checkpoint(1).await?;
        let index = whole_statistic(rows.field(row, "Index"), "Index")?;
        if index < 1.0 || index > functions.len() as f64 {
            return Err(invalid(format!("{field} index is outside FunctionTable")));
        }
        let name = functions
            .field(index as usize - 1, "FunctionName")
            .ok_or_else(|| invalid("missing related FunctionName"))?;
        let calls = whole_statistic(rows.field(row, "NumCalls"), "NumCalls")?;
        write!(page, "<tr><td>{index}</td><td>").map_err(|_| too_large())?;
        write_text(page, name, checks).await?;
        write!(page, "</td><td>{calls}</td>").map_err(|_| too_large())?;
        if matches!(relation, Relation::Child) {
            let seconds = statistic(rows.field(row, "TotalTime"), "TotalTime")?;
            write!(page, "<td>{seconds}</td>").map_err(|_| too_large())?;
        }
        page.write_str("</tr>").map_err(|_| too_large())?;
    }
    page.write_str("</tbody></table>").map_err(|_| too_large())
}

fn whole_statistic(value: Option<&Value>, field: &'static str) -> BuiltinResult<f64> {
    let value = statistic(value, field)?;
    if value.fract() != 0.0 || value > (1u64 << 53) as f64 {
        return Err(invalid(format!(
            "{field} must be an exact nonnegative whole number"
        )));
    }
    Ok(value)
}

fn statistic(value: Option<&Value>, field: &'static str) -> BuiltinResult<f64> {
    let number = match value {
        Some(Value::Num(number)) => Some(*number),
        Some(Value::Tensor(tensor)) if tensor.shape() == [1, 1] => {
            tensor.as_f64_slice().and_then(|data| data.first()).copied()
        }
        _ => None,
    };
    number
        .filter(|number| number.is_finite() && *number >= 0.)
        .ok_or_else(|| {
            invalid(format!(
                "{field} must be a finite nonnegative double scalar"
            ))
        })
}

async fn write_text(
    page: &mut Page,
    value: &Value,
    checks: &mut RenderChecks<'_>,
) -> BuiltinResult<()> {
    match value {
        Value::CharArray(text) if matches!(text.shape(), [1, _] | [0, 0]) => {
            let characters = char::decode_utf16(text.data().iter().map(|unit| unit.raw()))
                .map(|scalar| scalar.map_err(|_| invalid("invalid UTF-16 FunctionName")));
            write_escaped_characters(page, characters, checks).await
        }
        Value::String(text) if text.as_str().is_some() => {
            let characters = text
                .as_str()
                .expect("validated nonmissing text")
                .chars()
                .map(Ok);
            write_escaped_characters(page, characters, checks).await
        }
        _ => Err(invalid(
            "FunctionName must be a character row or nonmissing string",
        )),
    }
}

async fn write_escaped_characters(
    page: &mut Page,
    characters: impl Iterator<Item = BuiltinResult<char>>,
    checks: &mut RenderChecks<'_>,
) -> BuiltinResult<()> {
    const CHECK_EVERY: u64 = 256;
    let mut completed = 0;
    for scalar in characters {
        if completed == CHECK_EVERY {
            checks.checkpoint(completed).await?;
            completed = 0;
        }
        page.write_escaped(scalar?).map_err(|_| too_large())?;
        completed += 1;
    }
    checks.checkpoint(completed).await
}

struct Page {
    text: String,
    limit: usize,
}

impl Page {
    fn new(limit: usize) -> Self {
        Self {
            text: String::new(),
            limit,
        }
    }

    fn write_escaped(&mut self, scalar: char) -> fmt::Result {
        match scalar {
            '&' => self.write_str("&amp;"),
            '<' => self.write_str("&lt;"),
            '>' => self.write_str("&gt;"),
            '"' => self.write_str("&quot;"),
            '\'' => self.write_str("&#39;"),
            _ => self.write_char(scalar),
        }
    }
}

impl Write for Page {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let size = self.text.len().checked_add(text.len()).ok_or(fmt::Error)?;
        if size > self.limit {
            return Err(fmt::Error);
        }
        self.text.try_reserve(text.len()).map_err(|_| fmt::Error)?;
        self.text.push_str(text);
        Ok(())
    }
}

fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{BUILTIN}: {message}"))
        .with_builtin(BUILTIN)
        .with_identifier("RunMat:profsave:InvalidReport")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn too_large() -> RuntimeError {
    crate::build_runtime_error("profsave: HTML report exceeds the output limit")
        .with_builtin(BUILTIN)
        .with_identifier("RunMat:profsave:ReportLimit")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

fn filesystem(source: io::Error) -> RuntimeError {
    crate::build_runtime_error(format!("{BUILTIN}: {source}"))
        .with_builtin(BUILTIN)
        .with_identifier("RunMat:profsave:Filesystem")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .with_source(source)
        .build()
}

fn allocation(runtime: &RuntimeContext, source: HostAllocationError) -> RuntimeError {
    crate::context::host_allocation::host_allocation_runtime_error(
        Some(runtime),
        "RunMat:profsave:Allocation",
        "profsave: selected report export workspace is unavailable or its authority changed",
        source,
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use std::rc::Rc;

    fn supplied_report(name: &str, related_index: f64) -> Value {
        let row = StructValue::from_fields_unbounded([
            (
                "FunctionName".into(),
                Value::CharArray(runmat_value::CharArray::new_row(name)),
            ),
            ("NumCalls".into(), Value::Num(3.)),
            ("TotalTime".into(), Value::Num(1.25)),
            (
                "ExecutedLines".into(),
                Value::Tensor(runmat_value::Tensor::new_2d(vec![4., 2., 0.5], 1, 3).unwrap()),
            ),
            (
                "Parents".into(),
                Value::Struct(StructValue::from_fields_unbounded([
                    ("Index".into(), Value::Num(related_index)),
                    ("NumCalls".into(), Value::Num(2.)),
                ])),
            ),
            (
                "Children".into(),
                Value::Struct(StructValue::from_fields_unbounded([
                    ("Index".into(), Value::Num(related_index)),
                    ("NumCalls".into(), Value::Num(2.)),
                    ("TotalTime".into(), Value::Num(0.75)),
                ])),
            ),
        ]);
        Value::Struct(StructValue::from_fields_unbounded([(
            "FunctionTable".into(),
            Value::Struct(row),
        )]))
    }

    #[test]
    fn supplied_report_publishes_escaped_function_pages_before_the_summary() {
        futures::executor::block_on(async {
            let runtime =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
            let root = tempfile::tempdir().unwrap();
            let directory = root.path().join("new-profile-results");
            let captured = CapturedHostAllocation::capture(&runtime).unwrap();
            let selected = SelectedExport {
                captured,
                provider: Arc::new(fs::NativeFsProvider),
                path: directory.clone(),
                lease: None,
            };
            let first = supplied_report("<source&name>", 1.);
            let rendered = prepare(&runtime, &selected, &first).await.unwrap();
            let function_file = rendered.functions[0].filename.clone();
            let unsupported = SelectedExport {
                captured: CapturedHostAllocation::capture(&runtime).unwrap(),
                provider: Arc::new(fs::MemoryFsProvider::new()),
                path: PathBuf::from("/unpublished-report"),
                lease: None,
            };
            let error = unsupported.publish(&runtime, rendered).await.unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:profsave:Filesystem"));
            assert!(unsupported
                .provider
                .metadata(&unsupported.path)
                .await
                .is_err());

            let folder = Value::from(directory.to_str().unwrap());
            let args = [first, folder.clone()];
            let outputs = crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime, "profsave", &args, 0,
            )
            .await
            .unwrap();
            assert!(outputs.as_slice().is_empty());
            let index = std::fs::read_to_string(directory.join("index.html")).unwrap();
            assert!(index.contains(&function_file));
            assert!(index.contains("&lt;source&amp;name&gt;") && !index.contains("<source&name>"));
            let details = std::fs::read_to_string(directory.join(&function_file)).unwrap();
            assert!(details.contains("&lt;source&amp;name&gt;"));
            assert!(details.contains("<td>4</td><td>2</td><td>0.5</td>"));
            assert!(details.contains("<h2>Parents</h2>"));
            assert!(details.contains("<h2>Children</h2>"));
            assert!(details.contains("<td>1</td><td>&lt;source&amp;name&gt;</td><td>2</td></tr>"));
            assert!(details
                .contains("<td>1</td><td>&lt;source&amp;name&gt;</td><td>2</td><td>0.75</td>"));

            let malformed = [supplied_report("must not be published", 2.), folder];
            let error = crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime, "profsave", &malformed, 0,
            )
            .await
            .unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:profsave:InvalidReport"));
            assert!(error.to_string().contains("outside FunctionTable"));
            assert_eq!(
                std::fs::read_to_string(directory.join("index.html")).unwrap(),
                index
            );
            assert!(directory.join(function_file).exists());
            assert_eq!(std::fs::read_dir(directory).unwrap().count(), 2);

            // This is the same selected exporter used by bare profsave. The
            // supplied forms above do not stop or install a profiler.
            assert!(runtime.profiler_control_budget().is_none());
            let budget = crate::context::ProfilerControlBudget {
                invocations: 8,
                lines: 0,
                maximum_history: 8,
            };
            runtime.install_profiler_control_budget(budget).unwrap();
            let start = crate::context::ProfilerControlRequest::parse(&[
                "on",
                "-history",
                "-historysize",
                "8",
            ])
            .unwrap();
            runtime.control_profiler(start, budget).await.unwrap();
            runtime
                .begin_profiler_invocation(None)
                .unwrap()
                .finish(&runtime)
                .unwrap();
            assert!(runtime.profiler_collector_status().unwrap().running);
            let current_directory = root.path().join("profile_results");
            let selected = SelectedExport::capture(
                &runtime,
                runtime.capture_profiler_export_workspace().unwrap(),
                &current_directory,
            )
            .unwrap();
            let error = selected.export_current(&runtime).await.unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:Profiler:IncompleteReport"));
            let status = runtime.profiler_collector_status().unwrap();
            assert!(!status.running);
            assert_eq!(status.completed, 1);
            assert!(!current_directory.exists());
        });
    }
}
