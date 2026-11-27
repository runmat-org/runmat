//! Publish a complete profiler report through the selected filesystem.

use crate::call::BuiltinArguments;
use crate::context::host_allocation::{CapturedHostAllocation, HostAllocationError};
use crate::context::RuntimeContext;
use crate::execution::{CpuCooperationBudget, RootedValue};
use crate::{BuiltinResult, RuntimeError};
use runmat_filesystem::{self as fs, CapturedFsResourceLease, FsProvider};
use runmat_value::{StructArray, StructValue, Value};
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
    ) -> BuiltinResult<()> {
        let captured = self.capture_profiler_export_workspace()?;
        SelectedExport::capture(self, captured, directory)?
            .export(self, report.value())
            .await
    }

    pub(crate) async fn dispatch_profsave_arguments(
        &self,
        args: BuiltinArguments,
        requested_outputs: usize,
    ) -> BuiltinResult<()> {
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

impl RuntimeContext {
    /// `profile viewer`: stop (already done by the caller's Info transition),
    /// build the full report and show it in the selected application viewer.
    /// A host without a viewer fails explicitly.
    pub(super) async fn present_profiler_viewer(
        &self,
        report: super::ProfilerLanguageProjection,
    ) -> BuiltinResult<()> {
        use crate::context::{
            GeneratedWebViewerReport, WebViewerContent, WebViewerOptions, WebViewerRequest,
        };
        let presenter = self.selected_web_viewer().ok_or_else(|| {
            crate::build_runtime_error(
                "profile: this host has no application viewer; use profile('info') or profsave",
            )
            .with_builtin("profile")
            .with_identifier("RunMat:Profiler:ViewerUnavailable")
            .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
            .build()
        })?;
        let captured =
            CapturedHostAllocation::capture(self).map_err(|source| allocation(self, source))?;
        let report = match report {
            super::ProfilerLanguageProjection::Info(info) => {
                info.snapshot()
                    .project_full_info_captured(self, &captured)
                    .await?
            }
            super::ProfilerLanguageProjection::EmptyInfo(options) => {
                super::full_report::empty_info_report(
                    self,
                    &captured,
                    options.history,
                    options.timer,
                )?
            }
            _ => return Err(invalid("the selected profiler did not return a report")),
        };
        let body = render_viewer_document(self, report.value()).await?;
        let mut html = Page::new(MAX_REPORT_BYTES);
        html.write_str("<!doctype html><meta charset=utf-8><title>Profile Summary</title>")
            .map_err(|_| too_large())?;
        html.write_str(STYLE).map_err(|_| too_large())?;
        html.write_str(&body).map_err(|_| too_large())?;
        let request = WebViewerRequest {
            content: WebViewerContent::GeneratedReport(GeneratedWebViewerReport::profile_summary(
                html.text,
            )),
            options: WebViewerOptions {
                new_tab: false,
                hide_address_box: true,
                hide_toolbar: true,
            },
        };
        self.present_to_selected_web_viewer(&presenter, request, false, |_, _| {
            Ok(crate::execution::RootedValueSequence::empty())
        })
        .await?;
        Ok(())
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
        Ok(selected)
    }

    async fn export(&self, runtime: &RuntimeContext, report: &Value) -> BuiltinResult<()> {
        self.check(runtime)?;
        let rendered = prepare(runtime, self, report).await?;
        self.publish(runtime, rendered).await
    }

    async fn export_current(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        self.check(runtime)?;
        // The same stopped snapshot as profile('info') is required. Leave
        // the selected filesystem untouched if the full projection refuses.
        let projection = runtime
            .dispatch_current_profiler_report_captured(&self.captured)
            .await;
        self.check(runtime)?;
        let report = projection?
            .into_language_value(runtime)
            .await?
            .ok_or_else(|| invalid("the selected profiler did not return a report"))?;
        self.export(runtime, report.value()).await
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
    ) -> BuiltinResult<()> {
        self.check(runtime)?;
        self.io(runtime, self.provider.create_dir_all(&self.path))
            .await?;
        // Function pages first; the summary that links them is written last.
        for page in &rendered.functions {
            let path = self.path.join(&page.filename);
            self.write_page(runtime, &path, page.html.as_bytes())
                .await?;
        }
        let index = self.path.join("file0.html");
        self.write_page(runtime, &index, rendered.index.as_bytes())
            .await
    }

    /// Each page is replaced atomically where the provider supports it (native
    /// files); browser and memory providers write the page in one call.
    async fn write_page(
        &self,
        runtime: &RuntimeContext,
        path: &Path,
        bytes: &[u8],
    ) -> BuiltinResult<()> {
        if self.provider.supports_atomic_replace() {
            self.io(runtime, self.provider.atomic_replace(path, bytes))
                .await
                .map(|_| ())
        } else {
            self.io(runtime, self.provider.write(path, bytes)).await
        }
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
    selected: Option<&'a SelectedExport>,
    cooperation: CpuCooperationBudget,
}

impl RenderChecks<'_> {
    async fn checkpoint(&mut self, units: u64) -> BuiltinResult<()> {
        self.cooperation
            .checkpoint(units)
            .await
            .map_err(|source| source.into_runtime_error_in_context(Some(self.runtime)))?;
        match self.selected {
            Some(selected) => selected.check(self.runtime),
            None => Ok(()),
        }
    }
}

/// Where links between the summary and function pages point.
#[derive(Clone, Copy, PartialEq)]
enum Links {
    /// profsave: `file0.html` is the summary, `fileK.html` is FunctionTable row K.
    Files,
    /// profile viewer: one document with sections `#file0`, `#fileK`.
    Anchors,
}

impl Links {
    fn href(self, page: usize) -> String {
        match self {
            Self::Files => format!("file{page}.html"),
            Self::Anchors => format!("#file{page}"),
        }
    }
}

/// One FunctionTable row's validated statistics.
struct RowFacts {
    calls: f64,
    total: f64,
    self_time: f64,
}

fn row_facts(table: &Table<'_>, row: usize) -> BuiltinResult<RowFacts> {
    let calls = whole_statistic(table.field(row, "NumCalls"), "NumCalls")?;
    let total = statistic(table.field(row, "TotalTime"), "TotalTime")?;
    let mut children = 0.0;
    if let Some(value) = table.field(row, "Children") {
        if let Some(rows) = relation_rows(value, "Children")? {
            for child in 0..rows.len() {
                children += statistic(rows.field(child, "TotalTime"), "TotalTime")?;
            }
        }
    }
    Ok(RowFacts {
        calls,
        total,
        self_time: (total - children).max(0.0),
    })
}

fn relation_rows<'a>(value: &'a Value, field: &str) -> BuiltinResult<Option<Table<'a>>> {
    // A supplied report can use plain [] for no rows. It supplies no facts.
    if matches!(value, Value::Tensor(empty)
        if empty.shape().iter().product::<usize>() == 0 && empty.as_f64_slice().is_some())
    {
        return Ok(None);
    }
    let rows = Table::from_structure(value)
        .ok_or_else(|| invalid(format!("{field} must contain structures")))?;
    Ok((rows.len() != 0).then_some(rows))
}

const STYLE: &str =
    "<style>body{font-family:sans-serif;margin:16px}table{border-collapse:collapse}\
th,td{border:1px solid #bbb;padding:2px 8px;text-align:left}td.n{text-align:right}</style>";

async fn prepare(
    runtime: &RuntimeContext,
    selected: &SelectedExport,
    report: &Value,
) -> BuiltinResult<RenderedReport> {
    render(runtime, Some(selected), report, Links::Files).await
}

/// Render the summary page and one page per FunctionTable row, following the
/// Profiler report layout: a summary of every function with calls, total and
/// self time, and per-function pages with parents, the lines where the most
/// time was spent, children and every executed line.
async fn render(
    runtime: &RuntimeContext,
    selected: Option<&SelectedExport>,
    report: &Value,
    links: Links,
) -> BuiltinResult<RenderedReport> {
    let table = Table::for_report(report)?;
    if table.len() > MAX_FUNCTIONS {
        return Err(invalid(
            "FunctionTable exceeds the HTML report function limit",
        ));
    }
    let mut checks = RenderChecks {
        runtime,
        selected,
        cooperation: runtime.cpu_cooperation(),
    };
    let mut facts = Vec::new();
    facts
        .try_reserve_exact(table.len())
        .map_err(|_| too_large())?;
    for row in 0..table.len() {
        checks.checkpoint(1).await?;
        table
            .field(row, "FunctionName")
            .ok_or_else(|| invalid("missing FunctionName"))?;
        facts.push(row_facts(&table, row)?);
    }
    let mut functions = Vec::new();
    functions
        .try_reserve_exact(table.len())
        .map_err(|_| too_large())?;
    let mut remaining = MAX_REPORT_BYTES;
    let mut index = Page::new(MAX_REPORT_BYTES);
    if links == Links::Files {
        index
            .write_str("<!doctype html><meta charset=utf-8><title>Profile Summary</title>")
            .map_err(|_| too_large())?;
        index.write_str(STYLE).map_err(|_| too_large())?;
    }
    let longest = facts.iter().map(|row| row.total).fold(0.0, f64::max);
    write!(
        index,
        "<section id=file0><h1>Profile Summary</h1><p>{} functions profiled. Self time is \
         the time spent in a function excluding the time spent in its child functions.</p>\
         <table><thead><tr><th>Function Name</th><th>Calls</th><th>Total Time (s)</th>\
         <th>Self Time (s)</th><th>Total Time Plot</th></tr></thead><tbody>",
        table.len()
    )
    .map_err(|_| too_large())?;
    let mut order: Vec<usize> = (0..table.len()).collect();
    order.sort_by(|&a, &b| facts[b].total.total_cmp(&facts[a].total).then(a.cmp(&b)));
    for &row in &order {
        checks.checkpoint(1).await?;
        let name = table.field(row, "FunctionName").expect("validated");
        let fact = &facts[row];
        write!(index, "<tr><td><a href=\"{}\">", links.href(row + 1)).map_err(|_| too_large())?;
        write_text(&mut index, name, &mut checks).await?;
        index.write_str("</a>").map_err(|_| too_large())?;
        if let Some(kind) = table.field(row, "Type") {
            index.write_str(" (").map_err(|_| too_large())?;
            write_text(&mut index, kind, &mut checks).await?;
            index.write_str(")").map_err(|_| too_large())?;
        }
        write!(
            index,
            "</td><td class=n>{}</td><td class=n>{:.6}</td><td class=n>{:.6}</td>\
             <td><meter min=0 max=\"{}\" value=\"{}\"></meter></td></tr>",
            fact.calls,
            fact.total,
            fact.self_time,
            if longest > 0.0 { longest } else { 1.0 },
            fact.total
        )
        .map_err(|_| too_large())?;
    }
    index
        .write_str("</tbody></table></section>")
        .map_err(|_| too_large())?;
    for row in 0..table.len() {
        checks.checkpoint(1).await?;
        let mut page = Page::new(
            remaining
                .checked_sub(index.text.len())
                .ok_or_else(too_large)?,
        );
        if links == Links::Files {
            page.write_str("<!doctype html><meta charset=utf-8><title>")
                .map_err(|_| too_large())?;
            write_text(
                &mut page,
                table.field(row, "FunctionName").expect("validated"),
                &mut checks,
            )
            .await?;
            page.write_str("</title>").map_err(|_| too_large())?;
            page.write_str(STYLE).map_err(|_| too_large())?;
        }
        write_function_page(&mut page, &table, &facts, row, links, &mut checks).await?;
        let html = page.text;
        remaining = remaining.checked_sub(html.len()).ok_or_else(too_large)?;
        index.limit = remaining;
        functions.push(FunctionPage {
            filename: format!("file{}.html", row + 1),
            html,
        });
    }
    checks.checkpoint(0).await?;
    Ok(RenderedReport {
        functions,
        index: index.text,
    })
}

async fn write_function_page(
    page: &mut Page,
    table: &Table<'_>,
    facts: &[RowFacts],
    row: usize,
    links: Links,
    checks: &mut RenderChecks<'_>,
) -> BuiltinResult<()> {
    let name = table.field(row, "FunctionName").expect("validated");
    let fact = &facts[row];
    write!(
        page,
        "<section id=file{}><p><a href=\"{}\">Profile Summary</a></p><h1>",
        row + 1,
        links.href(0)
    )
    .map_err(|_| too_large())?;
    write_text(page, name, checks).await?;
    page.write_str("</h1><p>").map_err(|_| too_large())?;
    if let Some(kind) = table.field(row, "Type") {
        write_text(page, kind, checks).await?;
        page.write_str(" ").map_err(|_| too_large())?;
    }
    write!(
        page,
        "called {} times, total time {:.6} s, self time {:.6} s.</p>",
        fact.calls, fact.total, fact.self_time
    )
    .map_err(|_| too_large())?;
    if let Some(file) = table.field(row, "FileName") {
        if !matches!(file, Value::CharArray(text) if text.data().is_empty()) {
            page.write_str("<p>File: <code>").map_err(|_| too_large())?;
            write_text(page, file, checks).await?;
            page.write_str("</code></p>").map_err(|_| too_large())?;
        }
    }
    if let Some(parents) = table.field(row, "Parents") {
        write_relations(page, table, Relation::Parent, parents, fact, links, checks).await?;
    }
    let lines = match table.field(row, "ExecutedLines") {
        Some(lines) => line_rows(lines)?,
        None => Vec::new(),
    };
    if !lines.is_empty() {
        let mut busiest = lines.clone();
        busiest.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.total_cmp(&b.0)));
        busiest.truncate(5);
        page.write_str("<h2>Lines where the most time was spent</h2><table><thead><tr><th>Line Number</th><th>Calls</th><th>Total Time (s)</th><th>% Time</th><th>Time Plot</th></tr></thead><tbody>").map_err(|_| too_large())?;
        for (line, calls, seconds) in &busiest {
            checks.checkpoint(1).await?;
            write!(
                page,
                "<tr><td class=n>{line}</td><td class=n>{calls}</td><td class=n>{seconds:.6}</td><td class=n>{:.1}%</td><td><meter min=0 max=\"{}\" value=\"{seconds}\"></meter></td></tr>",
                percent(*seconds, fact.total),
                if fact.total > 0.0 { fact.total } else { 1.0 }
            )
            .map_err(|_| too_large())?;
        }
        page.write_str("</tbody></table>")
            .map_err(|_| too_large())?;
    }
    if let Some(children) = table.field(row, "Children") {
        write_relations(page, table, Relation::Child, children, fact, links, checks).await?;
    }
    if !lines.is_empty() {
        page.write_str("<h2>Executed lines</h2><table><thead><tr><th>Line</th><th>Calls</th><th>Total Time (s)</th></tr></thead><tbody>").map_err(|_| too_large())?;
        for (line, calls, seconds) in &lines {
            checks.checkpoint(1).await?;
            write!(
                page,
                "<tr><td class=n>{line}</td><td class=n>{calls}</td><td class=n>{seconds:.6}</td></tr>"
            )
            .map_err(|_| too_large())?;
        }
        page.write_str("</tbody></table>")
            .map_err(|_| too_large())?;
    }
    page.write_str("</section>").map_err(|_| too_large())
}

fn percent(part: f64, whole: f64) -> f64 {
    if whole > 0.0 {
        100.0 * part / whole
    } else {
        0.0
    }
}

fn line_rows(lines: &Value) -> BuiltinResult<Vec<(f64, f64, f64)>> {
    let Value::Tensor(tensor) = lines else {
        return Err(invalid("ExecutedLines must be a double matrix"));
    };
    let data = tensor
        .as_f64_slice()
        .ok_or_else(|| invalid("ExecutedLines must be double"))?;
    if data.is_empty() {
        return Ok(Vec::new());
    }
    let [rows, 3] = tensor.shape() else {
        return Err(invalid("ExecutedLines must have three columns"));
    };
    let mut out = Vec::new();
    out.try_reserve_exact(*rows).map_err(|_| too_large())?;
    for row in 0..*rows {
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
        out.push((line, calls, seconds));
    }
    Ok(out)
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
    fact: &RowFacts,
    links: Links,
    checks: &mut RenderChecks<'_>,
) -> BuiltinResult<()> {
    let field = relation.field();
    let Some(rows) = relation_rows(value, field)? else {
        return Ok(());
    };
    let heading = match relation {
        Relation::Parent => "Parents (calling functions)",
        Relation::Child => "Children (called functions)",
    };
    write!(
        page,
        "<h2>{heading}</h2><table><thead><tr><th>Index</th><th>Function Name</th><th>Function Type</th><th>Calls</th>"
    )
    .map_err(|_| too_large())?;
    if matches!(relation, Relation::Child) {
        page.write_str("<th>Total Time (s)</th><th>% Time</th>")
            .map_err(|_| too_large())?;
    }
    page.write_str("</tr></thead><tbody>")
        .map_err(|_| too_large())?;
    for row in 0..rows.len() {
        checks.checkpoint(1).await?;
        let index = whole_statistic(rows.field(row, "Index"), "Index")?;
        if index < 1.0 || index > functions.len() as f64 {
            return Err(invalid(format!("{field} index is outside FunctionTable")));
        }
        let target = index as usize - 1;
        let name = functions
            .field(target, "FunctionName")
            .ok_or_else(|| invalid("missing related FunctionName"))?;
        let calls = whole_statistic(rows.field(row, "NumCalls"), "NumCalls")?;
        write!(
            page,
            "<tr><td>{index}</td><td><a href=\"{}\">",
            links.href(index as usize)
        )
        .map_err(|_| too_large())?;
        write_text(page, name, checks).await?;
        page.write_str("</a></td><td>").map_err(|_| too_large())?;
        if let Some(kind) = functions.field(target, "Type") {
            write_text(page, kind, checks).await?;
        }
        write!(page, "</td><td class=n>{calls}</td>").map_err(|_| too_large())?;
        if matches!(relation, Relation::Child) {
            let seconds = statistic(rows.field(row, "TotalTime"), "TotalTime")?;
            write!(
                page,
                "<td class=n>{seconds:.6}</td><td class=n>{:.1}%</td>",
                percent(seconds, fact.total)
            )
            .map_err(|_| too_large())?;
        }
        page.write_str("</tr>").map_err(|_| too_large())?;
    }
    page.write_str("</tbody></table>").map_err(|_| too_large())
}

/// The single-document form of the report for the selected application
/// viewer: the summary followed by every function section, linked by anchors.
pub(super) async fn render_viewer_document(
    runtime: &RuntimeContext,
    report: &Value,
) -> BuiltinResult<String> {
    let rendered = render(runtime, None, report, Links::Anchors).await?;
    let mut html = Page::new(MAX_REPORT_BYTES);
    html.write_str(&rendered.index).map_err(|_| too_large())?;
    for page in &rendered.functions {
        html.write_str(&page.html).map_err(|_| too_large())?;
    }
    Ok(html.text)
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
            assert_eq!(rendered.functions[0].filename, "file1.html");
            // A provider without atomic replacement (browser, memory) writes pages.
            let memory = SelectedExport {
                captured: CapturedHostAllocation::capture(&runtime).unwrap(),
                provider: Arc::new(fs::MemoryFsProvider::new()),
                path: PathBuf::from("/memory-report"),
                lease: None,
            };
            memory.publish(&runtime, rendered).await.unwrap();
            assert!(memory
                .provider
                .metadata(&memory.path.join("file0.html"))
                .await
                .is_ok());

            let folder = Value::from(directory.to_str().unwrap());
            let args = [first, folder.clone()];
            let outputs = crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime, "profsave", &args, 0,
            )
            .await
            .unwrap();
            assert!(outputs.as_slice().is_empty());
            let index = std::fs::read_to_string(directory.join("file0.html")).unwrap();
            assert!(index.contains("<h1>Profile Summary</h1>"));
            assert!(index.contains("href=\"file1.html\""));
            assert!(index.contains("&lt;source&amp;name&gt;") && !index.contains("<source&name>"));
            let details = std::fs::read_to_string(directory.join("file1.html")).unwrap();
            assert!(details.contains("href=\"file0.html\""));
            assert!(details.contains("&lt;source&amp;name&gt;"));
            assert!(
                details.contains("<td class=n>4</td><td class=n>2</td><td class=n>0.500000</td>")
            );
            assert!(details.contains("<h2>Parents (calling functions)</h2>"));
            assert!(details.contains("<h2>Children (called functions)</h2>"));
            assert!(details.contains("<h2>Lines where the most time was spent</h2>"));
            // Self time is total time less the children's time: 1.25 - 0.75.
            assert!(details.contains("self time 0.500000 s"));

            let malformed = [supplied_report("must not be published", 2.), folder];
            let error = crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime, "profsave", &malformed, 0,
            )
            .await
            .unwrap_err();
            assert_eq!(error.identifier(), Some("RunMat:profsave:InvalidReport"));
            assert!(error.to_string().contains("outside FunctionTable"));
            assert_eq!(
                std::fs::read_to_string(directory.join("file0.html")).unwrap(),
                index
            );
            assert_eq!(std::fs::read_dir(&directory).unwrap().count(), 2);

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
            selected.export_current(&runtime).await.unwrap();
            let status = runtime.profiler_collector_status().unwrap();
            assert!(!status.running);
            assert_eq!(status.completed, 1);
            assert!(current_directory.join("file0.html").exists());
        });
    }

    #[test]
    fn profile_viewer_stops_and_presents_the_report_in_the_selected_viewer() {
        use crate::context::{
            PreparedWebViewerPresentation, RuntimePreparedWebViewer, RuntimeServiceFuture,
            RuntimeServicePorts, RuntimeWebViewerService, RuntimeWebViewerTab,
            WebViewerCommitOutcome, WebViewerContent, WebViewerRequest, WebViewerTab,
        };
        use runmat_execution::CancellationToken;
        use std::cell::RefCell;

        struct Tab;
        impl RuntimeWebViewerTab for Tab {
            fn close(&self, _: CancellationToken) -> RuntimeServiceFuture<WebViewerCommitOutcome> {
                Box::pin(async { WebViewerCommitOutcome::Committed })
            }
        }
        type Shown = Rc<RefCell<Vec<(String, String)>>>;
        struct Publication(Shown, (String, String));
        impl RuntimePreparedWebViewer for Publication {
            fn commit(
                self: Box<Self>,
                _: CancellationToken,
            ) -> RuntimeServiceFuture<WebViewerCommitOutcome> {
                Box::pin(async move {
                    self.0.borrow_mut().push(self.1);
                    WebViewerCommitOutcome::Committed
                })
            }
        }
        struct Viewer(Shown);
        impl RuntimeWebViewerService for Viewer {
            fn prepare_web_viewer(
                &self,
                request: WebViewerRequest,
            ) -> RuntimeServiceFuture<BuiltinResult<PreparedWebViewerPresentation>> {
                let WebViewerContent::GeneratedReport(report) = request.content else {
                    panic!("the profiler report is a generated report");
                };
                let shown = self.0.clone();
                let report = (report.title().to_owned(), report.into_html());
                Box::pin(async move {
                    Ok(PreparedWebViewerPresentation {
                        tab: WebViewerTab::new(Rc::new(Tab)),
                        current_address: "about:srcdoc".to_owned(),
                        publication: Box::new(Publication(shown, report)),
                    })
                })
            }
        }
        futures::executor::block_on(async {
            let shown: Shown = Rc::default();
            let runtime =
                RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                    .with_service_ports(
                        RuntimeServicePorts::default()
                            .with_web_viewer(Rc::new(Viewer(shown.clone()))),
                    );
            let budget = crate::context::ProfilerControlBudget {
                invocations: 8,
                lines: 0,
                maximum_history: 8,
            };
            runtime.install_profiler_control_budget(budget).unwrap();
            let start = crate::context::ProfilerControlRequest::parse(&["on", "-historysize", "8"])
                .unwrap();
            runtime.control_profiler(start, budget).await.unwrap();
            assert!(runtime.profiler_collector_status().unwrap().running);
            let args = [Value::from("viewer")];
            let outputs = crate::call_builtin_sequence_async_with_outputs_in_context(
                &runtime, "profile", &args, 0,
            )
            .await
            .unwrap();
            assert!(outputs.as_slice().is_empty());
            assert!(!runtime.profiler_collector_status().unwrap().running);
            let shown = shown.borrow();
            assert_eq!(shown.len(), 1);
            assert_eq!(shown[0].0, "Profile Summary");
            assert!(shown[0]
                .1
                .contains("<section id=file0><h1>Profile Summary</h1>"));
        });
    }
}
