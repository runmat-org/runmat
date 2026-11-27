//! The complete R2026a `profile('info')` structure from one stopped snapshot.
//!
//! Reference: https://www.mathworks.com/help/releases/R2026a/matlab/ref/profile.html
//! (output argument `p`). Field order follows that page: FunctionTable,
//! FunctionHistory, ClockPrecision, ClockSpeed, Name, Overhead. Each
//! FunctionTable row has CompleteName, FunctionName, FileName, Type, NumCalls,
//! TotalTime, TotalRecursiveTime, Children, Parents, ExecutedLines,
//! IsRecursive and PartialData.
use super::*;
use crate::execution::RootedValue;
use runmat_value::{Tensor, Value};

const ROW_FIELDS: [&str; 12] = [
    "CompleteName",
    "FunctionName",
    "FileName",
    "Type",
    "NumCalls",
    "TotalTime",
    "TotalRecursiveTime",
    "Children",
    "Parents",
    "ExecutedLines",
    "IsRecursive",
    "PartialData",
];
const CHILD_FIELDS: [&str; 3] = ["Index", "NumCalls", "TotalTime"];
const PARENT_FIELDS: [&str; 2] = ["Index", "NumCalls"];

/// Names and type of one FunctionTable row.
pub(super) struct ProfilerRowLabels {
    pub function_name: String,
    pub file_name: String,
    pub complete_name: String,
    pub type_name: &'static str,
}

struct ProfilerRowValues {
    complete_name: Value,
    function_name: Value,
    file_name: Value,
    type_name: Value,
    calls: Value,
    total_time: Value,
    children: RootedValue,
    parents: RootedValue,
    lines: Value,
    recursive: Value,
    partial: Value,
}

impl ProfilerSnapshot {
    /// FunctionName follows the reference: a local function includes its main
    /// function (`myFunction>square`). FileName is the main file's full path,
    /// or empty when the code did not come from a file.
    pub(super) fn row_labels(&self, index: usize) -> ProfilerRowLabels {
        use runmat_types::FunctionSourceRole as Role;
        let row = &self.functions()[index];
        let source = row.source_facts();
        let file_name = source
            .as_ref()
            .and_then(|source| source.fullpath_name())
            .unwrap_or("")
            .to_owned();
        let (function_name, type_name) = if let Some(script) = row.script_definition() {
            let name = script
                .source_info()
                .map(|info| script_name(info.fullpath_name().unwrap_or(info.name())))
                .unwrap_or_default();
            (name, "M-script")
        } else if let Some(metadata) = row.definition_metadata() {
            let display = metadata.display_name();
            if let Some(class) = metadata.class_owner() {
                (
                    format!("{}.{}", class.declaring_class(), class.method()),
                    "M-method",
                )
            } else {
                let owner = metadata
                    .name_owner()
                    .map(|owner| owner.display_name())
                    .filter(|owner| !owner.is_empty() && *owner != display);
                match metadata.source_role() {
                    Role::Local => (
                        owner.map_or_else(
                            || display.to_owned(),
                            |owner| format!("{owner}>{}", metadata.local_name().unwrap_or(display)),
                        ),
                        "M-subfunction",
                    ),
                    Role::Nested => (
                        owner.map_or_else(
                            || display.to_owned(),
                            |owner| format!("{owner}>{display}"),
                        ),
                        "M-nested-function",
                    ),
                    Role::Anonymous => (display.to_owned(), "M-anonymous-function"),
                    _ => (
                        metadata
                            .qualified_binding_name()
                            .unwrap_or(display)
                            .to_owned(),
                        "M-function",
                    ),
                }
            }
        } else {
            (String::new(), "M-function")
        };
        let leaf = function_name
            .rsplit('>')
            .next()
            .unwrap_or(function_name.as_str());
        let complete_name = if file_name.is_empty() {
            function_name.clone()
        } else {
            format!("{file_name}>{leaf}")
        };
        ProfilerRowLabels {
            function_name,
            file_name,
            complete_name,
            type_name,
        }
    }

    /// Inclusive time for the row: completed nonrecursive intervals plus the
    /// part of calls that `profile off`/`info` stopped.
    pub(super) fn row_total_time(&self, index: usize) -> f64 {
        let row = &self.functions()[index];
        (row.nonrecursive_elapsed + row.control_stopped_elapsed).as_secs_f64()
    }

    /// ExecutedLines rows sorted by line: [line, executions, seconds].
    pub(super) fn row_executed_lines(&self, index: usize) -> Vec<(u64, u64, f64)> {
        let mut lines: Vec<(u64, u64, f64)> = Vec::new();
        for line in self.lines_for_function(index) {
            let ProfilerLineKind::SourceLine(number) = line.kind() else {
                continue;
            };
            let seconds = line.completed_elapsed().unwrap_or_default()
                + line.control_stopped_elapsed().unwrap_or_default();
            match lines.iter_mut().find(|entry| entry.0 == number) {
                Some(entry) => {
                    entry.1 += line.visits();
                    entry.2 += seconds.as_secs_f64();
                }
                None => lines.push((number, line.visits(), seconds.as_secs_f64())),
            }
        }
        lines.sort_by_key(|entry| entry.0);
        lines
    }

    /// PartialData: a later row for the same complete name means the
    /// definition was replaced (edited or cleared) while profiling, so this
    /// row holds data up to that point. A collection that stopped on a fault
    /// while this row was running is partial too.
    fn row_partial(&self, index: usize, labels: &[ProfilerRowLabels]) -> bool {
        let row = &self.functions()[index];
        let replaced = !labels[index].complete_name.is_empty()
            && labels[index + 1..]
                .iter()
                .any(|later| later.complete_name == labels[index].complete_name);
        let interrupted = self.status.fault.is_some() && row.calls > row.completed + row.failed;
        replaced || interrupted
    }

    /// Build the full report. Every field is present for every row; empty
    /// relations are 0-by-1 structure arrays and no executed lines is 0-by-3.
    pub(super) async fn project_full_info_captured(
        &self,
        runtime: &RuntimeContext,
        captured: &super::super::host_allocation::CapturedHostAllocation,
    ) -> Result<RootedValue, crate::RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(crate::execution::ExecutionServiceError::ForeignScope
                .into_runtime_error_in_context(Some(runtime)));
        }
        let check = || {
            captured
                .check(runtime)
                .map_err(|cause| language::allocation(runtime, cause))
        };
        let count = self.functions().len();
        let labels: Vec<ProfilerRowLabels> = (0..count).map(|i| self.row_labels(i)).collect();
        let mut cooperation = runtime.cpu_cooperation();
        let mut rows = Vec::with_capacity(count);
        for index in 0..count {
            cooperation
                .checkpoint(1)
                .await
                .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))?;
            check()?;
            let row = &self.functions()[index];
            let label = &labels[index];
            let text = |text: &str| language::character_parts_captured(runtime, captured, &[text]);
            let children: Vec<(f64, f64, f64)> = self
                .outgoing_edges(index)
                .map(|edge| {
                    (
                        (edge.child + 1) as f64,
                        edge.calls as f64,
                        (edge.elapsed + edge.control_stopped_elapsed).as_secs_f64(),
                    )
                })
                .collect();
            let parents: Vec<(f64, f64)> = self
                .incoming_edges(index)
                .map(|edge| ((edge.parent + 1) as f64, edge.calls as f64))
                .collect();
            let children =
                crate::execution::structure::construct_generated_structure_owned_captured(
                    Some(runtime),
                    Some(captured),
                    CHILD_FIELDS.iter().copied(),
                    &[children.len(), 1],
                    |name, i| {
                        let (index, calls, time) = children[i];
                        Ok(Value::Num(match name {
                            "Index" => index,
                            "NumCalls" => calls,
                            _ => time,
                        }))
                    },
                )?;
            let parents =
                crate::execution::structure::construct_generated_structure_owned_captured(
                    Some(runtime),
                    Some(captured),
                    PARENT_FIELDS.iter().copied(),
                    &[parents.len(), 1],
                    |name, i| {
                        let (index, calls) = parents[i];
                        Ok(Value::Num(if name == "Index" { index } else { calls }))
                    },
                )?;
            let executed = self.row_executed_lines(index);
            let n = executed.len();
            let mut data = vec![0.0; n * 3];
            for (r, (line, visits, seconds)) in executed.iter().enumerate() {
                data[r] = *line as f64;
                data[r + n] = *visits as f64;
                data[r + 2 * n] = *seconds;
            }
            let lines = Value::Tensor(Tensor::new_2d(data, n, 3).map_err(language::invalid)?);
            rows.push(ProfilerRowValues {
                complete_name: text(&label.complete_name)?,
                function_name: text(&label.function_name)?,
                file_name: text(&label.file_name)?,
                type_name: text(label.type_name)?,
                calls: Value::Num(row.calls as f64),
                total_time: Value::Num(self.row_total_time(index)),
                children,
                parents,
                lines,
                recursive: Value::Num(if row.observed_recursion { 1.0 } else { 0.0 }),
                partial: Value::Bool(self.row_partial(index, &labels)),
            });
        }
        check()?;
        let zero = Value::Num(0.0);
        let table = crate::execution::structure::construct_generated_structure_captured(
            runtime,
            captured,
            ROW_FIELDS.iter().copied(),
            &[count, 1],
            |name, index| {
                let row = &rows[index];
                Ok(match name {
                    "CompleteName" => &row.complete_name,
                    "FunctionName" => &row.function_name,
                    "FileName" => &row.file_name,
                    "Type" => &row.type_name,
                    "NumCalls" => &row.calls,
                    "TotalTime" => &row.total_time,
                    // The reference: "MATLAB no longer uses this field."
                    "TotalRecursiveTime" => &zero,
                    "Children" => row.children.value(),
                    "Parents" => row.parents.value(),
                    "ExecutedLines" => &row.lines,
                    "IsRecursive" => &row.recursive,
                    _ => &row.partial,
                })
            },
        )?;
        let history = self.full_function_history()?;
        assemble_report(
            runtime,
            captured,
            table,
            history,
            self.clock_precision(),
            self.clock_speed_hz(),
        )
    }
}

/// `profile('info')` with no collected statistics (never started, or after
/// `profile clear`): an empty 0-by-1 FunctionTable with every field and an
/// empty FunctionHistory with the rows of the selected history mode.
pub(super) fn empty_info_report(
    runtime: &RuntimeContext,
    captured: &super::super::host_allocation::CapturedHostAllocation,
    history: ProfilerHistoryMode,
    timer: RuntimeObservationClockMode,
) -> Result<RootedValue, crate::RuntimeError> {
    let table = crate::execution::structure::construct_generated_structure_owned_captured(
        Some(runtime),
        Some(captured),
        ROW_FIELDS.iter().copied(),
        &[0, 1],
        |_, _| Err(language::invalid("an empty FunctionTable has no rows")),
    )?;
    let rows = if history == ProfilerHistoryMode::Timestamp {
        4
    } else {
        2
    };
    let history = Tensor::new_2d(Vec::new(), rows, 0).map_err(language::invalid)?;
    let precision = runtime
        .service_ports()
        .physical_observation_clock(timer)
        .ok()
        .flatten()
        .and_then(|clock| clock.domain().nominal_resolution());
    assemble_report(runtime, captured, table, history, precision, None)
}

fn assemble_report(
    runtime: &RuntimeContext,
    captured: &super::super::host_allocation::CapturedHostAllocation,
    table: RootedValue,
    history: Tensor,
    precision: Option<Duration>,
    speed: Option<f64>,
) -> Result<RootedValue, crate::RuntimeError> {
    let history = RootedValue::in_captured_context(Value::Tensor(history), runtime, captured)?;
    // ClockSpeed is the retained CPU frequency estimate; 0 means the host
    // reported none. ClockPrecision is the selected timer's resolution.
    let precision = Value::Num(precision.map_or(1e-9, |precision| precision.as_secs_f64()));
    let speed = Value::Num(speed.unwrap_or(0.0));
    let name = language::character_parts_captured(runtime, captured, &["RunMat"])?;
    let overhead = Value::Num(0.0);
    let report = crate::execution::structure::construct_struct_from_fields_in_captured_context(
        runtime,
        captured,
        [
            ("FunctionTable", table.value()),
            ("FunctionHistory", history.value()),
            ("ClockPrecision", &precision),
            ("ClockSpeed", &speed),
            ("Name", &name),
            ("Overhead", &overhead),
        ]
        .into_iter(),
    )?;
    captured
        .check(runtime)
        .map_err(|cause| language::allocation(runtime, cause))?;
    Ok(report)
}

impl ProfilerSnapshot {
    /// FunctionHistory: row 1 is 0 for entry and 1 for exit, row 2 the
    /// FunctionTable index, rows 3 and 4 (timestamp mode) the seconds and
    /// microseconds since the Epoch. Events of code without a FunctionTable
    /// row (the command-line request itself) are not listed. With
    /// -nohistory the array is 2-by-0.
    fn full_function_history(&self) -> Result<Tensor, crate::RuntimeError> {
        let rows = match self.history_mode {
            ProfilerHistoryMode::None => {
                return Tensor::new_2d(Vec::new(), 2, 0).map_err(language::invalid)
            }
            ProfilerHistoryMode::Sequence => 2,
            ProfilerHistoryMode::Timestamp => 4,
        };
        let mut data = Vec::new();
        let mut columns = 0;
        for event in self.history() {
            let Some(function) = event
                .function
                .filter(|&index| index < self.functions().len())
            else {
                continue;
            };
            data.push(if event.exit { 1.0 } else { 0.0 });
            data.push((function + 1) as f64);
            if rows == 4 {
                let epoch = event
                    .timestamp
                    .as_ref()
                    .map(RuntimePhysicalClockObservation::epoch_since_unix)
                    .unwrap_or_default();
                data.push(epoch.as_secs() as f64);
                data.push(f64::from(epoch.subsec_micros()));
            }
            columns += 1;
        }
        Tensor::new_2d(data, rows, columns).map_err(language::invalid)
    }
}

/// A script's FunctionName is its file name without folder or extension.
fn script_name(path: &str) -> String {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    file.strip_suffix(".m").unwrap_or(file).to_owned()
}
