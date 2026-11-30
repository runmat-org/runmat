//! MATLAB-facing projections of the selected session's source checker.
use crate::builtins::common::{fs::path_to_string, shape::effective_rank};
use crate::call::BuiltinArguments;
use crate::console::{record_console_line, ConsoleStream};
use crate::context::{
    host_allocation::require_unbounded_workspace, AnalyzedSource, AnalyzerBody,
    AnalyzerConfiguration, AnalyzerLineExtent, AnalyzerLocation, AnalyzerPathMode, RuntimeContext,
};
use crate::execution::{
    construct_struct_array_from_values_in_context,
    construct_struct_from_fields_in_optional_context, RootedValue, RootedValueSequence,
};
use crate::{build_runtime_error, BuiltinResult, GpuGatherRetry, RuntimeError};
use runmat_value::{CellArray, CharArray, SharedShape, Tensor, Value, ValueSequence};
use std::fmt::Write;

const NAME: &str = "checkcode";

fn invalid(message: impl std::fmt::Display) -> RuntimeError {
    build_runtime_error(format!("{NAME}: {message}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:CodeAnalyzer:InvalidInput")
        .with_gpu_gather_retry(GpuGatherRetry::Never)
        .build()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Struct,
    Text,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Complexity {
    McCabe,
    Modified,
}

#[derive(Default)]
struct Request {
    filenames: Vec<String>,
    from_cell: bool,
    include_ids: bool,
    bypass_directives: bool,
    path_mode: AnalyzerPathMode,
    format: Option<Format>,
    complexity: Option<Complexity>,
    configuration: Option<AnalyzerConfiguration>,
}

fn text_scalar(value: &Value) -> BuiltinResult<String> {
    match value {
        Value::CharArray(chars)
            if (chars.rows == 1 || chars.cols == 1) && effective_rank(&chars.shape) == 2 =>
        {
            crate::builtins::io::utf16::decode_utf16_with_error(chars.data(), || {
                invalid("filenames and flags must be valid text")
            })
        }
        Value::String(value) => value
            .text_ref()
            .map(|text| text.as_str().to_owned())
            .ok_or_else(|| invalid("a filename or flag cannot be missing")),
        _ => Err(invalid("expected a filename or option written as text")),
    }
}

fn parse<'a>(args: impl IntoIterator<Item = &'a Value>) -> BuiltinResult<Request> {
    let mut request = Request::default();
    for arg in args {
        match arg {
            Value::Cell(items) => {
                if request.from_cell || !request.filenames.is_empty() {
                    return Err(invalid("supply either a cell array or separate filenames"));
                }
                request.from_cell = true;
                for item in items.data() {
                    if !matches!(item, Value::CharArray(_)) {
                        return Err(invalid(
                            "each filename in a cell must be a character vector",
                        ));
                    }
                    request.filenames.push(text_scalar(item)?);
                }
            }
            Value::StringArray(items) if items.data().len() != 1 => {
                if request.from_cell {
                    return Err(invalid("supply either a cell array or separate filenames"));
                }
                for item in items.data() {
                    let text = item
                        .text_ref()
                        .ok_or_else(|| invalid("a filename cannot be missing"))?;
                    request.filenames.push(text.as_str().to_owned());
                }
            }
            _ => {
                let text = match arg {
                    Value::StringArray(items) => items.data()[0]
                        .text_ref()
                        .map(|text| text.as_str().to_owned())
                        .ok_or_else(|| invalid("a filename or flag cannot be missing"))?,
                    _ => text_scalar(arg)?,
                };
                match text.as_str() {
                    "-id" => request.include_ids = true,
                    "-notok" => request.bypass_directives = true,
                    "-fullpath" => request.path_mode = AnalyzerPathMode::Absolute,
                    "-struct" => request.format = Some(Format::Struct),
                    "-string" => request.format = Some(Format::Text),
                    "-cyc" => request.complexity = Some(Complexity::McCabe),
                    "-modcyc" => request.complexity = Some(Complexity::Modified),
                    flag if flag.starts_with("-config=") => {
                        let settings = &flag["-config=".len()..];
                        if settings.is_empty()
                            || settings.contains('\0')
                            || request.configuration.is_some()
                        {
                            return Err(invalid("supply one nonempty analyzer settings filename or '-config=factory'"));
                        }
                        request.configuration = Some(if settings == "factory" {
                            AnalyzerConfiguration::Factory
                        } else {
                            AnalyzerConfiguration::File(settings.into())
                        });
                    }
                    flag if flag.starts_with('-') => {
                        return Err(invalid(format_args!("unknown option '{flag}'")));
                    }
                    _ if request.from_cell => {
                        return Err(invalid("supply either a cell array or separate filenames"));
                    }
                    _ => request.filenames.push(text),
                }
            }
        }
    }
    if request.filenames.is_empty() {
        return Err(invalid("supply at least one MATLAB source filename"));
    }
    Ok(request)
}

async fn checked_files(
    runtime: &RuntimeContext,
    request: &Request,
) -> BuiltinResult<Vec<AnalyzedSource>> {
    let configuration = request.configuration.clone().unwrap_or_default();
    let explicit = matches!(configuration, AnalyzerConfiguration::File(_));
    let check = |configuration| {
        runtime.analyze_m_files_with_configuration(
            NAME,
            &request.filenames,
            request.path_mode,
            configuration,
        )
    };
    match check(configuration).await {
        Err(error)
            if explicit
                && error.identifier.as_deref() == Some("RunMat:CodeAnalyzer:Configuration") =>
        {
            {
                let _scope = runtime.enter();
                let message = format!("{} Using factory analyzer rules.", error.message);
                crate::warnings::emit(crate::warnings::WarningRequest {
                    builtin: NAME,
                    identifier: "RunMat:CodeAnalyzer:ConfigurationFallback",
                    message: &message,
                    show_identifier: true,
                })?;
            }
            check(AnalyzerConfiguration::Factory).await
        }
        result => result,
    }
}

struct Message<'a> {
    id: &'a str,
    text: std::borrow::Cow<'a, str>,
    location: Option<AnalyzerLocation>,
    multiline: &'a [AnalyzerLineExtent],
    fixable: bool,
}

fn displayed_columns(at: AnalyzerLocation) -> (usize, usize) {
    // The source checker reports half-open spans. `column` uses inclusive
    // positions, and a point or multiline span is anchored at its start.
    let end = if at.start_line == at.end_line {
        at.inclusive_end_column()
    } else {
        at.start_column
    };
    (at.start_column, end)
}

fn messages<'a>(file: &'a AnalyzedSource, request: &Request) -> Vec<Message<'a>> {
    let mut output = Vec::new();
    if let Some(mode) = request.complexity {
        for metric in &file.complexity {
            let target = match &metric.body {
                AnalyzerBody::Script => path_to_string(&file.path),
                AnalyzerBody::Function(name) => name.clone(),
                AnalyzerBody::Anonymous => "anonymous function".into(),
            };
            let (kind, value) = match mode {
                Complexity::McCabe => ("McCabe", metric.mccabe),
                Complexity::Modified => ("modified", metric.modified),
            };
            output.push(Message {
                id: "RunMat:CodeAnalyzer:Complexity",
                text: format!("The {kind} cyclomatic complexity of '{target}' is {value}.").into(),
                location: Some(AnalyzerLocation {
                    start_line: metric.line,
                    start_column: metric.column,
                    end_line: metric.line,
                    end_column: metric.column,
                }),
                multiline: &[],
                fixable: false,
            });
        }
    }
    output.extend(
        file.diagnostics
            .iter()
            .filter(|&item| request.bypass_directives || item.suppression.is_none())
            .map(|item| Message {
                id: &item.code,
                text: match &item.source {
                    Some(source) if *source != file.path => {
                        format!("{}: {}", path_to_string(source), item.message).into()
                    }
                    _ => item.message.as_str().into(),
                },
                location: item.location,
                multiline: &item.multiline,
                fixable: item.replacement.is_some(),
            }),
    );
    output
}

fn text_report(files: &[AnalyzedSource], request: &Request) -> String {
    let mut text = String::new();
    for file in files {
        if request.from_cell || files.len() > 1 {
            let _ = writeln!(text, "========== {} ==========", path_to_string(&file.path));
        }
        for message in messages(file, request) {
            // A message over several lines has one occurrence per line, as
            // its struct `line` vector and `column` rows do; the text form
            // lists each occurrence, joined by " and ".
            if !message.multiline.is_empty() {
                for (index, extent) in message.multiline.iter().enumerate() {
                    if index > 0 {
                        text.push_str(" and ");
                    }
                    write_location(
                        &mut text,
                        extent.line,
                        extent.first_column,
                        extent.last_column,
                    );
                }
                text.push_str(": ");
            } else if let Some(at) = message.location {
                let (start, end) = displayed_columns(at);
                write_location(&mut text, at.start_line, start, end);
                text.push_str(": ");
            }
            if request.include_ids {
                let _ = write!(text, "{}: ", message.id);
            }
            // A message whose text has several lines (a configured
            // messageText can) keeps them together: continuation lines follow
            // the first line, one per line, with no location prefix.
            let mut lines = message.text.lines();
            let _ = writeln!(text, "{}", lines.next().unwrap_or(""));
            for line in lines {
                let _ = writeln!(text, "{line}");
            }
        }
    }
    text
}

fn write_location(text: &mut String, line: usize, start: usize, end: usize) {
    if start == end {
        let _ = write!(text, "L {line} (C {start})");
    } else {
        let _ = write!(text, "L {line} (C {start}-{end})");
    }
}

fn char_value(text: &str) -> Value {
    Value::CharArray(CharArray::new_row(text))
}

fn struct_report(
    runtime: &RuntimeContext,
    file: &AnalyzedSource,
    request: &Request,
) -> BuiltinResult<RootedValue> {
    let rows = messages(file, request);
    let n = rows.len();
    let mut ids = Vec::new();
    let mut texts = Vec::with_capacity(n);
    let mut fixes = Vec::with_capacity(n);
    let mut lines = Vec::with_capacity(n);
    let mut columns = Vec::with_capacity(n);
    for row in rows {
        if request.include_ids {
            ids.push(char_value(row.id));
        }
        texts.push(char_value(&row.text));
        fixes.push(Value::Num(f64::from(u8::from(row.fixable))));
        let point;
        let extents = if row.multiline.is_empty() {
            point = row.location.map(|at| {
                let (first_column, last_column) = displayed_columns(at);
                AnalyzerLineExtent {
                    line: at.start_line,
                    first_column,
                    last_column,
                }
            });
            point.as_slice()
        } else {
            row.multiline
        };
        let height = extents.len();
        lines.push(match extents {
            [] => Value::Tensor(Tensor::new(vec![], vec![0, 0]).map_err(invalid)?),
            [one] => Value::Num(one.line as f64),
            many => Value::Tensor(
                Tensor::new(
                    many.iter().map(|extent| extent.line as f64).collect(),
                    vec![height, 1],
                )
                .map_err(invalid)?,
            ),
        });
        let cols = extents
            .iter()
            .map(|extent| extent.first_column as f64)
            .chain(extents.iter().map(|extent| extent.last_column as f64))
            .collect();
        columns.push(Value::Tensor(
            Tensor::new(cols, vec![height, 2]).map_err(invalid)?,
        ));
    }
    let fields = [
        ("id", ids.as_slice()),
        ("message", texts.as_slice()),
        ("fix", fixes.as_slice()),
        ("line", lines.as_slice()),
        ("column", columns.as_slice()),
    ];
    let fields = &fields[usize::from(!request.include_ids)..];
    if n == 1 {
        // A single diagnostic uses the canonical scalar struct owner.
        return construct_struct_from_fields_in_optional_context(
            Some(runtime),
            fields.iter().map(|(name, column)| (*name, &column[0])),
        );
    }
    construct_struct_array_from_values_in_context(
        runtime,
        fields.iter().copied(),
        &SharedShape::new_unmanaged(vec![n, 1]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        AnalyzerDiagnostic, AnalyzerSeverity, AnalyzerSuppression, AnalyzerSuppressionScope,
    };

    #[test]
    fn checkcode_keeps_file_order_and_only_shows_directives_when_requested() {
        let source = || {
            let path = std::path::PathBuf::from("/project/sample.m");
            AnalyzedSource {
                path: path.clone(),
                source_revision: runmat_execution::Digest::sha256(b""),
                provider_identity: None,
                diagnostics: vec![AnalyzerDiagnostic {
                    code: "RM-TEST".into(),
                    message: "Sample notice.".into(),
                    severity: AnalyzerSeverity::Warning,
                    source: Some(path),
                    location: Some(AnalyzerLocation {
                        start_line: 3,
                        end_line: 3,
                        start_column: 4,
                        end_column: 9,
                    }),
                    multiline: vec![],
                    replacement: None,
                    suppression: Some(AnalyzerSuppression {
                        directive_line: 3,
                        scope: AnalyzerSuppressionScope::Line,
                    }),
                }],
                complexity: vec![],
            }
        };
        let names = column_cell(vec![char_value("/project/sample.m")]).unwrap();
        let options = [char_value("-id"), names.clone(), char_value("-fullpath")];
        let request = parse(&options).unwrap();
        assert_eq!(request.filenames, ["/project/sample.m"]);
        assert_eq!(request.path_mode, AnalyzerPathMode::Absolute);
        assert_eq!(
            text_report(&[source()], &request),
            "========== /project/sample.m ==========\n"
        );
        assert!(parse(&[names, char_value("other.m")]).is_err());
        let request = parse(&[
            char_value("sample.m"),
            char_value("-notok"),
            char_value("-id"),
        ])
        .unwrap();
        assert_eq!(
            text_report(&[source()], &request),
            "L 3 (C 4-8): RM-TEST: Sample notice.\n"
        );
        let runtime = RuntimeContext::new(std::rc::Rc::new(
            crate::execution::RuntimeExecutionService::new(),
        ));
        let mut report = source();
        let one = struct_report(&runtime, &report, &request).unwrap();
        let Value::Struct(one) = one.value() else {
            panic!("one diagnostic must be a scalar structure");
        };
        assert_eq!(one.fields.get("id"), Some(&char_value("RM-TEST")));
        assert_eq!(one.fields.get("line"), Some(&Value::Num(3.)));
        report.diagnostics[0].location = Some(AnalyzerLocation {
            start_line: 3,
            start_column: 4,
            end_line: 5,
            end_column: 3,
        });
        report.diagnostics[0].multiline = vec![
            AnalyzerLineExtent {
                line: 3,
                first_column: 4,
                last_column: 9,
            },
            AnalyzerLineExtent {
                line: 4,
                first_column: 1,
                last_column: 8,
            },
            AnalyzerLineExtent {
                line: 5,
                first_column: 1,
                last_column: 2,
            },
        ];
        let multi = struct_report(&runtime, &report, &request).unwrap();
        let Value::Struct(multi) = multi.value() else {
            panic!("one diagnostic must remain one structure");
        };
        assert!(
            matches!(multi.fields.get("line"), Some(Value::Tensor(lines))
            if lines.shape() == [3, 1] && lines.as_f64_slice() == Some(&[3., 4., 5.]))
        );
        assert!(
            matches!(multi.fields.get("column"), Some(Value::Tensor(columns))
            if columns.shape() == [3, 2]
                && columns.as_f64_slice() == Some(&[4., 1., 1., 9., 8., 2.]))
        );
        assert_eq!(
            text_report(std::slice::from_ref(&report), &request),
            "L 3 (C 4-9) and L 4 (C 1-8) and L 5 (C 1-2): RM-TEST: Sample notice.\n"
        );
        report.diagnostics.extend(source().diagnostics);
        let two = struct_report(&runtime, &report, &request).unwrap();
        assert!(matches!(two.value(), Value::StructArray(value) if value.shape() == [2, 1]));
        let visible_only = parse(&[char_value("sample.m"), char_value("-id")]).unwrap();
        let empty = struct_report(&runtime, &report, &visible_only).unwrap();
        assert!(matches!(empty.value(), Value::StructArray(value) if value.shape() == [0, 1]));
    }
}

fn column_cell(values: Vec<Value>) -> BuiltinResult<Value> {
    let rows = values.len();
    CellArray::new(values, rows, 1)
        .map(Value::Cell)
        .map_err(invalid)
}

#[runmat_macros::runtime_builtin(
    name = "checkcode",
    binding_variant = "default",
    context = true,
    requested_outputs = true,
    output_sequence = true,
    builtin_path = "crate::builtins::diagnostics::checkcode"
)]
pub async fn checkcode_builtin(
    runtime: Option<RuntimeContext>,
    requested_outputs: Option<usize>,
    args: BuiltinArguments,
) -> BuiltinResult<RootedValueSequence> {
    let count = requested_outputs.unwrap_or(1);
    if count > 2 {
        return Err(invalid("expected at most two outputs"));
    }
    let runtime =
        runtime.ok_or_else(|| invalid("source analysis requires an active Runtime session"))?;
    require_unbounded_workspace(
        Some(&runtime),
        NAME,
        "source analysis has no finite workspace bound",
    )?;
    let request = parse(args.iter())?;
    let files = checked_files(&runtime, &request).await?;
    if files.len() != request.filenames.len() {
        return Err(invalid(
            "source analyzer returned a different number of files",
        ));
    }
    if count == 0 {
        let _guard = runtime.enter();
        let text = text_report(&files, &request);
        if !text.is_empty() {
            record_console_line(ConsoleStream::Stdout, text)?;
        }
        return Ok(RootedValueSequence::empty());
    }
    let mut roots = Vec::new();
    let first = if request.format == Some(Format::Text) {
        char_value(&text_report(&files, &request))
    } else {
        for file in &files {
            roots.push(struct_report(&runtime, file, &request)?);
        }
        if request.from_cell || roots.len() != 1 {
            column_cell(roots.iter().map(|root| root.value().clone()).collect())?
        } else {
            roots[0].value().clone()
        }
    };
    let sequence = if count == 2 {
        let paths = column_cell(
            files
                .iter()
                .map(|file| char_value(&path_to_string(&file.path)))
                .collect(),
        )?;
        ValueSequence::comma_separated(vec![first, paths])
    } else {
        ValueSequence::single(first)
    }
    .map_err(invalid)?;
    RootedValueSequence::in_context(sequence, &runtime)
}
