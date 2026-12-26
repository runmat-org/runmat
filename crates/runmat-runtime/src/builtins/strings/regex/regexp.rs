//! MATLAB-compatible `regexp` builtin for RunMat.

use std::{borrow::Cow, collections::HashMap};

use fancy_regex::RegexBuilder;
#[cfg(test)]
use runmat_builtins::REGEXP_DESCRIPTOR;
use runmat_builtins::{
    project_regex_options, EmptyMatchPolicy, RegexOptionError, RegexOptions,
    RegexOutput as OutputSpec, RegexParseMode,
};
use runmat_macros::runtime_builtin;
use runmat_value::{CharArray, SharedShape, StringArray, Tensor, Value};

use crate::builtins::common::spec::{
    BroadcastSemantics, BuiltinGpuSpec, ConstantStrategy, GpuOpKind, ReductionNaN, ResidencyPolicy,
};
use crate::builtins::common::tensor;
use crate::builtins::strings::common::contains_numeric_or_resident_text_input;
use crate::{
    build_runtime_error, gather_if_needed_async, make_cell, make_cell_with_shape, BuiltinResult,
    RuntimeError,
};

#[runmat_macros::register_gpu_spec(builtin_path = "crate::builtins::strings::regex::regexp")]
pub const GPU_SPEC: BuiltinGpuSpec = BuiltinGpuSpec {
    name: "regexp",
    op_kind: GpuOpKind::Custom("regex"),
    supported_precisions: &[],
    broadcast: BroadcastSemantics::None,
    provider_hooks: &[],
    constant_strategy: ConstantStrategy::InlineLiteral,
    residency: ResidencyPolicy::NewHandle,
    nan_mode: ReductionNaN::Include,
    two_pass_threshold: None,
    workgroup_size: None,
    accepts_nan_mode: false,
    notes: "The runtime rejects numeric and resident text roles before provider access; matching remains on the host.",
};

const BUILTIN_NAME: &str = "regexp";

fn runtime_error_for(builtin: &'static str, message: impl Into<String>) -> RuntimeError {
    build_runtime_error(message).with_builtin(builtin).build()
}

fn decode_error_for(builtin: &'static str, source: runmat_value::Utf16DecodeError) -> RuntimeError {
    build_runtime_error(format!("{builtin}: malformed UTF-16 character input"))
        .with_builtin(builtin)
        .with_source(source)
        .build()
}

fn with_builtin_context(builtin: &'static str, mut err: RuntimeError) -> RuntimeError {
    if err.context.builtin.is_none() {
        err.context = err.context.with_builtin(builtin);
    }
    err
}

/// Evaluate a regular expression and return an evaluation handle that can produce MATLAB-compatible outputs.
pub async fn evaluate(
    subject: Value,
    pattern: Value,
    rest: &[Value],
) -> BuiltinResult<RegexpEvaluation> {
    evaluate_with(BUILTIN_NAME, subject, pattern, rest).await
}

/// Evaluate a regular expression using the specified builtin name for error context.
pub async fn evaluate_with(
    builtin: &'static str,
    subject: Value,
    pattern: Value,
    rest: &[Value],
) -> BuiltinResult<RegexpEvaluation> {
    evaluate_with_default(
        builtin,
        subject,
        pattern,
        crate::call::FunctionArgumentView::from_slice(rest),
        false,
    )
    .await
}

pub(crate) async fn evaluate_with_default(
    builtin: &'static str,
    subject: Value,
    pattern: Value,
    rest: crate::call::FunctionArgumentView<'_>,
    case_insensitive_by_default: bool,
) -> BuiltinResult<RegexpEvaluation> {
    if contains_numeric_or_resident_text_input(&subject)
        || contains_numeric_or_resident_text_input(&pattern)
        || rest.iter().any(contains_numeric_or_resident_text_input)
    {
        return Err(runtime_error_for(
            builtin,
            format!("{builtin}: inputs and options must be host text values"),
        ));
    }
    let subject = gather_if_needed_async(&subject)
        .await
        .map_err(|err| with_builtin_context(builtin, err))?;
    let pattern = gather_if_needed_async(&pattern)
        .await
        .map_err(|err| with_builtin_context(builtin, err))?;
    let options = parse_options(builtin, rest, case_insensitive_by_default)?;
    RegexpEvaluation::new(builtin, subject, pattern, options).await
}

#[runtime_builtin(
    name = "regexp",
    binding_variant = "default",
    builtin_path = "crate::builtins::strings::regex::regexp"
)]
async fn regexp_builtin(
    subject: Value,
    pattern: Value,
    rest: crate::call::BuiltinArguments,
) -> crate::BuiltinResult<Value> {
    let evaluation =
        evaluate_with_default(BUILTIN_NAME, subject, pattern, rest.view(), false).await?;
    evaluation.into_result()
}

impl RegexpEvaluation {
    pub(super) fn into_result(self) -> BuiltinResult<Value> {
        let builtin = self.builtin;
        if let Some(count) = crate::output_count::current_output_count() {
            let specs = self.options.outputs_for_multi();
            let selected = specs.get(..count).ok_or_else(|| {
                runtime_error_for(builtin, format!("{builtin}: too many output arguments"))
            })?;
            return Ok(Value::output_list(self.values_for_specs(selected)?));
        }
        let mut outputs = self.outputs_for_single()?;
        if outputs.is_empty() {
            return Ok(Value::Num(0.0));
        }
        if outputs.len() == 1 {
            Ok(outputs.remove(0))
        } else {
            let len = outputs.len();
            make_cell(outputs, 1, len)
                .map_err(|err| runtime_error_for(builtin, format!("{builtin}: {err}")))
        }
    }
}

type RegexpOptions = RegexOptions;

fn parse_options(
    builtin: &'static str,
    rest: crate::call::FunctionArgumentView<'_>,
    case_insensitive_by_default: bool,
) -> BuiltinResult<RegexpOptions> {
    let mut decode_failure = None;
    let projected = project_regex_options(
        rest.len(),
        |index| match value_to_option_text(&rest[index], builtin) {
            Ok(text) => text,
            Err(error) => {
                decode_failure = Some(error);
                None
            }
        },
        RegexParseMode::Runtime,
    );
    // The grammar deliberately does not request ignored warning operands.
    // Preserve their non-observation while carrying a requested decode error.
    if let Some(error) = decode_failure {
        return Err(error);
    }
    let mut options = projected
        .map_err(|error| match error {
            RegexOptionError::NonText(index) => runtime_error_for(
                builtin,
                format!("{builtin}: expected option string, got {:?}", rest[index]),
            ),
            RegexOptionError::Unknown { name, .. } => {
                runtime_error_for(builtin, format!("{builtin}: unrecognised option '{name}'"))
            }
        })?
        .options;
    if case_insensitive_by_default {
        options.apply_regexpi_default();
    }
    Ok(options)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputKind {
    CharScalar,
    StringScalar,
    CharMatrix { rows: usize, cols: usize },
    StringArray { rows: usize, cols: usize },
    CellArray { rows: usize, cols: usize },
}

#[derive(Debug, Clone)]
struct SubjectCollection {
    entries: Vec<runmat_value::StringElement>,
    rows: usize,
    cols: usize,
    /// The original shape owner, including every page. Scalar/char inputs use
    /// their historical two-dimensional result shape instead.
    shape: Option<SharedShape>,
    kind: InputKind,
    force_cell_output: bool,
}

impl SubjectCollection {
    fn is_scalar_text(&self) -> bool {
        match self.kind {
            InputKind::CharScalar | InputKind::StringScalar => !self.force_cell_output,
            _ => false,
        }
    }
}

async fn collect_subjects(
    builtin: &'static str,
    value: Value,
    force_cell_output: bool,
) -> BuiltinResult<SubjectCollection> {
    match value {
        Value::String(s) => Ok(SubjectCollection {
            entries: vec![s],
            rows: 1,
            cols: 1,
            shape: None,
            kind: InputKind::StringScalar,
            force_cell_output,
        }),
        Value::CharArray(array) => collect_char_array(builtin, array, force_cell_output),
        Value::StringArray(array) => collect_string_array(builtin, array, force_cell_output),
        Value::Cell(cell) => collect_cell_array(builtin, cell, force_cell_output).await,
        other => Err(runtime_error_for(
            builtin,
            format!(
                "{builtin}: expected char vector, string, string array, or cell array of char vectors, got {__vt_other}", __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn collect_char_array(
    builtin: &'static str,
    array: CharArray,
    force_cell_output: bool,
) -> BuiltinResult<SubjectCollection> {
    // The empty character literal is one text subject, even though its
    // storage has shape 0-by-0. Preserve zero rows for a 0-by-N matrix.
    if array.rows == 0 && array.cols != 0 {
        return Ok(SubjectCollection {
            entries: Vec::new(),
            rows: 0,
            cols: 0,
            shape: None,
            kind: InputKind::CharMatrix {
                rows: 0,
                cols: array.cols,
            },
            force_cell_output: true,
        });
    }
    if array.rows <= 1 {
        let text = runmat_value::decode_utf16_code_units(array.data())
            .map_err(|source| decode_error_for(builtin, source))?;
        return Ok(SubjectCollection {
            entries: vec![runmat_value::StringElement::text(text)],
            rows: 1,
            cols: 1,
            shape: None,
            kind: InputKind::CharScalar,
            force_cell_output,
        });
    }
    let mut entries = Vec::with_capacity(array.rows);
    for r in 0..array.rows {
        let start = r * array.cols;
        let line = runmat_value::decode_utf16_code_units(&array.data()[start..start + array.cols])
            .map_err(|source| decode_error_for(builtin, source))?;
        entries.push(runmat_value::StringElement::text(line));
    }
    Ok(SubjectCollection {
        entries,
        rows: array.rows,
        cols: 1,
        shape: None,
        kind: InputKind::CharMatrix {
            rows: array.rows,
            cols: array.cols,
        },
        force_cell_output: true,
    })
}

fn collect_string_array(
    builtin: &'static str,
    array: StringArray,
    force_cell_output: bool,
) -> BuiltinResult<SubjectCollection> {
    array
        .validate_layout()
        .map_err(|cause| runtime_error_for(builtin, format!("{builtin}: {cause}")))?;
    let rows = array.rows();
    let cols = array.cols();
    let (data, shape, _, _) = array.into_parts();
    let total = data.len();
    if total == 1 && (shape.is_empty() || (rows == 1 && cols == 1)) {
        return Ok(SubjectCollection {
            entries: vec![data[0].clone()],
            rows: 1,
            cols: 1,
            shape: None,
            kind: InputKind::StringScalar,
            force_cell_output,
        });
    }
    let entries = match data.try_into_owned() {
        Ok(values) => values.into_iter().collect(),
        Err(shared) => shared.iter().cloned().collect(),
    };
    Ok(SubjectCollection {
        entries,
        rows,
        cols,
        shape: Some(shape),
        kind: InputKind::StringArray { rows, cols },
        force_cell_output: true,
    })
}

async fn collect_cell_array(
    builtin: &'static str,
    cell: runmat_value::CellArray,
    _force_cell_output: bool,
) -> BuiltinResult<SubjectCollection> {
    cell.validate_layout()
        .map_err(|cause| runtime_error_for(builtin, format!("{builtin}: {cause}")))?;
    let shape = cell.shape.clone();
    let mut entries = Vec::with_capacity(cell.data().len());
    for ptr in cell.data() {
        let value = gather_if_needed_async(ptr)
            .await
            .map_err(|err| with_builtin_context(builtin, err))?;
        let text = extract_string(&value, builtin)?.ok_or_else(|| {
            runtime_error_for(
                builtin,
                format!(
                    "{builtin}: cell array elements must be character vectors or string scalars, got {__vt_value}", __vt_value = crate::value_text!(value)
                ),
            )
        })?;
        entries.push(text);
    }
    Ok(SubjectCollection {
        entries,
        rows: cell.rows,
        cols: cell.cols,
        shape: Some(shape),
        kind: InputKind::CellArray {
            rows: cell.rows,
            cols: cell.cols,
        },
        force_cell_output: true,
    })
}

fn extract_string(
    value: &Value,
    builtin: &'static str,
) -> BuiltinResult<Option<runmat_value::StringElement>> {
    Ok(match value {
        Value::String(s) => Some(s.clone()),
        Value::StringArray(sa) if sa.data().len() == 1 => Some(sa.data()[0].clone()),
        Value::CharArray(ca) if ca.rows == 1 || (ca.rows == 0 && ca.cols == 0) => {
            Some(runmat_value::StringElement::text(
                runmat_value::decode_utf16_code_units(ca.data())
                    .map_err(|source| decode_error_for(builtin, source))?,
            ))
        }
        _ => None,
    })
}

fn value_to_option_text<'a>(
    value: &'a Value,
    builtin: &'static str,
) -> BuiltinResult<Option<Cow<'a, str>>> {
    Ok(match value {
        Value::String(s) => s.as_str().map(Cow::Borrowed),
        Value::StringArray(sa) if sa.data().len() == 1 => sa.data()[0].as_str().map(Cow::Borrowed),
        Value::CharArray(ca) if ca.rows == 1 => Some(Cow::Owned(
            runmat_value::decode_utf16_code_units(ca.data())
                .map_err(|source| decode_error_for(builtin, source))?,
        )),
        _ => None,
    })
}

#[derive(Clone)]
struct TokenComponent {
    text: Option<String>,
    start: Option<f64>,
    end: Option<f64>,
}

#[derive(Clone)]
struct MatchComponents {
    start: f64,
    end: f64,
    matched: String,
    tokens: Vec<TokenComponent>,
    named: HashMap<String, String>,
}

#[derive(Clone)]
struct SubjectMatchData {
    matches: Vec<MatchComponents>,
    splits: Option<Vec<String>>,
}

pub struct RegexpEvaluation {
    builtin: &'static str,
    subjects: SubjectCollection,
    options: RegexpOptions,
    named_groups: Vec<String>,
    data: Vec<SubjectMatchData>,
}

impl RegexpEvaluation {
    async fn new(
        builtin: &'static str,
        subject: Value,
        pattern: Value,
        options: RegexpOptions,
    ) -> BuiltinResult<Self> {
        let subjects = collect_subjects(builtin, subject, options.force_cell_output).await?;
        let pattern_str = extract_string(&pattern, builtin)?.ok_or_else(|| {
            runtime_error_for(
                builtin,
                format!("{builtin}: expected char vector or string pattern, got {pattern:?}"),
            )
        })?;
        let pattern_str = pattern_str.as_str().ok_or_else(|| {
            runtime_error_for(builtin, format!("{builtin}: pattern must not be missing"))
        })?;
        let mut builder = RegexBuilder::new(pattern_str);
        if options.case_insensitive {
            builder.case_insensitive(true);
        }
        if options.multi_line {
            builder.multi_line(true);
        }
        builder.dot_matches_new_line(options.dot_all);
        let regex = builder
            .build()
            .map_err(|e| runtime_error_for(builtin, format!("{builtin}: {e}")))?;
        let mut named_groups = Vec::new();
        for name in regex.capture_names().flatten() {
            if !name.is_empty() {
                named_groups.push(name.to_string());
            }
        }
        let compute_splits = options.outputs.is_empty()
            || options
                .outputs
                .iter()
                .any(|spec| matches!(spec, OutputSpec::Split));
        let mut data = Vec::with_capacity(subjects.entries.len());
        for text in &subjects.entries {
            let subject_data = match text.as_str() {
                Some(text) => {
                    evaluate_subject(text, &regex, &named_groups, &options, compute_splits)
                        .map_err(|err| runtime_error_for(builtin, format!("{builtin}: {err}")))?
                }
                None => SubjectMatchData {
                    matches: Vec::new(),
                    splits: compute_splits.then(Vec::new),
                },
            };
            data.push(subject_data);
        }
        Ok(Self {
            builtin,
            subjects,
            options,
            named_groups,
            data,
        })
    }

    fn make_cell_value(
        &self,
        values: Vec<Value>,
        rows: usize,
        cols: usize,
    ) -> BuiltinResult<Value> {
        let builtin = self.builtin;
        make_cell(values, rows, cols)
            .map_err(|err| runtime_error_for(builtin, format!("{builtin}: {err}")))
    }

    fn make_cell_value_with_shape(
        &self,
        values: Vec<Value>,
        shape: Vec<usize>,
    ) -> BuiltinResult<Value> {
        let builtin = self.builtin;
        make_cell_with_shape(values, shape)
            .map_err(|err| runtime_error_for(builtin, format!("{builtin}: {err}")))
    }

    pub fn outputs_for_single(&self) -> BuiltinResult<Vec<Value>> {
        let specs = self.options.outputs_for_single();
        self.values_for_specs(&specs)
    }

    #[cfg(test)]
    pub fn outputs_for_multi(&self) -> BuiltinResult<Vec<Value>> {
        let specs = self.options.outputs_for_multi();
        self.values_for_specs(&specs)
    }

    fn values_for_specs(&self, specs: &[OutputSpec]) -> BuiltinResult<Vec<Value>> {
        let mut results = Vec::with_capacity(specs.len());
        for spec in specs {
            let value = match spec {
                OutputSpec::Start => self.start_value()?,
                OutputSpec::End => self.end_value()?,
                OutputSpec::Match => self.match_value()?,
                OutputSpec::Tokens => self.tokens_value()?,
                OutputSpec::TokenExtents => self.token_extents_value()?,
                OutputSpec::Names => self.names_value()?,
                OutputSpec::Split => self.split_value()?,
            };
            results.push(value);
        }
        Ok(results)
    }

    fn start_value(&self) -> BuiltinResult<Value> {
        if self.subjects.is_scalar_text() {
            let starts = &self.data[0].matches;
            let nums: Vec<f64> = starts.iter().map(|m| m.start).collect();
            vector_to_value(self.builtin, &nums)
        } else {
            self.collect_cells(|data| {
                let nums: Vec<f64> = data.matches.iter().map(|m| m.start).collect();
                vector_to_value(self.builtin, &nums)
            })
        }
    }

    fn end_value(&self) -> BuiltinResult<Value> {
        if self.subjects.is_scalar_text() {
            let ends = &self.data[0].matches;
            let nums: Vec<f64> = ends.iter().map(|m| m.end).collect();
            vector_to_value(self.builtin, &nums)
        } else {
            self.collect_cells(|data| {
                let nums: Vec<f64> = data.matches.iter().map(|m| m.end).collect();
                vector_to_value(self.builtin, &nums)
            })
        }
    }

    fn per_subject(
        &self,
        build: impl FnMut(&SubjectMatchData) -> BuiltinResult<Value>,
    ) -> BuiltinResult<Value> {
        let mut build = build;
        if self.subjects.is_scalar_text() {
            build(&self.data[0])
        } else {
            self.collect_cells(build)
        }
    }

    fn string_subject(&self) -> bool {
        matches!(
            self.subjects.kind,
            InputKind::StringScalar | InputKind::StringArray { .. }
        )
    }

    fn text_row(&self, parts: Vec<String>) -> BuiltinResult<Value> {
        let count = parts.len();
        if self.string_subject() {
            StringArray::new(parts, vec![1, count])
                .map(Value::StringArray)
                .map_err(|e| runtime_error_for(self.builtin, e))
        } else {
            self.make_cell_value(
                parts
                    .into_iter()
                    .map(|part| Value::CharArray(CharArray::new_row(&part)))
                    .collect(),
                1,
                count,
            )
        }
    }

    fn match_value(&self) -> BuiltinResult<Value> {
        self.per_subject(|data| {
            if self.options.once {
                let text = data
                    .matches
                    .first()
                    .map(|m| m.matched.as_str())
                    .unwrap_or_default();
                if self.string_subject() {
                    return Ok(Value::string(text));
                }
                if text.is_empty() {
                    return CharArray::from_code_units(Vec::new(), 0, 0)
                        .map(Value::CharArray)
                        .map_err(|e| runtime_error_for(self.builtin, e));
                }
                return Ok(Value::CharArray(CharArray::new_row(text)));
            }
            self.text_row(data.matches.iter().map(|m| m.matched.clone()).collect())
        })
    }

    fn tokens_value(&self) -> BuiltinResult<Value> {
        self.per_subject(|data| {
            let tokens = |m: &MatchComponents| {
                self.text_row(
                    m.tokens
                        .iter()
                        .map(|t| t.text.clone().unwrap_or_default())
                        .collect(),
                )
            };
            if self.options.once {
                return match data.matches.first() {
                    Some(m) => tokens(m),
                    None => self.text_row(Vec::new()),
                };
            }
            let rows = data
                .matches
                .iter()
                .map(tokens)
                .collect::<BuiltinResult<Vec<_>>>()?;
            self.make_cell_value(rows, 1, data.matches.len())
        })
    }

    fn token_extents_value(&self) -> BuiltinResult<Value> {
        if self.subjects.is_scalar_text() {
            let data = &self.data[0];
            if self.options.once {
                if let Some(first) = data.matches.first() {
                    return token_extents_matrix(self.builtin, &first.tokens);
                }
                return empty_token_extents(self.builtin);
            }
            let mut per_match = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                per_match.push(token_extents_matrix(self.builtin, &m.tokens)?);
            }
            return self.make_cell_value(per_match, 1, data.matches.len());
        }
        let once = self.options.once;
        self.collect_cells(|data| {
            if once {
                if let Some(first) = data.matches.first() {
                    return token_extents_matrix(self.builtin, &first.tokens);
                }
                return empty_token_extents(self.builtin);
            }
            let mut per_match = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                per_match.push(token_extents_matrix(self.builtin, &m.tokens)?);
            }
            self.make_cell_value(per_match, 1, data.matches.len())
        })
    }

    fn names_value(&self) -> BuiltinResult<Value> {
        self.per_subject(|data| {
            let mut rows = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                let mut st = runmat_value::UnboundedStructValueBuilder::new();
                for name in &self.named_groups {
                    let text = m.named.get(name).map(String::as_str).unwrap_or_default();
                    let value = if self.string_subject() {
                        Value::string(text)
                    } else {
                        Value::CharArray(CharArray::new_row(text))
                    };
                    st.insert(name.clone(), value);
                }
                rows.push(st.finish());
            }
            runmat_value::StructArray::normalize(
                self.named_groups.clone(),
                rows,
                vec![1, data.matches.len()],
            )
            .map_err(|e| runtime_error_for(self.builtin, e))
        })
    }

    fn split_value(&self) -> BuiltinResult<Value> {
        self.per_subject(|data| self.text_row(data.splits.clone().unwrap_or_default()))
    }

    fn collect_cells<F>(&self, mut build: F) -> BuiltinResult<Value>
    where
        F: FnMut(&SubjectMatchData) -> BuiltinResult<Value>,
    {
        let rows = self.subjects.rows;
        let cols = self.subjects.cols;
        let matrix_shape = [rows, cols];
        let shape = self
            .subjects
            .shape
            .as_ref()
            .map_or(matrix_shape.as_slice(), |shape| shape.as_slice());
        if self.data.len() != self.subjects.entries.len() {
            return Err(runtime_error_for(
                self.builtin,
                format!(
                    "{}: subject count does not match match results",
                    self.builtin
                ),
            ));
        }
        let mut values = Vec::with_capacity(self.data.len());
        if !self.data.is_empty() {
            let page_width = rows
                .checked_mul(cols)
                .filter(|width| *width > 0)
                .ok_or_else(|| {
                    runtime_error_for(
                        self.builtin,
                        format!("{}: invalid subject page shape", self.builtin),
                    )
                })?;
            if !self.data.len().is_multiple_of(page_width) {
                return Err(runtime_error_for(
                    self.builtin,
                    format!("{}: incomplete subject page", self.builtin),
                ));
            }
            for page in self.data.chunks_exact(page_width) {
                for row in 0..rows {
                    for col in 0..cols {
                        let idx = match self.subjects.kind {
                            InputKind::StringArray { .. } => col * rows + row,
                            _ => row * cols + col,
                        };
                        values.push(build(&page[idx])?);
                    }
                }
            }
        }
        self.make_cell_value_with_shape(values, shape.to_vec())
    }
}

fn evaluate_subject(
    text: &str,
    regex: &fancy_regex::Regex,
    named_groups: &[String],
    options: &RegexpOptions,
    compute_splits: bool,
) -> Result<SubjectMatchData, fancy_regex::Error> {
    let mut matches = Vec::new();
    let mut splits = if compute_splits {
        Some(Vec::new())
    } else {
        None
    };
    let mut last_split = 0usize;
    // A zero-width match can follow a nonempty match at the same end
    // position. Ask the pattern, then advance one scalar only for empty hits.
    let mut pos = 0;
    while pos <= text.len() {
        let Some(caps) = regex.captures_from_pos(text, pos)? else {
            break;
        };
        let mat = caps.get(0).expect("whole match");
        pos = mat.end();
        if mat.start() == pos {
            pos += text[pos..].chars().next().map_or(1, char::len_utf8);
        }
        if options.emptymatch == EmptyMatchPolicy::Remove && mat.start() == mat.end() {
            continue;
        }
        if let Some(split_segments) = splits.as_mut() {
            let segment = &text[last_split..mat.start()];
            split_segments.push(segment.to_string());
            last_split = mat.end();
        }
        let start = byte_to_char_index(text, mat.start()) as f64 + 1.0;
        let end = byte_to_char_index(text, mat.end()) as f64;
        let matched = mat.as_str().to_string();
        let mut tokens = Vec::new();
        for i in 1..caps.len() {
            let token = caps.get(i);
            let (text_opt, start_opt, end_opt) = if let Some(token_match) = token {
                let t_start = byte_to_char_index(text, token_match.start()) as f64 + 1.0;
                let t_end = byte_to_char_index(text, token_match.end()) as f64;
                (
                    Some(token_match.as_str().to_string()),
                    Some(t_start),
                    Some(t_end),
                )
            } else {
                (None, None, None)
            };
            tokens.push(TokenComponent {
                text: text_opt,
                start: start_opt,
                end: end_opt,
            });
        }
        let mut named = HashMap::new();
        for name in named_groups {
            if let Some(group) = caps.name(name) {
                named.insert(name.clone(), group.as_str().to_string());
            } else {
                named.insert(name.clone(), String::new());
            }
        }
        matches.push(MatchComponents {
            start,
            end,
            matched,
            tokens,
            named,
        });
        if options.once {
            break;
        }
    }
    if let Some(split_segments) = splits.as_mut() {
        let remainder = &text[last_split..];
        split_segments.push(remainder.to_string());
    }
    Ok(SubjectMatchData { matches, splits })
}

fn byte_to_char_index(text: &str, byte_index: usize) -> usize {
    text[..byte_index].encode_utf16().count()
}

fn vector_to_value(builtin: &'static str, values: &[f64]) -> BuiltinResult<Value> {
    let cols = values.len();
    let shape = vec![1, cols];
    let tensor = Tensor::new(values.to_vec(), shape)
        .map_err(|e| runtime_error_for(builtin, format!("{builtin}: {e}")))?;
    Ok(tensor::tensor_into_value(tensor))
}

fn token_extents_matrix(builtin: &'static str, tokens: &[TokenComponent]) -> BuiltinResult<Value> {
    let rows = tokens.len();
    let mut tensor_data = vec![0.0; rows * 2];
    for (row, token) in tokens.iter().enumerate() {
        tensor_data[row] = token.start.unwrap_or(f64::NAN);
        tensor_data[row + rows] = token.end.unwrap_or(f64::NAN);
    }
    let tensor = Tensor::new(tensor_data, vec![rows, 2])
        .map_err(|e| runtime_error_for(builtin, format!("{builtin}: {e}")))?;
    Ok(tensor::tensor_into_value(tensor))
}

fn empty_token_extents(builtin: &'static str) -> BuiltinResult<Value> {
    let tensor = Tensor::new(Vec::new(), vec![0, 2])
        .map_err(|e| runtime_error_for(builtin, format!("{builtin}: {e}")))?;
    Ok(tensor::tensor_into_value(tensor))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_descriptor_signatures_cover_core_forms() {
        let labels: Vec<&str> = REGEXP_DESCRIPTOR
            .signatures
            .iter()
            .map(|sig| sig.label)
            .collect();
        assert!(labels.contains(&"out = regexp(subject, pattern)"));
        assert!(labels.contains(&"out = regexp(subject, pattern, options...)"));
        assert!(labels.contains(
            &"[start,end_idx,token_extents,match,tokens,names,split] = regexp(subject, pattern, options...)"
        ));
    }

    fn evaluate(subject: Value, pattern: Value, rest: &[Value]) -> BuiltinResult<RegexpEvaluation> {
        futures::executor::block_on(super::evaluate(subject, pattern, rest))
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_basic_positions() {
        for (pattern, expected) in [
            (r"(?<=\$)\d+", vec![2., 6.]),
            (r"\d(?=,)", vec![3.]),
            (r"(?<!\$)\d", vec![3.]),
        ] {
            let result = evaluate(Value::string("$23,$4"), Value::string(pattern), &[]).unwrap();
            assert_eq!(
                result.data[0]
                    .matches
                    .iter()
                    .map(|m| m.start)
                    .collect::<Vec<_>>(),
                expected
            );
        }
        let eval = evaluate(
            Value::String("abracadabra".into()),
            Value::String("a".into()),
            &[],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Tensor(t) => {
                assert_eq!(t.materialize_f64(), vec![1.0, 4.0, 6.0, 8.0, 11.0]);
            }
            Value::Num(_) => panic!("expected tensor"),
            other => panic!("unexpected output {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_match_output() {
        let eval = evaluate(
            Value::String("abc123xyz".into()),
            Value::String(r"\d+".into()),
            &[Value::String("match".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs[0],
            Value::StringArray(StringArray::new(vec!["123".into()], vec![1, 1]).unwrap())
        );

        // Each page is column-major in the StringArray, but row-major in the
        // result Cell. The second page must not be truncated or interleaved.
        let pages = StringArray::new(
            vec!["hit", "miss", "hit", "miss", "miss", "hit", "miss", "hit"]
                .into_iter()
                .map(str::to_owned)
                .collect(),
            vec![2, 2, 2],
        )
        .unwrap();
        let eval = evaluate(
            Value::StringArray(pages),
            Value::String("hit".into()),
            &[Value::String("match".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        let Value::Cell(result) = &outputs[0] else {
            panic!("expected page-preserving Cell result");
        };
        assert_eq!(result.shape(), &[2, 2, 2]);
        let counts: Vec<_> = result
            .data()
            .iter()
            .map(|value| match value {
                Value::StringArray(matches) => matches.data().len(),
                other => panic!("expected match Cell, got {other:?}"),
            })
            .collect();
        assert_eq!(counts, [1, 1, 0, 0, 0, 0, 1, 1]);

        // A one-element StringArray still follows the scalar regexp grammar,
        // including a rank-zero shape and trailing singleton dimensions.
        for shape in [vec![], vec![1, 1, 1]] {
            let scalar = StringArray::new(vec!["hit".to_owned()], shape).unwrap();
            let eval = evaluate(
                Value::StringArray(scalar),
                Value::String("hit".into()),
                &[Value::String("match".into())],
            )
            .unwrap();
            let outputs = eval.outputs_for_single().unwrap();
            assert_eq!(
                outputs[0],
                Value::StringArray(StringArray::new(vec!["hit".into()], vec![1, 1]).unwrap())
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_tokens_output() {
        let eval = evaluate(
            Value::String("2024-03-14".into()),
            Value::String(r"(\d{4})-(\d{2})-(\d{2})".into()),
            &[Value::String("tokens".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        let Value::Cell(parts) = &outputs[0] else {
            panic!("expected tokens per match")
        };
        assert_eq!(parts.shape(), &[1, 1]);
        assert_eq!(
            parts.data()[0],
            Value::StringArray(
                StringArray::new(vec!["2024".into(), "03".into(), "14".into()], vec![1, 3])
                    .unwrap()
            )
        );

        let pages = runmat_value::CellArray::new_with_shape(
            ["hit", "hit", "miss", "miss", "miss", "miss", "hit", "hit"]
                .into_iter()
                .map(Value::string)
                .collect(),
            vec![2, 2, 2],
        )
        .unwrap();
        let eval = evaluate(
            Value::Cell(pages),
            Value::String("hit".into()),
            &[Value::String("match".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        let Value::Cell(result) = &outputs[0] else {
            panic!("expected page-preserving Cell result");
        };
        assert_eq!(result.shape(), &[2, 2, 2]);
        let counts: Vec<_> = result
            .data()
            .iter()
            .map(|value| match value {
                Value::Cell(matches) => matches.data().len(),
                other => panic!("expected match Cell, got {other:?}"),
            })
            .collect();
        assert_eq!(counts, [1, 1, 0, 0, 0, 0, 1, 1]);
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_match_once_returns_scalar() {
        let eval = evaluate(
            Value::String("abc123xyz".into()),
            Value::String(r"\d+".into()),
            &[Value::String("match".into()), Value::String("once".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::String(s) => assert_eq!(s, "123"),
            other => panic!("expected string output, got {other:?}"),
        }
        for (pattern, expected) in [(r"\d+", "123"), ("z", "")] {
            let eval = evaluate(
                Value::CharArray(CharArray::new_row("abc123")),
                Value::string(pattern),
                &[Value::string("match"), Value::string("once")],
            )
            .unwrap();
            let result = eval.outputs_for_single().unwrap();
            let Value::CharArray(row) = &result[0] else {
                panic!("expected character vector")
            };
            assert_eq!(
                (row.rows, row.cols),
                (usize::from(!expected.is_empty()), expected.len())
            );
            assert_eq!(
                runmat_value::decode_utf16_code_units(row.data()).unwrap(),
                expected
            );
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_tokens_once_flattens() {
        let eval = evaluate(
            Value::String("2024-03-14".into()),
            Value::String(r"(\d{4})-(\d{2})-(\d{2})".into()),
            &[Value::String("tokens".into()), Value::String("once".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs[0],
            Value::StringArray(
                StringArray::new(vec!["2024".into(), "03".into(), "14".into()], vec![1, 3])
                    .unwrap()
            )
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_token_extents_once_matrix() {
        let eval = evaluate(
            Value::String("2024-03-14".into()),
            Value::String(r"(\d{4})-(\d{2})-(\d{2})".into()),
            &[
                Value::String("tokenextents".into()),
                Value::String("once".into()),
            ],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Tensor(t) => {
                assert_eq!(t.shape(), &[3, 2]);
                assert_eq!(t.materialize_f64(), vec![1.0, 6.0, 9.0, 4.0, 7.0, 10.0]);
            }
            other => panic!("expected token extent matrix, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_names_once_struct() {
        let eval = evaluate(
            Value::String("X=42; Y=7;".into()),
            Value::String("(?<name>[A-Z])=(?<value>\\d+)".into()),
            &[Value::String("names".into()), Value::String("once".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Struct(st) => {
                match st.fields.get("name") {
                    Some(Value::String(s)) => assert_eq!(s, "X"),
                    other => panic!("unexpected name field {other:?}"),
                }
                match st.fields.get("value") {
                    Some(Value::String(s)) => assert_eq!(s, "42"),
                    other => panic!("unexpected value field {other:?}"),
                }
            }
            other => panic!("expected struct output, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_split_string_array() {
        let array = StringArray::new(vec!["a,b,c".into(), "1,2,3".into()], vec![2, 1]).unwrap();
        let eval = evaluate(
            Value::StringArray(array),
            Value::String(",".into()),
            &[Value::String("split".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.data().len(), 2);
                for ptr in ca.data() {
                    match ptr {
                        Value::StringArray(split) => assert_eq!(split.data().len(), 3),
                        other => panic!("unexpected nested value {other:?}"),
                    }
                }
            }
            other => panic!("unexpected output {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_once_flag() {
        let eval = evaluate(
            Value::String("abababa".into()),
            Value::String("ba".into()),
            &[Value::String("once".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Num(n) => assert_eq!(*n, 2.0),
            Value::Tensor(t) => assert_eq!(t.materialize_f64(), vec![2.0]),
            other => panic!("unexpected output {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_multi_output_default() {
        let eval = evaluate(
            Value::String("abcabc".into()),
            Value::String("(a.)".into()),
            &[],
        )
        .unwrap();
        let outputs = eval.outputs_for_multi().unwrap();
        assert_eq!(outputs.len(), 7);
        match &outputs[0] {
            Value::Tensor(t) => assert_eq!(t.materialize_f64(), vec![1.0, 4.0]),
            other => panic!("unexpected output {other:?}"),
        }
        match &outputs[1] {
            Value::Tensor(t) => assert_eq!(t.materialize_f64(), vec![2.0, 5.0]),
            other => panic!("unexpected output {other:?}"),
        }
        match &outputs[2] {
            Value::Cell(ca) => {
                assert_eq!(ca.data().len(), 2);
                for entry in ca.data() {
                    match entry {
                        Value::Tensor(t) => assert_eq!(t.shape(), &[1, 2]),
                        other => panic!("expected token extents, got {other:?}"),
                    }
                }
            }
            other => panic!("unexpected output {other:?}"),
        }
        match &outputs[3] {
            Value::StringArray(ca) => assert_eq!(ca.data().len(), 2),
            other => panic!("expected string matches, got {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_matlab_option_flags_and_dot_default() {
        let subject = Value::String("a\nb".into());
        let pattern = Value::String("a.b".into());
        let all = evaluate(subject.clone(), pattern.clone(), &[]).unwrap();
        assert_eq!(all.outputs_for_single().unwrap()[0], Value::Num(1.0));

        let excluding_newline = evaluate(
            subject.clone(),
            pattern.clone(),
            &[Value::String("dotexceptnewline".into())],
        )
        .unwrap();
        assert_ne!(
            excluding_newline.outputs_for_single().unwrap()[0],
            Value::Num(1.0)
        );

        let including_again = evaluate(
            subject,
            pattern,
            &[
                Value::String("dotexceptnewline".into()),
                Value::String("dotall".into()),
            ],
        )
        .unwrap();
        assert_eq!(
            including_again.outputs_for_single().unwrap()[0],
            Value::Num(1.0)
        );

        let empty = evaluate(
            Value::String("abc".into()),
            Value::String("^".into()),
            &[Value::String("emptymatch".into())],
        )
        .unwrap();
        assert_eq!(empty.outputs_for_single().unwrap()[0], Value::Num(1.0));

        let removed = evaluate(
            Value::String("abc".into()),
            Value::String("^".into()),
            &[
                Value::String("emptymatch".into()),
                Value::String("noemptymatch".into()),
            ],
        )
        .unwrap();
        assert_ne!(removed.outputs_for_single().unwrap()[0], Value::Num(1.0));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_emptymatch_allow() {
        let eval = evaluate(
            Value::String("aba".into()),
            Value::String("b*".into()),
            &[
                Value::String("emptymatch".into()),
                Value::String("allow".into()),
            ],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        match &outputs[0] {
            Value::Tensor(t) => assert_eq!(t.materialize_f64(), vec![1.0, 2.0, 3.0, 4.0]),
            Value::Num(n) => assert_eq!(*n, 1.0),
            other => panic!("unexpected output {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_names_output() {
        let empty = evaluate(
            Value::CharArray(runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).unwrap()),
            Value::String("(?<word>[A-Z]+)".into()),
            &[Value::String("names".into())],
        )
        .unwrap()
        .outputs_for_single()
        .unwrap();
        let Value::StructArray(names) = &empty[0] else {
            panic!("expected named fields even without a match")
        };
        assert_eq!(names.shape(), &[1, 0]);
        assert!(names.field_names().eq(["word"]));

        let eval = evaluate(
            Value::String("X=42; Y=7;".into()),
            Value::String("(?<name>[A-Z])=(?<value>\\d+)".into()),
            &[Value::String("names".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        let Value::StructArray(names) = &outputs[0] else {
            panic!("expected struct array")
        };
        assert_eq!(names.shape(), &[1, 2]);
        for (idx, (name, value)) in [("X", "42"), ("Y", "7")].into_iter().enumerate() {
            let st = names.get_linear(idx).unwrap();
            assert_eq!(st.fields.get("name"), Some(&Value::string(name)));
            assert_eq!(st.fields.get("value"), Some(&Value::string(value)));
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_token_extents_output() {
        let eval = evaluate(
            Value::String("2024-03-14".into()),
            Value::String(r"(\d{4})-(\d{2})-(\d{2})".into()),
            &[Value::String("tokenextents".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.data().len(), 1);
                let matrix = &ca.data()[0];
                match matrix {
                    Value::Tensor(t) => {
                        assert_eq!(t.shape(), &[3, 2]);
                        // Starts should be 1,6,9 (1-based); ends 4,7,10
                        assert_eq!(t.materialize_f64()[0], 1.0);
                        assert_eq!(t.materialize_f64()[1], 6.0);
                        assert_eq!(t.materialize_f64()[2], 9.0);
                        assert_eq!(t.materialize_f64()[3], 4.0);
                        assert_eq!(t.materialize_f64()[4], 7.0);
                        assert_eq!(t.materialize_f64()[5], 10.0);
                    }
                    other => panic!("unexpected token extent value {other:?}"),
                }
            }
            other => panic!("unexpected output {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_force_cell_output_scalar() {
        let eval = evaluate(
            Value::String("abcabc".into()),
            Value::String("a.".into()),
            &[Value::String("forcecelloutput".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 1);
                assert_eq!(ca.data().len(), 1);
                let inner = &ca.data()[0];
                match inner {
                    Value::Tensor(t) => assert_eq!(t.materialize_f64(), vec![1.0, 4.0]),
                    other => panic!("unexpected inner value {other:?}"),
                }
            }
            other => panic!("unexpected output {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_string_array_multi_dim_order() {
        let sa = StringArray::new(
            vec!["r1c1".into(), "r2c1".into(), "r1c2".into(), "r2c2".into()],
            vec![2, 2],
        )
        .unwrap();
        let eval = evaluate(
            Value::StringArray(sa),
            Value::String("r1".into()),
            &[Value::String("match".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.rows, 2);
                assert_eq!(ca.cols, 2);
                assert_eq!(ca.data().len(), 4);
                // Row 0, Col 0
                match &ca.data()[0] {
                    Value::StringArray(inner) => assert_eq!(inner.data().len(), 1),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                // Row 0, Col 1 (row-major cell storage).
                match &ca.data()[1] {
                    Value::StringArray(inner) => assert_eq!(inner.data().len(), 1),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                // Row 1, Col 0.
                match &ca.data()[2] {
                    Value::StringArray(inner) => assert_eq!(inner.data().len(), 0),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                // Row 1, Col 1
                match &ca.data()[3] {
                    Value::StringArray(inner) => assert_eq!(inner.data().len(), 0),
                    other => panic!("unexpected inner cell {other:?}"),
                }
            }
            other => panic!("unexpected output {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_cell_array_multi_dim_order() {
        let cell = runmat_value::CellArray::new(
            vec![
                Value::String("r0c0".into()),
                Value::String("r0c1".into()),
                Value::String("r1c0".into()),
                Value::CharArray(
                    runmat_value::CharArray::from_code_units(Vec::new(), 0, 0).unwrap(),
                ),
            ],
            2,
            2,
        )
        .unwrap();
        let eval = evaluate(
            Value::Cell(cell),
            Value::String("r0".into()),
            &[Value::String("match".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.rows, 2);
                assert_eq!(ca.cols, 2);
                assert_eq!(ca.data().len(), 4);
                // Row 0, Col 0 should have one match
                match &ca.data()[0] {
                    Value::Cell(inner) => assert_eq!(inner.data().len(), 1),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                // Row 0, Col 1 should have one match
                match &ca.data()[1] {
                    Value::Cell(inner) => assert_eq!(inner.data().len(), 1),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                // Row 1 entries should be empty
                match &ca.data()[2] {
                    Value::Cell(inner) => assert_eq!(inner.data().len(), 0),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                match &ca.data()[3] {
                    Value::Cell(inner) => assert_eq!(inner.data().len(), 0),
                    other => panic!("unexpected inner cell {other:?}"),
                }
            }
            other => panic!("unexpected output {other:?}"),
        }
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_ignorecase_flag() {
        let eval = evaluate(
            Value::String("AbC".into()),
            Value::String("abc".into()),
            &[
                Value::String("match".into()),
                Value::String("ignorecase".into()),
            ],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs[0],
            Value::StringArray(StringArray::new(vec!["AbC".into()], vec![1, 1]).unwrap())
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_lineanchors_and_dotall_flags() {
        let eval = evaluate(
            Value::String("first\nsecond".into()),
            Value::String("^second".into()),
            &[
                Value::String("lineanchors".into()),
                Value::String("on".into()),
            ],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Tensor(t) => assert_eq!(t.materialize_f64(), vec![7.0]),
            Value::Num(n) => assert_eq!(*n, 7.0),
            Value::Cell(_) => panic!("expected numeric output"),
            other => panic!("unexpected output {other:?}"),
        }

        let eval = evaluate(
            Value::String("first\nsecond".into()),
            Value::String("first.*second".into()),
            &[
                Value::String("match".into()),
                Value::String("dotall".into()),
                Value::String("on".into()),
            ],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(
            outputs[0],
            Value::StringArray(StringArray::new(vec!["first\nsecond".into()], vec![1, 1]).unwrap())
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_registered_option_projection_and_output_counts() {
        let call = |rest: Vec<Value>| {
            futures::executor::block_on(regexp_builtin(
                Value::String("aba".into()),
                Value::String("a".into()),
                crate::builtins::common::test_support::builtin_arguments(rest),
            ))
            .expect("registered regexp")
        };
        {
            let _outputs =
                crate::output_count::push_output_count(Some(1)).expect("output-count scope");
            match call(vec![
                Value::String("warnings".into()),
                Value::String("match".into()),
            ]) {
                Value::OutputList(values) => match &values[0] {
                    Value::Tensor(indices) => assert_eq!(indices.materialize_f64(), vec![1.0, 3.0]),
                    other => panic!("expected start indices, got {other:?}"),
                },
                other => panic!("expected output list, got {other:?}"),
            }
        }
        {
            let _outputs =
                crate::output_count::push_output_count(Some(1)).expect("output-count scope");
            match call(vec![Value::String("match".into())]) {
                Value::OutputList(values) => match &values[0] {
                    Value::StringArray(cell) => assert_eq!((cell.rows(), cell.cols()), (1, 2)),
                    other => panic!("expected match cell, got {other:?}"),
                },
                other => panic!("expected output list, got {other:?}"),
            }
            for rest in [
                vec!["lineanchors", "off", "match"],
                vec!["emptymatch", "remove", "match"],
                vec!["warnings", "on", "match"],
            ] {
                let rest = rest
                    .into_iter()
                    .map(|flag| Value::String(flag.into()))
                    .collect();
                match call(rest) {
                    Value::OutputList(values) => {
                        assert!(matches!(values[0], Value::StringArray(_)))
                    }
                    other => panic!("expected selected match output, got {other:?}"),
                }
            }
        }
        {
            let _outputs =
                crate::output_count::push_output_count(Some(0)).expect("output-count scope");
            assert_eq!(
                call(vec![Value::String("match".into())]),
                Value::output_list(vec![])
            );
        }
        {
            let _scope = crate::output_count::push_output_count(Some(7)).unwrap();
            let Value::OutputList(values) = call(vec![]) else {
                panic!("expected seven outputs")
            };
            assert_eq!(values.len(), 7);
            assert!(matches!(values[6], Value::StringArray(_)));
        }
        let _scope = crate::output_count::push_output_count(Some(8)).unwrap();
        assert!(futures::executor::block_on(regexp_builtin(
            Value::from("aba"),
            Value::from("a"),
            crate::builtins::common::test_support::builtin_arguments(vec![])
        ))
        .is_err());
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn regexp_ignored_warning_operand_and_early_error_order_remain_intact() {
        let ignored = Value::Cell(
            runmat_value::CellArray::new(vec![Value::String("not an option".into())], 1, 1)
                .unwrap(),
        );
        let subject = Value::String("aba".into());
        let pattern = Value::String("a".into());
        let evaluation = evaluate(
            subject.clone(),
            pattern.clone(),
            &[
                Value::String("warnings".into()),
                ignored.clone(),
                Value::String("match".into()),
            ],
        )
        .expect("ignored warning operand is not decoded");
        assert!(matches!(
            evaluation.outputs_for_single().unwrap()[0],
            Value::StringArray(_)
        ));

        let error = evaluate(
            subject,
            pattern,
            &[Value::String("invalid".into()), ignored],
        )
        .err()
        .expect("invalid first option must reject");
        assert!(error.message().contains("unrecognised option 'invalid'"));
    }
}
