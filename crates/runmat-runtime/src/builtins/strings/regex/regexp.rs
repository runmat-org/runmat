//! MATLAB-compatible `regexp` builtin for RunMat.

use std::{borrow::Cow, collections::HashMap};

use regex::RegexBuilder;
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
    if let Some(out_count) = crate::output_count::current_output_count() {
        if out_count == 0 {
            return Ok(Value::output_list(Vec::new()));
        }
        let mut outputs = evaluation.outputs_for_multi()?;
        if outputs.len() > out_count {
            outputs.truncate(out_count);
        }
        return Ok(crate::output_count::output_list_with_padding(
            out_count, outputs,
        ));
    }
    let mut outputs = evaluation.outputs_for_single()?;
    if outputs.is_empty() {
        return Ok(Value::Num(0.0));
    }
    if outputs.len() == 1 {
        Ok(outputs.remove(0))
    } else {
        let len = outputs.len();
        make_cell(outputs, 1, len)
            .map_err(|err| runtime_error_for(BUILTIN_NAME, format!("{BUILTIN_NAME}: {err}")))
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
            kind: InputKind::CharScalar,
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
    if array.rows == 0 {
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
    if array.rows == 1 {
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
        Value::CharArray(ca) if ca.rows == 1 => Some(runmat_value::StringElement::text(
            runmat_value::decode_utf16_code_units(ca.data())
                .map_err(|source| decode_error_for(builtin, source))?,
        )),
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
    byte_start: usize,
    byte_end: usize,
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

    fn match_value(&self) -> BuiltinResult<Value> {
        if self.subjects.is_scalar_text() {
            let data = &self.data[0];
            if self.options.once {
                let value = data
                    .matches
                    .first()
                    .map(|m| Value::string(m.matched.clone()))
                    .unwrap_or_else(|| Value::string(String::new()));
                return Ok(value);
            }
            let mut elements = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                elements.push(Value::string(m.matched.clone()));
            }
            return self.make_cell_value(elements, 1, data.matches.len());
        }
        let once = self.options.once;
        self.collect_cells(|data| {
            if once {
                let value = data
                    .matches
                    .first()
                    .map(|m| Value::string(m.matched.clone()))
                    .unwrap_or_else(|| Value::string(String::new()));
                return Ok(value);
            }
            let mut elements = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                elements.push(Value::string(m.matched.clone()));
            }
            self.make_cell_value(elements, 1, data.matches.len())
        })
    }

    fn tokens_value(&self) -> BuiltinResult<Value> {
        if self.subjects.is_scalar_text() {
            let data = &self.data[0];
            if self.options.once {
                if let Some(first) = data.matches.first() {
                    return tokens_to_cell(self.builtin, &first.tokens);
                }
                return self.make_cell_value(Vec::new(), 1, 0);
            }
            let mut per_match = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                let mut tokens = Vec::with_capacity(m.tokens.len());
                for token in &m.tokens {
                    tokens.push(Value::string(token.text.clone().unwrap_or_default()));
                }
                per_match.push(self.make_cell_value(tokens, 1, m.tokens.len())?);
            }
            return self.make_cell_value(per_match, 1, data.matches.len());
        }
        let once = self.options.once;
        self.collect_cells(|data| {
            if once {
                if let Some(first) = data.matches.first() {
                    return tokens_to_cell(self.builtin, &first.tokens);
                }
                return self.make_cell_value(Vec::new(), 1, 0);
            }
            let mut per_match = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                let mut tokens = Vec::with_capacity(m.tokens.len());
                for token in &m.tokens {
                    tokens.push(Value::string(token.text.clone().unwrap_or_default()));
                }
                per_match.push(self.make_cell_value(tokens, 1, m.tokens.len())?);
            }
            self.make_cell_value(per_match, 1, data.matches.len())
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
        let names = self.named_groups.clone();
        if self.subjects.is_scalar_text() {
            let data = &self.data[0];
            if self.options.once {
                let value = data
                    .matches
                    .first()
                    .map(|m| names_struct(&names, Some(m)))
                    .unwrap_or_else(|| names_struct(&names, None));
                return Ok(value);
            }
            let mut per_match = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                per_match.push(names_struct(&names, Some(m)));
            }
            return self.make_cell_value(per_match, 1, data.matches.len());
        }
        let once = self.options.once;
        self.collect_cells(|data| {
            if once {
                let value = data
                    .matches
                    .first()
                    .map(|m| names_struct(&names, Some(m)))
                    .unwrap_or_else(|| names_struct(&names, None));
                return Ok(value);
            }
            let mut per_match = Vec::with_capacity(data.matches.len());
            for m in &data.matches {
                per_match.push(names_struct(&names, Some(m)));
            }
            self.make_cell_value(per_match, 1, data.matches.len())
        })
    }

    fn split_value(&self) -> BuiltinResult<Value> {
        if self.subjects.is_scalar_text() {
            let splits = self.data[0]
                .splits
                .as_ref()
                .cloned()
                .unwrap_or_else(Vec::new);
            let mut values = Vec::with_capacity(splits.len());
            for part in &splits {
                values.push(Value::string(part.clone()));
            }
            let len = splits.len();
            return self.make_cell_value(values, 1, len);
        }
        self.collect_cells(|data| {
            let splits = data.splits.as_ref().cloned().unwrap_or_else(Vec::new);
            let mut values = Vec::with_capacity(splits.len());
            for part in &splits {
                values.push(Value::string(part.clone()));
            }
            let len = splits.len();
            self.make_cell_value(values, 1, len)
        })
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
    regex: &regex::Regex,
    named_groups: &[String],
    options: &RegexpOptions,
    compute_splits: bool,
) -> SubjectMatchData {
    let mut matches = Vec::new();
    let mut splits = if compute_splits {
        Some(Vec::new())
    } else {
        None
    };
    let mut last_split = 0usize;
    for caps in regex.captures_iter(text) {
        let mat = match caps.get(0) {
            Some(m) => m,
            None => continue,
        };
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
            byte_start: mat.start(),
            byte_end: mat.end(),
        });
        if options.emptymatch == EmptyMatchPolicy::Allow && mat.end() > mat.start() && !options.once
        {
            let zero_byte = mat.end();
            let already_present = matches
                .iter()
                .any(|m| m.byte_start == zero_byte && m.byte_end == zero_byte);
            if !already_present {
                let zero_char = byte_to_char_index(text, zero_byte);
                let mut zero_tokens = Vec::with_capacity(caps.len().saturating_sub(1));
                for _ in 1..caps.len() {
                    zero_tokens.push(TokenComponent {
                        text: None,
                        start: Some(zero_char as f64 + 1.0),
                        end: Some(zero_char as f64),
                    });
                }
                let mut zero_named = HashMap::new();
                for name in named_groups {
                    zero_named.insert(name.clone(), String::new());
                }
                matches.push(MatchComponents {
                    start: zero_char as f64 + 1.0,
                    end: zero_char as f64,
                    matched: String::new(),
                    tokens: zero_tokens,
                    named: zero_named,
                    byte_start: zero_byte,
                    byte_end: zero_byte,
                });
            }
        }
        if options.once {
            break;
        }
    }
    if let Some(split_segments) = splits.as_mut() {
        let remainder = &text[last_split..];
        split_segments.push(remainder.to_string());
    }
    SubjectMatchData { matches, splits }
}

fn byte_to_char_index(text: &str, byte_index: usize) -> usize {
    text[..byte_index].chars().count()
}

fn vector_to_value(builtin: &'static str, values: &[f64]) -> BuiltinResult<Value> {
    let cols = values.len();
    let shape = vec![1, cols];
    let tensor = Tensor::new(values.to_vec(), shape)
        .map_err(|e| runtime_error_for(builtin, format!("{builtin}: {e}")))?;
    Ok(tensor::tensor_into_value(tensor))
}

fn tokens_to_cell(builtin: &'static str, tokens: &[TokenComponent]) -> BuiltinResult<Value> {
    let mut values = Vec::with_capacity(tokens.len());
    for token in tokens {
        values.push(Value::string(token.text.clone().unwrap_or_default()));
    }
    make_cell(values, 1, tokens.len())
        .map_err(|err| runtime_error_for(builtin, format!("{builtin}: {err}")))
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

fn names_struct(names: &[String], match_data: Option<&MatchComponents>) -> Value {
    let mut st = runmat_value::UnboundedStructValueBuilder::new();
    for name in names {
        let value = match match_data {
            Some(m) => m.named.get(name).cloned().unwrap_or_default(),
            None => String::new(),
        };
        st.fields.insert(name.clone(), Value::string(value));
    }
    Value::Struct(st.finish())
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
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.data().len(), 1);
                assert_eq!(&ca.data()[0], &Value::String("123".into()));
            }
            other => panic!("unexpected output {other:?}"),
        }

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
                Value::Cell(matches) => matches.data().len(),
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
            let Value::Cell(matches) = &outputs[0] else {
                panic!("expected scalar match Cell");
            };
            assert_eq!(matches.shape(), &[1, 1]);
            assert_eq!(matches.data(), &[Value::String("hit".into())]);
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
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.data().len(), 1);
                let token_cell = &ca.data()[0];
                match token_cell {
                    Value::Cell(inner) => {
                        assert_eq!(inner.data().len(), 3);
                        let year = &inner.data()[0];
                        assert_eq!(year, &Value::String("2024".into()));
                        let month = &inner.data()[1];
                        assert_eq!(month, &Value::String("03".into()));
                        let day = &inner.data()[2];
                        assert_eq!(day, &Value::String("14".into()));
                    }
                    other => panic!("unexpected nested value {other:?}"),
                }
            }
            other => panic!("unexpected output {other:?}"),
        }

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
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.rows, 1);
                assert_eq!(ca.cols, 3);
                assert_eq!(ca.data().len(), 3);
                let year = &ca.data()[0];
                assert_eq!(year, &Value::String("2024".into()));
                let month = &ca.data()[1];
                assert_eq!(month, &Value::String("03".into()));
                let day = &ca.data()[2];
                assert_eq!(day, &Value::String("14".into()));
            }
            other => panic!("expected cell row of tokens, got {other:?}"),
        }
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
                        Value::Cell(split) => assert_eq!(split.data().len(), 3),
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
            Value::Cell(ca) => assert_eq!(ca.data().len(), 2),
            other => panic!("expected match cells, got {other:?}"),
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
        let eval = evaluate(
            Value::String("X=42; Y=7;".into()),
            Value::String("(?<name>[A-Z])=(?<value>\\d+)".into()),
            &[Value::String("names".into())],
        )
        .unwrap();
        let outputs = eval.outputs_for_single().unwrap();
        assert_eq!(outputs.len(), 1);
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.data().len(), 2);
                let first = &ca.data()[0];
                match first {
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
                    other => panic!("unexpected struct {other:?}"),
                }
                let second = &ca.data()[1];
                match second {
                    Value::Struct(st) => {
                        match st.fields.get("name") {
                            Some(Value::String(s)) => assert_eq!(s, "Y"),
                            other => panic!("unexpected name field {other:?}"),
                        }
                        match st.fields.get("value") {
                            Some(Value::String(s)) => assert_eq!(s, "7"),
                            other => panic!("unexpected value field {other:?}"),
                        }
                    }
                    other => panic!("unexpected struct {other:?}"),
                }
            }
            other => panic!("unexpected output {other:?}"),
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
                    Value::Cell(inner) => assert_eq!(inner.data().len(), 1),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                // Row 0, Col 1 (row-major cell storage).
                match &ca.data()[1] {
                    Value::Cell(inner) => assert_eq!(inner.data().len(), 1),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                // Row 1, Col 0.
                match &ca.data()[2] {
                    Value::Cell(inner) => assert_eq!(inner.data().len(), 0),
                    other => panic!("unexpected inner cell {other:?}"),
                }
                // Row 1, Col 1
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
    fn regexp_cell_array_multi_dim_order() {
        let cell = runmat_value::CellArray::new(
            vec![
                Value::String("r0c0".into()),
                Value::String("r0c1".into()),
                Value::String("r1c0".into()),
                Value::String("r1c1".into()),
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
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.data().len(), 1);
                match &ca.data()[0] {
                    Value::String(s) => assert_eq!(s, "AbC"),
                    Value::Cell(inner) => {
                        assert_eq!(inner.data().len(), 1);
                        match &inner.data()[0] {
                            Value::String(s) => assert_eq!(s, "AbC"),
                            other => panic!("unexpected match value {other:?}"),
                        }
                    }
                    other => panic!("unexpected inner value {other:?}"),
                }
            }
            other => panic!("unexpected output {other:?}"),
        }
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
        match &outputs[0] {
            Value::Cell(ca) => {
                assert_eq!(ca.data().len(), 1);
                match &ca.data()[0] {
                    Value::String(s) => assert_eq!(s, "first\nsecond"),
                    Value::Cell(inner) => {
                        // When forceCellOutput influences outer container, the inner should still be the match
                        assert_eq!(inner.data().len(), 1);
                    }
                    other => panic!("unexpected dotall output {other:?}"),
                }
            }
            other => panic!("unexpected output {other:?}"),
        }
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
                    Value::Cell(cell) => assert_eq!((cell.rows, cell.cols), (1, 2)),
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
                    Value::OutputList(values) => assert!(matches!(values[0], Value::Cell(_))),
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
        for count in [7, 8] {
            let _outputs =
                crate::output_count::push_output_count(Some(count)).expect("output-count scope");
            match call(vec![]) {
                Value::OutputList(values) => {
                    assert_eq!(values.len(), count);
                    assert!(matches!(values[6], Value::Cell(_)));
                    if count == 8 {
                        assert_eq!(values[7], Value::Num(0.0));
                    }
                }
                other => panic!("expected output list, got {other:?}"),
            }
        }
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
            Value::Cell(_)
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
