//! Cosine similarity helpers for Text Analytics workflows.
use runmat_builtins::BuiltinErrorDescriptor;
pub use runmat_builtins::{
    COSINE_SIMILARITY_DESCRIPTOR,
    COSINE_SIMILARITY_ERROR_DIMENSION_MISMATCH as ERROR_DIMENSION_MISMATCH,
    COSINE_SIMILARITY_ERROR_INVALID_INPUT as ERROR_INVALID_INPUT, COSINE_SIMILARITY_EXTENSIONS,
    COSINE_SIMILARITY_INTEGER_CAPABILITIES, COSINE_SIMILARITY_INTEGER_MATRIX_EXTENSION,
    COSINE_SIMILARITY_LOGICAL_MATRIX_EXTENSION, COSINE_SIMILARITY_RESIDENT_INPUT_EXTENSION,
    COSINE_SIMILARITY_SINGLE_MATRIX_EXTENSION,
};

use std::collections::{BTreeMap, HashMap, HashSet};

use runmat_macros::runtime_builtin;
use runmat_value::{ComplexTensor, ObjectInstance, SparseTensor, Tensor, Value};

use crate::builtins::common::tensor::{tensor_into_values_f64, tensor_values_f64_cow};
use crate::builtins::strings::text_analytics::documents::{
    checked_count_len, counts_from_bag, documents_from_object, vocabulary_from_bag,
    words_from_word_vector, BAG_OF_WORDS_CLASS, TOKENIZED_DOCUMENT_CLASS,
};
use crate::builtins::strings::text_analytics::ngrams::BAG_OF_NGRAMS_CLASS;
use crate::{build_runtime_error, gather_if_needed_async, BuiltinResult};

const NAME: &str = "cosineSimilarity";

fn similarity_error(message: impl Into<String>) -> crate::RuntimeError {
    descriptor_error(message, &ERROR_INVALID_INPUT)
}

fn dimension_error(message: impl Into<String>) -> crate::RuntimeError {
    descriptor_error(message, &ERROR_DIMENSION_MISMATCH)
}

fn descriptor_error(
    message: impl Into<String>,
    descriptor: &'static BuiltinErrorDescriptor,
) -> crate::RuntimeError {
    let mut builder = build_runtime_error(message).with_builtin(NAME);
    if let Some(identifier) = descriptor.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[runtime_builtin(
    name = "cosineSimilarity",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::strings::text_analytics::similarity"
)]
async fn cosine_similarity_builtin(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::COSINE_SIMILARITY_DESCRIPTOR,
        &runmat_builtins::COSINE_SIMILARITY_ERROR_TOO_MANY_OUTPUTS,
        "cosineSimilarity",
    )?;
    let work =
        super::model_admission::UnboundedModelWork::admit(runtime.as_ref(), "cosineSimilarity")?;
    work.finish(
        async {
            if !(1..=2).contains(&args.len()) {
                return Err(similarity_error(
                    "cosineSimilarity: expected one or two input arguments",
                ));
            }
            ensure_extensions(args.view())?;
            let gathered = args
                .try_map_preserving_roots_async(args.len(), runtime.as_ref(), async |index| {
                    work.wait(gather_if_needed_async(&args[index])).await
                })
                .await?;
            work.check()?;
            let args = gathered.view();
            for arg in args {
                ensure_integer_exact(arg)?;
            }
            match args.len() {
                1 => cosine_similarity_one(&args[0]),
                2 => cosine_similarity_two(&args[0], &args[1]),
                _ => Err(similarity_error(
                    "cosineSimilarity: expected one or two input arguments",
                )),
            }
        }
        .await,
    )
}

fn ensure_extensions(args: crate::call::FunctionArgumentView<'_>) -> BuiltinResult<()> {
    for value in args {
        if value_has_integer(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &COSINE_SIMILARITY_INTEGER_MATRIX_EXTENSION,
                NAME,
            )?;
        }
        if value_is_single(value) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &COSINE_SIMILARITY_SINGLE_MATRIX_EXTENSION,
                NAME,
            )?;
        }
        if matches!(value, Value::Bool(_) | Value::LogicalArray(_))
            || matches!(value, Value::SparseTensor(s) if s.numeric_dtype().is_none())
            || matches!(value, Value::GpuTensor(h) if runmat_accelerate_api::handle_is_logical(h))
        {
            crate::compatibility::ensure_builtin_extension_enabled(
                &COSINE_SIMILARITY_LOGICAL_MATRIX_EXTENSION,
                NAME,
            )?;
        }
        if matches!(value, Value::GpuTensor(_)) {
            crate::compatibility::ensure_builtin_extension_enabled(
                &COSINE_SIMILARITY_RESIDENT_INPUT_EXTENSION,
                NAME,
            )?;
        }
    }
    Ok(())
}
fn value_has_integer(value: &Value) -> bool {
    matches!(value, Value::Int(_))
        || matches!(value, Value::Tensor(t) if t.integer_storage().is_some())
        || matches!(value, Value::ComplexTensor(t) if t.integer_storage().is_some())
        || matches!(value, Value::SparseTensor(s)
            if matches!(s.numeric_dtype(), Some(dtype) if !matches!(dtype,
                runmat_value::NumericDType::F64 | runmat_value::NumericDType::F32)))
        || matches!(value, Value::GpuTensor(h) if runmat_accelerate_api::handle_integer_type(h).is_some())
}
fn value_is_single(value: &Value) -> bool {
    matches!(value, Value::Tensor(t) if t.numeric_dtype() == runmat_value::NumericDType::F32)
        || matches!(value, Value::ComplexTensor(t) if t.numeric_dtype() == runmat_value::NumericDType::F32)
        || matches!(value, Value::SparseTensor(s)
            if s.numeric_dtype() == Some(runmat_value::NumericDType::F32))
        || matches!(value, Value::GpuTensor(h)
            if runmat_accelerate_api::handle_integer_type(h).is_none()
                && !runmat_accelerate_api::handle_is_logical(h)
                && runmat_accelerate_api::handle_precision(h)
                    == Some(runmat_accelerate_api::ProviderPrecision::F32))
}
fn ensure_integer_exact(value: &Value) -> BuiltinResult<()> {
    let ok = crate::builtins::common::validation::integer_is_exact_f64;
    let valid = match value {
        Value::Int(v) => ok(v),
        Value::Tensor(t) => t
            .integer_storage()
            .is_none_or(|s| s.exact_values().iter().all(ok)),
        Value::ComplexTensor(t) => t.integer_storage().is_none_or(|s| {
            s.real()
                .exact_values()
                .iter()
                .chain(s.imag().exact_values().iter())
                .all(ok)
        }),
        Value::SparseTensor(s) => s
            .integer_storage()
            .is_none_or(|storage| storage.exact_values().iter().all(ok)),
        _ => true,
    };
    if valid {
        Ok(())
    } else {
        Err(similarity_error(
            "cosineSimilarity: integer matrix values must be exactly representable as double",
        ))
    }
}

fn cosine_similarity_one(value: &Value) -> BuiltinResult<Value> {
    match classify_primary(value)? {
        PrimaryInput::Real(matrix) => sparse_real_cosine(&matrix, &matrix).map(Value::SparseTensor),
        PrimaryInput::Complex(matrix) => complex_cosine(&matrix, &matrix).map(Value::ComplexTensor),
        PrimaryInput::Text(model) => {
            let weighted = model.tfidf_against_self()?;
            sparse_real_cosine(&weighted, &weighted).map(Value::SparseTensor)
        }
    }
}

fn cosine_similarity_two(lhs: &Value, rhs: &Value) -> BuiltinResult<Value> {
    match classify_primary(lhs)? {
        PrimaryInput::Real(lhs_matrix) => {
            if matches!(rhs, Value::Complex(..) | Value::ComplexTensor(_)) {
                let lhs_matrix = complex_matrix_input(lhs, NAME)?;
                let rhs_matrix = complex_matrix_input(rhs, NAME)?;
                complex_cosine(&lhs_matrix, &rhs_matrix).map(Value::ComplexTensor)
            } else {
                let rhs_matrix = real_matrix_input(rhs, NAME)?;
                sparse_real_cosine(&lhs_matrix, &rhs_matrix).map(Value::SparseTensor)
            }
        }
        PrimaryInput::Complex(lhs_matrix) => {
            let rhs_matrix = complex_matrix_input(rhs, NAME)?;
            complex_cosine(&lhs_matrix, &rhs_matrix).map(Value::ComplexTensor)
        }
        PrimaryInput::Text(model) => {
            let query_documents = query_documents(rhs)?;
            let lhs_weighted = model.tfidf_against_self()?;
            let rhs_counts = model.counts_for_queries(&query_documents)?;
            let rhs_weighted = model.apply_idf(rhs_counts)?;
            sparse_real_cosine(&lhs_weighted, &rhs_weighted).map(Value::SparseTensor)
        }
    }
}

enum PrimaryInput {
    Real(RealRows),
    Complex(ComplexRows),
    Text(TextModel),
}

fn classify_primary(value: &Value) -> BuiltinResult<PrimaryInput> {
    if is_text_like_input(value) {
        return text_model_input(value).map(PrimaryInput::Text);
    }
    if matches!(value, Value::Complex(..) | Value::ComplexTensor(_)) {
        return complex_matrix_input(value, NAME).map(PrimaryInput::Complex);
    }
    real_matrix_input(value, NAME).map(PrimaryInput::Real)
}

fn is_text_like_input(value: &Value) -> bool {
    matches!(
        value,
        Value::String(_)
            | Value::StringArray(_)
            | Value::CharArray(_)
            | Value::Cell(_)
            | Value::Object(_)
    )
}

#[derive(Clone)]
struct RealRows {
    rows: usize,
    cols: usize,
    data: Vec<Vec<(usize, f64)>>,
    norms: Vec<f64>,
}

impl RealRows {
    fn new(rows: usize, cols: usize, data: Vec<Vec<(usize, f64)>>) -> BuiltinResult<Self> {
        if data.len() != rows {
            return Err(similarity_error(format!(
                "cosineSimilarity: row storage has {} rows but expected {rows}",
                data.len()
            )));
        }
        let norms = data
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(_, value)| value * value)
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        Ok(Self {
            rows,
            cols,
            data,
            norms,
        })
    }
}

#[derive(Clone)]
struct ComplexRows {
    rows: usize,
    cols: usize,
    data: Vec<Vec<(usize, (f64, f64))>>,
    norms: Vec<f64>,
}

impl ComplexRows {
    fn new(rows: usize, cols: usize, data: Vec<Vec<(usize, (f64, f64))>>) -> BuiltinResult<Self> {
        if data.len() != rows {
            return Err(similarity_error(format!(
                "cosineSimilarity: complex row storage has {} rows but expected {rows}",
                data.len()
            )));
        }
        let norms = data
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(_, (re, im))| re * re + im * im)
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        Ok(Self {
            rows,
            cols,
            data,
            norms,
        })
    }
}

fn real_matrix_input(value: &Value, fn_name: &str) -> BuiltinResult<RealRows> {
    match value {
        Value::Num(value) => RealRows::new(1, 1, nonzero_real_rows(1, 1, &[*value])),
        Value::Bool(value) => {
            let scalar = if *value { 1.0 } else { 0.0 };
            RealRows::new(1, 1, nonzero_real_rows(1, 1, &[scalar]))
        }
        Value::Tensor(tensor) => {
            let rows = tensor.rows();
            let cols = tensor.cols();
            let values = tensor_values_f64_cow(tensor);
            RealRows::new(rows, cols, nonzero_real_rows(rows, cols, &values))
        }
        Value::SparseTensor(sparse) => real_rows_from_sparse(sparse),
        Value::Complex(..) | Value::ComplexTensor(_) => Err(similarity_error(format!(
            "{fn_name}: complex matrix input requires both matrix inputs to be complex-compatible"
        ))),
        other => Err(similarity_error(format!(
            "{fn_name}: expected tokenizedDocument, bag model, word vector, or numeric matrix input, got {__vt_other}", __vt_other = crate::value_text!(other)
        ))),
    }
}

fn nonzero_real_rows(rows: usize, cols: usize, values: &[f64]) -> Vec<Vec<(usize, f64)>> {
    let mut out = vec![Vec::new(); rows];
    for col in 0..cols {
        for (row, row_values) in out.iter_mut().enumerate().take(rows) {
            let value = values[row + col * rows];
            if value != 0.0 || value.is_nan() {
                row_values.push((col, value));
            }
        }
    }
    out
}

fn real_rows_from_sparse(sparse: &SparseTensor) -> BuiltinResult<RealRows> {
    let mut rows = vec![Vec::new(); sparse.rows];
    let values = sparse.materialize_f64();
    for col in 0..sparse.cols {
        for idx in sparse.col_ptrs[col]..sparse.col_ptrs[col + 1] {
            let value = values[idx];
            if value != 0.0 || value.is_nan() {
                rows[sparse.row_indices[idx]].push((col, value));
            }
        }
    }
    RealRows::new(sparse.rows, sparse.cols, rows)
}

fn complex_matrix_input(value: &Value, fn_name: &str) -> BuiltinResult<ComplexRows> {
    match value {
        Value::Complex(re, im) => ComplexRows::new(1, 1, nonzero_complex_rows(1, 1, &[(*re, *im)])),
        Value::ComplexTensor(tensor) => {
            let rows = tensor.rows();
            let cols = tensor.cols();
            ComplexRows::new(
                rows,
                cols,
                nonzero_complex_rows(rows, cols, &tensor.materialize_f64()),
            )
        }
        Value::Num(value) => ComplexRows::new(1, 1, nonzero_complex_rows(1, 1, &[(*value, 0.0)])),
        Value::Bool(value) => {
            let scalar = if *value { 1.0 } else { 0.0 };
            ComplexRows::new(1, 1, nonzero_complex_rows(1, 1, &[(scalar, 0.0)]))
        }
        Value::Tensor(tensor) => {
            let rows = tensor.rows();
            let cols = tensor.cols();
            let values = tensor_values_f64_cow(tensor);
            let data = values.iter().map(|value| (*value, 0.0)).collect::<Vec<_>>();
            ComplexRows::new(rows, cols, nonzero_complex_rows(rows, cols, &data))
        }
        Value::SparseTensor(sparse) => {
            let real = real_rows_from_sparse(sparse)?;
            let rows = real
                .data
                .into_iter()
                .map(|row| {
                    row.into_iter()
                        .map(|(col, value)| (col, (value, 0.0)))
                        .collect()
                })
                .collect();
            ComplexRows::new(real.rows, real.cols, rows)
        }
        other => Err(similarity_error(format!(
            "{fn_name}: expected numeric matrix input, got {__vt_other}",
            __vt_other = crate::value_text!(other)
        ))),
    }
}

fn nonzero_complex_rows(
    rows: usize,
    cols: usize,
    values: &[(f64, f64)],
) -> Vec<Vec<(usize, (f64, f64))>> {
    let mut out = vec![Vec::new(); rows];
    for col in 0..cols {
        for (row, row_values) in out.iter_mut().enumerate().take(rows) {
            let value = values[row + col * rows];
            if value.0 != 0.0 || value.1 != 0.0 || value.0.is_nan() || value.1.is_nan() {
                row_values.push((col, value));
            }
        }
    }
    out
}

#[derive(Clone)]
struct TextModel {
    terms: Terms,
    counts: RealRows,
    idf: Vec<f64>,
}

#[derive(Clone)]
enum Terms {
    Words(Vec<String>),
    Ngrams(Vec<Vec<String>>),
}

impl TextModel {
    fn from_counts(terms: Terms, counts: Tensor, fn_name: &str) -> BuiltinResult<Self> {
        let term_len = terms.len();
        let rows = counts.rows();
        let cols = counts.cols();
        if cols != term_len {
            return Err(similarity_error(format!(
                "{fn_name}: count matrix columns ({}) must match term count ({term_len})",
                cols
            )));
        }
        let values = tensor_into_values_f64(counts);
        let real_rows = RealRows::new(rows, cols, nonzero_real_rows(rows, cols, &values))?;
        let idf = idf_from_counts(&values, rows, cols);
        Ok(Self {
            terms,
            counts: real_rows,
            idf,
        })
    }

    fn tfidf_against_self(&self) -> BuiltinResult<RealRows> {
        self.apply_idf(self.counts.clone())
    }

    fn apply_idf(&self, mut counts: RealRows) -> BuiltinResult<RealRows> {
        for row in &mut counts.data {
            for (col, value) in &mut *row {
                *value *= self.idf[*col];
            }
            row.retain(|(_, value)| *value != 0.0 || value.is_nan());
        }
        RealRows::new(counts.rows, counts.cols, counts.data)
    }

    fn counts_for_queries(&self, queries: &[Vec<String>]) -> BuiltinResult<RealRows> {
        match &self.terms {
            Terms::Words(words) => counts_for_word_queries(words, queries),
            Terms::Ngrams(ngrams) => counts_for_ngram_queries(ngrams, queries),
        }
    }
}

impl Terms {
    fn len(&self) -> usize {
        match self {
            Self::Words(words) => words.len(),
            Self::Ngrams(ngrams) => ngrams.len(),
        }
    }
}

fn idf_from_counts(counts: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    if rows == 0 {
        return vec![0.0; cols];
    }
    let row_count = rows as f64;
    (0..cols)
        .map(|col| {
            let mut df = 0usize;
            for row in 0..rows {
                if counts[row + col * rows] > 0.0 {
                    df += 1;
                }
            }
            if df == 0 {
                0.0
            } else {
                (row_count / df as f64).ln()
            }
        })
        .collect()
}

fn text_model_input(value: &Value) -> BuiltinResult<TextModel> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => {
            let documents = documents_from_object(object, NAME)?;
            text_model_from_documents(&documents)
        }
        Value::Object(object) if object.is_class(BAG_OF_WORDS_CLASS) => TextModel::from_counts(
            Terms::Words(vocabulary_from_bag(object, NAME)?),
            counts_from_bag(object, NAME)?,
            NAME,
        ),
        Value::Object(object) if object.is_class(BAG_OF_NGRAMS_CLASS) => TextModel::from_counts(
            Terms::Ngrams(ngrams_from_bag(object)?),
            counts_from_ngram_bag(object)?,
            NAME,
        ),
        other => {
            let words = row_word_vector(other)?;
            text_model_from_documents(&[words])
        }
    }
}

fn text_model_from_documents(documents: &[Vec<String>]) -> BuiltinResult<TextModel> {
    let mut vocabulary = Vec::new();
    let mut positions = BTreeMap::new();
    for token in documents.iter().flatten() {
        if !positions.contains_key(token) {
            positions.insert(token.clone(), vocabulary.len());
            vocabulary.push(token.clone());
        }
    }
    let rows = documents.len();
    let cols = vocabulary.len();
    let mut counts = vec![0.0; checked_count_len(rows, cols, NAME)?];
    for (row, document) in documents.iter().enumerate() {
        for token in document {
            if let Some(col) = positions.get(token) {
                counts[row + col * rows] += 1.0;
            }
        }
    }
    let tensor = Tensor::new(counts, vec![rows, cols]).map_err(similarity_error)?;
    TextModel::from_counts(Terms::Words(vocabulary), tensor, NAME)
}

fn query_documents(value: &Value) -> BuiltinResult<Vec<Vec<String>>> {
    match value {
        Value::Object(object) if object.is_class(TOKENIZED_DOCUMENT_CLASS) => {
            documents_from_object(object, NAME)
        }
        Value::Object(object) => Err(similarity_error(format!(
            "cosineSimilarity: query input must be tokenizedDocument or a row word vector, got {}",
            object.class_name()
        ))),
        other => Ok(vec![row_word_vector(other)?]),
    }
}

fn row_word_vector(value: &Value) -> BuiltinResult<Vec<String>> {
    validate_row_word_vector(value)?;
    words_from_word_vector(value, NAME)
}

fn validate_row_word_vector(value: &Value) -> BuiltinResult<()> {
    match value {
        Value::String(_) | Value::Bool(_) | Value::Num(_) => Ok(()),
        Value::StringArray(array) if array.rows <= 1 => Ok(()),
        Value::CharArray(array) if array.rows <= 1 => Ok(()),
        Value::Cell(cell) if cell.rows <= 1 => Ok(()),
        Value::CharArray(array) => Err(similarity_error(format!(
            "cosineSimilarity: non-tokenized text input must be a row word vector; got char array with shape {}x{}",
            array.rows, array.cols
        ))),
        Value::StringArray(array) => Err(similarity_error(format!(
            "cosineSimilarity: non-tokenized text input must be a row word vector; got string array with shape {}x{}",
            array.rows, array.cols
        ))),
        Value::Cell(cell) => Err(similarity_error(format!(
            "cosineSimilarity: non-tokenized text input must be a row word vector; got cell array with shape {}x{}",
            cell.rows, cell.cols
        ))),
        _ => Ok(()),
    }
}

fn counts_for_word_queries(
    vocabulary: &[String],
    queries: &[Vec<String>],
) -> BuiltinResult<RealRows> {
    let positions = vocabulary
        .iter()
        .enumerate()
        .map(|(idx, word)| (word.as_str(), idx))
        .collect::<HashMap<_, _>>();
    let mut rows = vec![Vec::<(usize, f64)>::new(); queries.len()];
    for (row, query) in queries.iter().enumerate() {
        let mut counts = BTreeMap::<usize, f64>::new();
        for word in query {
            if let Some(&col) = positions.get(word.as_str()) {
                *counts.entry(col).or_default() += 1.0;
            }
        }
        rows[row] = counts.into_iter().collect();
    }
    RealRows::new(queries.len(), vocabulary.len(), rows)
}

fn counts_for_ngram_queries(
    ngrams: &[Vec<String>],
    queries: &[Vec<String>],
) -> BuiltinResult<RealRows> {
    let positions = ngrams
        .iter()
        .cloned()
        .enumerate()
        .map(|(idx, ngram)| (ngram, idx))
        .collect::<HashMap<_, _>>();
    let lengths = ngrams
        .iter()
        .map(Vec::len)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    let mut rows = vec![Vec::<(usize, f64)>::new(); queries.len()];
    for (row, query) in queries.iter().enumerate() {
        let mut counts = BTreeMap::<usize, f64>::new();
        for &length in &lengths {
            if length == 0 || length > query.len() {
                continue;
            }
            for start in 0..=query.len() - length {
                if let Some(&col) = positions.get(&query[start..start + length]) {
                    *counts.entry(col).or_default() += 1.0;
                }
            }
        }
        rows[row] = counts.into_iter().collect();
    }
    RealRows::new(queries.len(), ngrams.len(), rows)
}

fn counts_from_ngram_bag(object: &ObjectInstance) -> BuiltinResult<Tensor> {
    match object.properties().get("Counts") {
        Some(Value::Tensor(tensor)) => Ok(tensor.clone()),
        _ => Err(similarity_error(
            "cosineSimilarity: bagOfNgrams object missing Counts property",
        )),
    }
}

fn ngrams_from_bag(object: &ObjectInstance) -> BuiltinResult<Vec<Vec<String>>> {
    let value = object.properties().get("Ngrams").ok_or_else(|| {
        similarity_error("cosineSimilarity: bagOfNgrams object missing Ngrams property")
    })?;
    let Value::StringArray(array) = value else {
        return Err(similarity_error(format!(
            "cosineSimilarity: bagOfNgrams Ngrams property must be a string array, got {__vt_value}", __vt_value = crate::value_text!(value)
        )));
    };
    let mut out = Vec::with_capacity(array.rows);
    for row in 0..array.rows {
        let mut ngram = Vec::new();
        for col in 0..array.cols {
            if let Some(word) = array.data()[row + col * array.rows]
                .as_str()
                .filter(|word| !word.is_empty())
            {
                ngram.push(word.to_owned());
            }
        }
        if ngram.is_empty() {
            return Err(similarity_error(
                "cosineSimilarity: bagOfNgrams object contains an empty n-gram",
            ));
        }
        out.push(ngram);
    }
    Ok(out)
}

fn sparse_real_cosine(lhs: &RealRows, rhs: &RealRows) -> BuiltinResult<SparseTensor> {
    if lhs.cols != rhs.cols {
        return Err(dimension_error(format!(
            "cosineSimilarity: matrix inputs must have the same number of columns, got {} and {}",
            lhs.cols, rhs.cols
        )));
    }
    let mut col_ptrs = Vec::with_capacity(rhs.rows + 1);
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0);
    for rhs_row in 0..rhs.rows {
        for lhs_row in 0..lhs.rows {
            let value = real_cosine_value(lhs, lhs_row, rhs, rhs_row);
            if value != 0.0 || value.is_nan() {
                row_indices.push(lhs_row);
                values.push(value);
            }
        }
        col_ptrs.push(values.len());
    }
    SparseTensor::new(lhs.rows, rhs.rows, col_ptrs, row_indices, values)
        .map_err(|err| similarity_error(format!("cosineSimilarity: {err}")))
}

fn real_cosine_value(lhs: &RealRows, lhs_row: usize, rhs: &RealRows, rhs_row: usize) -> f64 {
    let denom = lhs.norms[lhs_row] * rhs.norms[rhs_row];
    if denom == 0.0 {
        return f64::NAN;
    }
    real_dot(&lhs.data[lhs_row], &rhs.data[rhs_row]) / denom
}

fn real_dot(lhs: &[(usize, f64)], rhs: &[(usize, f64)]) -> f64 {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut dot = 0.0;
    while i < lhs.len() && j < rhs.len() {
        match lhs[i].0.cmp(&rhs[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                dot += lhs[i].1 * rhs[j].1;
                i += 1;
                j += 1;
            }
        }
    }
    dot
}

fn complex_cosine(lhs: &ComplexRows, rhs: &ComplexRows) -> BuiltinResult<ComplexTensor> {
    if lhs.cols != rhs.cols {
        return Err(dimension_error(format!(
            "cosineSimilarity: matrix inputs must have the same number of columns, got {} and {}",
            lhs.cols, rhs.cols
        )));
    }
    let mut data = Vec::with_capacity(lhs.rows * rhs.rows);
    for col in 0..rhs.rows {
        for row in 0..lhs.rows {
            data.push(complex_cosine_value(lhs, row, rhs, col));
        }
    }
    ComplexTensor::new(data, vec![lhs.rows, rhs.rows])
        .map_err(|err| similarity_error(format!("cosineSimilarity: {err}")))
}

fn complex_cosine_value(
    lhs: &ComplexRows,
    lhs_row: usize,
    rhs: &ComplexRows,
    rhs_row: usize,
) -> (f64, f64) {
    let denom = lhs.norms[lhs_row] * rhs.norms[rhs_row];
    if denom == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let (re, im) = complex_dot_conj(&lhs.data[lhs_row], &rhs.data[rhs_row]);
    (re / denom, im / denom)
}

fn complex_dot_conj(lhs: &[(usize, (f64, f64))], rhs: &[(usize, (f64, f64))]) -> (f64, f64) {
    let mut i = 0usize;
    let mut j = 0usize;
    let mut re = 0.0;
    let mut im = 0.0;
    while i < lhs.len() && j < rhs.len() {
        match lhs[i].0.cmp(&rhs[j].0) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                let (ar, ai) = lhs[i].1;
                let (br, bi) = rhs[j].1;
                re += ar * br + ai * bi;
                im += ar * bi - ai * br;
                i += 1;
                j += 1;
            }
        }
    }
    (re, im)
}

#[cfg(test)]
mod tests;
