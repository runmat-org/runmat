//! ArrayDatastore observations: one slice of `Data` along
//! `IterationDimension` per observation.

use runmat_builtins::ARRAY_DATASTORE_CLASS;
use runmat_value::Value;

use crate::{
    builtins::deep_learning::{positive_usize, scalar_text},
    context::RuntimeContext,
    indexing::{plan, selectors::SliceSelector, value as indexing},
    BuiltinResult, RuntimeError,
};

fn fail(function: &str, message: impl std::fmt::Display) -> RuntimeError {
    super::fail(function, message)
}

fn unsupported_source(function: &str, message: impl std::fmt::Display) -> RuntimeError {
    crate::build_runtime_error(format!("{function}: {message}"))
        .with_builtin(function)
        .with_identifier("RunMat:datastore:Unsupported")
        .build()
}

pub(crate) struct ArraySlices<'a> {
    data: &'a Value,
    shape: Vec<usize>,
    axis: usize,
}

impl<'a> ArraySlices<'a> {
    pub(crate) fn admit(source: &'a Value, function: &'static str) -> BuiltinResult<Self> {
        let Value::Object(source) = source else {
            return Err(unsupported_source(
                function,
                "expected an arrayDatastore source",
            ));
        };
        if !source.class_name().is(ARRAY_DATASTORE_CLASS) {
            return Err(unsupported_source(
                function,
                "only arrayDatastore sources are implemented",
            ));
        }
        let property = |name| {
            source
                .property(name)
                .ok_or_else(|| fail(function, format!("arrayDatastore is missing {name}")))
        };
        let data = property("Data")?;
        let _ = positive_usize(property("ReadSize")?, function, "ReadSize")?;
        let axis = positive_usize(
            property("IterationDimension")?,
            function,
            "IterationDimension",
        )? - 1;
        let output = scalar_text(property("OutputType")?, function)?;
        if output != "cell" && (output != "same" || axis != 0) {
            return Err(fail(
                function,
                "invalid datastore OutputType or IterationDimension",
            ));
        }
        if !crate::builtins::table::is_categorical_operand(data)
            && !matches!(
                data,
                Value::Num(_)
                    | Value::Int(_)
                    | Value::Tensor(_)
                    | Value::ComplexTensor(_)
                    | Value::SparseTensor(_)
                    | Value::LogicalArray(_)
                    | Value::Bool(_)
                    | Value::String(_)
                    | Value::StringArray(_)
                    | Value::CharArray(_)
                    | Value::Cell(_)
            )
        {
            return Err(unsupported_source(
                function,
                "arrayDatastore payload must be a host numeric, logical, text, or cell array",
            ));
        }
        let shape = categorical_shape(data)?
            .or_else(|| indexing::shape(data))
            .ok_or_else(|| fail(function, "source data has no array shape"))?;
        if axis >= shape.len() {
            return Err(fail(
                function,
                "IterationDimension exceeds the source array rank",
            ));
        }
        Ok(Self { data, shape, axis })
    }

    /// Slices of `data` along zero-based `axis` (a 4-D image array uses 3).
    pub(crate) fn over(data: &'a Value, axis: usize, function: &str) -> BuiltinResult<Self> {
        let mut shape = categorical_shape(data)?
            .or_else(|| indexing::shape(data))
            .ok_or_else(|| fail(function, "source data has no array shape"))?;
        if shape.len() <= axis {
            shape.resize(axis + 1, 1);
        }
        Ok(Self { data, shape, axis })
    }

    pub(crate) fn count(&self) -> usize {
        self.shape[self.axis]
    }

    fn rows(
        &self,
        range: std::ops::Range<usize>,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<Value> {
        if crate::builtins::table::is_categorical_operand(self.data) {
            let (plan, mut codes) =
                crate::builtins::table::categorical_concat_codes(std::slice::from_ref(self.data))?;
            let codes = codes
                .pop()
                .ok_or_else(|| fail("read", "missing categorical codes"))?;
            let subset = ArraySlices::over(&codes, 0, "read")?.rows(range, runtime)?;
            return crate::builtins::table::categorical_concat_finish(plan, subset);
        }
        let rank = self.shape.len().max(2);
        let mut selectors = vec![SliceSelector::Colon; rank];
        selectors[0] = SliceSelector::Indices(range.map(|i| i + 1).collect::<Vec<_>>().into());
        let plan = plan::build_index_plan_in_context(runtime, &selectors, rank, &self.shape)?;
        indexing::read_with_plan_in_context(Some(runtime), self.data.clone(), &plan)
    }

    pub(crate) fn select(
        &self,
        indices: &[u64],
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Vec<Value>> {
        // Categorical data: slice the category codes, then rebuild a
        // categorical with the same categories and flags.
        if crate::builtins::table::is_categorical_operand(self.data) {
            let (_, codes) =
                crate::builtins::table::categorical_concat_codes(std::slice::from_ref(self.data))?;
            let codes = codes
                .into_iter()
                .next()
                .ok_or_else(|| fail("next", "categorical source has no codes"))?;
            let sliced = ArraySlices {
                data: &codes,
                shape: self.shape.clone(),
                axis: self.axis,
            }
            .select(indices, runtime)?;
            return sliced
                .into_iter()
                .map(|codes| {
                    let (plan, _) = crate::builtins::table::categorical_concat_codes(
                        std::slice::from_ref(self.data),
                    )?;
                    crate::builtins::table::categorical_concat_finish(plan, codes)
                })
                .collect();
        }
        let rank = self.shape.len().max(2);
        let mut selectors = vec![SliceSelector::Colon; rank];
        let mut observations = Vec::new();
        observations
            .try_reserve_exact(indices.len())
            .map_err(|error| fail("next", error))?;
        for &index in indices {
            let index = usize::try_from(index)
                .ok()
                .filter(|&index| index < self.count())
                .ok_or_else(|| fail("next", "stored observation index is not in the source"))?;
            selectors[self.axis] = SliceSelector::Scalar(index + 1);
            let plan = match runtime {
                Some(runtime) => {
                    plan::build_index_plan_in_context(runtime, &selectors, rank, &self.shape)?
                }
                None => plan::build_index_plan(&selectors, rank, &self.shape)?,
            };
            let observation =
                indexing::read_with_plan_in_context(runtime, self.data.clone(), &plan)?;
            let observation = match observation {
                Value::Cell(cell) if cell.data().len() == 1 => cell.data()[0].clone(),
                observation => observation,
            };
            observations.push(observation);
        }
        Ok(observations)
    }
}

/// The array size of categorical data (the size of its code array); `None`
/// for other values.
fn categorical_shape(data: &Value) -> BuiltinResult<Option<Vec<usize>>> {
    if !crate::builtins::table::is_categorical_operand(data) {
        return Ok(None);
    }
    let (_, codes) = crate::builtins::table::categorical_concat_codes(std::slice::from_ref(data))?;
    Ok(codes.first().and_then(indexing::shape))
}

pub(super) async fn access(
    runtime: Option<&RuntimeContext>,
    ds: &Value,
    function: &'static str,
    outputs: usize,
) -> BuiltinResult<Value> {
    let runtime = runtime.ok_or_else(|| fail(function, "expected an active session"))?;
    let Value::Object(object) = ds else {
        return Err(fail(function, "expected an array datastore"));
    };
    let slices = ArraySlices::admit(ds, function)?;
    let cursor = object
        .observation_cursor()
        .ok_or_else(|| unsupported_source(function, "array datastore has no active cursor"))?;
    let error = |cause| {
        fail(
            function,
            format!("array datastore cursor unavailable ({cause:?})"),
        )
    };
    let transaction = cursor.begin(&runtime.session_lease()).map_err(error)?;
    let original = transaction.source().cloned().unwrap_or_default();
    let start = if function == "preview" {
        0
    } else {
        transaction.position().0
    };
    match function {
        "hasdata" => return Ok(Value::Bool(start < slices.count())),
        "reset" => {
            transaction.reset(original).map_err(error)?;
            return Ok(Value::output_list(Vec::new()));
        }
        _ => {}
    }
    if start >= slices.count() {
        return Err(super::no_more_data());
    }
    let property = |name| {
        object
            .property(name)
            .ok_or_else(|| fail(function, "incomplete descriptor"))
    };
    let size = if function == "preview" {
        8
    } else {
        positive_usize(property("ReadSize")?, function, "ReadSize")?
    };
    let end = start.saturating_add(size).min(slices.count());
    let data = if scalar_text(property("OutputType")?, function)? == "same" {
        slices.rows(start..end, runtime)?
    } else {
        let indices = (start..end).map(|i| i as u64).collect::<Vec<_>>();
        super::cell(slices.select(&indices, Some(runtime))?, end - start, 1)?
    };
    let result = if outputs == 2 {
        let info = super::call(Some(runtime), "struct", &[]).await?;
        super::finish(vec![data, info], outputs)
    } else {
        data
    };
    if function == "read" {
        transaction.advance(original, (end, 0)).map_err(error)?;
    }
    Ok(result)
}
