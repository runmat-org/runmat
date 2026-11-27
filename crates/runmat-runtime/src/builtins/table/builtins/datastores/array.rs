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
            return Err(unsupported_source(function, "expected an arrayDatastore source"));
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
        if !matches!(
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
        ) {
            return Err(unsupported_source(
                function,
                "arrayDatastore payload must be a host numeric, logical, text, or cell array",
            ));
        }
        let shape = indexing::shape(data)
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
        let mut shape = indexing::shape(data)
            .ok_or_else(|| fail(function, "source data has no array shape"))?;
        if shape.len() <= axis {
            shape.resize(axis + 1, 1);
        }
        Ok(Self { data, shape, axis })
    }

    pub(crate) fn count(&self) -> usize {
        self.shape[self.axis]
    }

    pub(crate) fn select(
        &self,
        indices: &[u64],
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<Vec<Value>> {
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

