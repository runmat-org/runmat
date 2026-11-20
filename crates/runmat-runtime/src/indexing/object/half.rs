//! Typed numeric projection for the intrinsic half object.

use crate::{
    context::RuntimeContext,
    indexing::{
        plan::{
            self,
            admission::{self, Owner},
            IndexPlan,
        },
        selectors::SliceSelector,
    },
    runtime_error::semantic_error,
    RuntimeError,
};
use runmat_value::{ExactHostNumericAllocationError, HalfArray, SharedShape, Value};

pub(crate) fn payload(value: &Value) -> Option<&HalfArray> {
    match value {
        Value::Object(object) => object.half_array(),
        _ => None,
    }
}

pub(super) fn read(
    context: Option<&RuntimeContext>,
    array: &HalfArray,
    plan: &IndexPlan,
) -> Result<Value, RuntimeError> {
    let owner = Owner::new(context)?;
    if plan.base_shape.as_slice() != array.shape()
        || plan
            .output_shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            != Some(plan.indices.len())
    {
        return Err(semantic_error(
            "InvalidIndexSelectorPlan",
            "half index plan does not match source or output geometry",
        ));
    }
    let bounds = || semantic_error("IndexOutOfBounds", "half array index is out of bounds");
    for (ordinal, &index) in plan.indices.iter().enumerate() {
        if ordinal % 4096 == 0 {
            owner.check()?;
        }
        if index as usize >= array.len() {
            return Err(bounds());
        }
    }
    owner.check()?;
    // Reuse a shape allocated by this planner. The borrowed public plan
    // route can also receive an ordinary plan under finite admission.
    let shape = if plan.output_shape.is_admitted() {
        plan.output_shape.clone()
    } else {
        admission::shape(context, plan.output_shape.len(), |i| {
            Ok(plan.output_shape[i])
        })?
    };
    owner.check()?;
    let output = project(context, array, shape, plan.indices.len(), |i| {
        Ok(plan.indices[i] as usize)
    })?;
    owner.check()?;
    Ok(output)
}

pub(in crate::indexing) fn project(
    context: Option<&RuntimeContext>,
    array: &HalfArray,
    shape: SharedShape,
    count: usize,
    position: impl FnMut(usize) -> Result<usize, RuntimeError>,
) -> Result<Value, RuntimeError> {
    let owner = Owner::new(context)?;
    let selected = if let Some(source) = array.as_real_slice() {
        HalfArray::from_shared_real(shape, collect(source, context, &owner, count, position)?)
    } else {
        let source = array.as_complex_slice().expect("complex half payload");
        HalfArray::from_shared_complex(shape, collect(source, context, &owner, count, position)?)
    }
    .map_err(|error| allocation(context, error))?;
    owner.check()?;
    let output = crate::execution::half::issue(context, selected)?;
    owner.check()?;
    Ok(output)
}

fn collect<T: Copy>(
    source: &[T],
    context: Option<&RuntimeContext>,
    owner: &Owner<'_>,
    count: usize,
    mut position: impl FnMut(usize) -> Result<usize, RuntimeError>,
) -> Result<runmat_value::ExactArrayStorage<T>, RuntimeError> {
    admission::array(context, count, |i| {
        if i % 4096 == 0 {
            owner.check()?;
        }
        source
            .get(position(i)?)
            .copied()
            .ok_or_else(|| semantic_error("IndexOutOfBounds", "half array index is out of bounds"))
    })
}

pub(crate) fn read_scalar_indices(
    context: Option<&RuntimeContext>,
    array: &HalfArray,
    len: usize,
    mut index: impl FnMut(usize) -> Result<usize, RuntimeError>,
) -> Result<Value, RuntimeError> {
    if len == 0 {
        return Err(semantic_error(
            "MissingIndex",
            "at least one half array index is required",
        ));
    }
    let owner = Owner::new(context)?;
    let selectors = admission::array(context, len, |i| index(i).map(SliceSelector::Scalar))?;
    owner.check()?;
    let plan = match context {
        Some(runtime) => {
            plan::build_index_plan_in_context(runtime, &selectors, len, array.shape())?
        }
        None => plan::build_index_plan(&selectors, len, array.shape())?,
    };
    owner.check()?;
    read(context, array, &plan)
}

fn allocation(
    context: Option<&RuntimeContext>,
    error: ExactHostNumericAllocationError,
) -> RuntimeError {
    crate::execution::half::allocation(context, error.into())
}
