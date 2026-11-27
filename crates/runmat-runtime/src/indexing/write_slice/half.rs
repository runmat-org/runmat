//! Binary16 stores over the existing dense selector, layout and growth rules.

use super::{
    checked_assignment_element_count, dense_delete_dimensions, growth::Relocation, mex,
    numeric_delete::Deletion, rhs_shape::AssignmentRhsLayout, IndexPlan,
};
use crate::{
    context::RuntimeContext,
    indexing::plan::admission::{self, Owner},
    RuntimeError,
};
use runmat_value::{
    Binary16, ComplexElement, ExactArrayStorage, HalfArray, HalfArraySource, Value,
};

pub(in crate::indexing) fn assign(
    context: Option<&RuntimeContext>,
    array: &HalfArray,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Option<Value>, RuntimeError> {
    let owner = Owner::new(context)?;
    let input = HalfArraySource::select(rhs).map_err(|_| {
        mex(
            "InvalidSliceAssignmentRhs",
            "half assignment requires a supported dense numeric or logical input",
        )
    })?;
    let layout = if plan.dims == 1 {
        AssignmentRhsLayout::linear(input.len(), plan.indices.len())?
    } else {
        AssignmentRhsLayout::multidimensional(input.shape(), input.len(), &plan.selection_lengths)?
    };
    if plan.dims == 0
        || plan.dims != plan.selection_lengths.len()
        || layout.count() != plan.indices.len()
    {
        return Err(invalid_plan());
    }
    owner.check()?;
    if plan.indices.is_empty() {
        return Ok(None);
    }
    let count = checked_assignment_element_count(&plan.base_shape)?;
    if count < array.len() || plan.base_shape.is_empty() && !array.shape().is_empty() {
        return Err(invalid_plan());
    }
    for (ordinal, &position) in plan.indices.iter().enumerate() {
        if ordinal.is_multiple_of(4096) {
            owner.check()?;
        }
        if position as usize >= count {
            return Err(invalid_plan());
        }
    }
    let relocation = if array.shape() == plan.base_shape.as_slice() {
        Relocation::Linear
    } else {
        Relocation::new(context, array.shape(), array.len(), &plan.base_shape)?
    };
    owner.check()?;
    let shape = if plan.base_shape.is_admitted() {
        plan.base_shape.clone()
    } else {
        admission::shape(context, plan.base_shape.len(), |axis| {
            Ok(plan.base_shape[axis])
        })?
    };
    let store = Store {
        context,
        owner: &owner,
        plan,
        count,
        relocation,
        layout,
    };
    let output = if array.is_real() && input.is_real() {
        let source = array.as_real_slice().expect("real half backing");
        HalfArray::from_shared_real(
            shape,
            store.apply(
                source.len(),
                Binary16::ZERO,
                |i| source[i],
                |i| input.real_at(i),
            )?,
        )
    } else {
        let zero = Binary16::ZERO;
        HalfArray::from_shared_complex(
            shape,
            store.apply(
                array.len(),
                ComplexElement(zero, zero),
                |i| {
                    if let Some(source) = array.as_complex_slice() {
                        source[i]
                    } else {
                        ComplexElement(array.as_real_slice().expect("real half backing")[i], zero)
                    }
                },
                |i| {
                    if input.is_real() {
                        input.real_at(i).map(|value| ComplexElement(value, zero))
                    } else {
                        input.complex_at(i)
                    }
                },
            )?,
        )
    }
    .map_err(|cause| crate::execution::half::allocation(context, cause.into()))?;
    owner.check()?;
    let result = crate::execution::half::issue(context, output)?;
    owner.check()?;
    Ok(Some(result))
}

struct Store<'a> {
    context: Option<&'a RuntimeContext>,
    owner: &'a Owner<'a>,
    plan: &'a IndexPlan,
    count: usize,
    relocation: Relocation<'a>,
    layout: AssignmentRhsLayout,
}
impl Store<'_> {
    fn apply<T: Copy>(
        &self,
        source_len: usize,
        zero: T,
        source: impl Fn(usize) -> T,
        rhs: impl Fn(usize) -> Option<T>,
    ) -> Result<ExactArrayStorage<T>, RuntimeError> {
        let linear = matches!(&self.relocation, Relocation::Linear);
        let mut values = admission::array(self.context, self.count, |i| {
            if i.is_multiple_of(4096) {
                self.owner.check()?;
            }
            Ok(if linear && i < source_len {
                source(i)
            } else {
                zero
            })
        })?;
        // This is the new, unpublished destination, never an alias of the
        // receiver. Growth and scatter cannot mutate an existing owner.
        let output = values.try_as_mut_slice_unique().ok_or_else(invalid_plan)?;
        if !linear {
            for ordinal in 0..source_len {
                self.owner.check()?;
                let target = self.relocation.position(ordinal);
                *output.get_mut(target).ok_or_else(invalid_plan)? = source(ordinal);
            }
        }
        for (ordinal, &target) in self.plan.indices.iter().enumerate() {
            if ordinal.is_multiple_of(4096) {
                self.owner.check()?;
            }
            output[target as usize] =
                rhs(self.layout.source_index(ordinal)).ok_or_else(invalid_plan)?;
        }
        self.owner.check()?;
        Ok(values)
    }
}

pub(in crate::indexing) fn delete(
    context: Option<&RuntimeContext>,
    array: &HalfArray,
    plan: &IndexPlan,
    rhs: &Value,
) -> Result<Option<Value>, RuntimeError> {
    let owner = Owner::new(context)?;
    if plan.dims != 1 || crate::builtins::common::shape::effective_rank(array.shape()) > 2 {
        return Err(mex(
            "UnsupportedDeletion",
            "half deletion requires one linear subscript into a vector",
        ));
    }
    let (rows, cols) = dense_delete_dimensions(array.shape());
    if !(rows == 1 || cols == 1) {
        return Err(mex(
            "UnsupportedDeletion",
            "half deletion requires one linear subscript into a vector",
        ));
    }
    let Some(deletion) = Deletion::prepare(context, &owner, array.shape(), array.len(), plan, rhs)?
    else {
        owner.check()?;
        return Ok(None);
    };
    let shape = admission::shape(context, 2, |axis| Ok(deletion.shape[axis]))?;
    let selected = crate::indexing::object::half::project(
        context,
        array,
        shape,
        deletion.len,
        deletion.survivors(&owner),
    )?;
    owner.check()?;
    Ok(Some(selected))
}

fn invalid_plan() -> RuntimeError {
    mex(
        "InvalidAssignmentPlan",
        "half assignment plan does not match the selected source and target",
    )
}
