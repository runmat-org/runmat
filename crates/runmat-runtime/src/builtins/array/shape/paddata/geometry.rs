use super::controls::{Options, Pattern, Sizes};
use super::*;
use crate::context::host_allocation::{
    CapturedHostAllocation, HostAllocationPlan, HostTypedWorkspace,
};
#[derive(Clone, Copy)]
struct ShapeSource<'a>(&'a [usize]);
impl<'a> ShapeSource<'a> {
    fn shape(self) -> &'a [usize] {
        self.0
    }
    fn extent(self, axis: usize) -> usize {
        if self.0.len() == 1 {
            if axis == 1 {
                self.0[0]
            } else {
                1
            }
        } else {
            self.0.get(axis).copied().unwrap_or(1)
        }
    }
}
pub(super) struct Plan<'a> {
    source: &'a [usize],
    exact_metadata: Option<HostTypedWorkspace<usize>>,
    ordinary_metadata: Option<Vec<usize>>,
    pub(super) receipt: Option<HostAllocationReceipt>,
    owner: Option<CapturedHostAllocation>,
    pub(super) count: usize,
    rank: usize,
    pattern: Pattern,
}
impl Plan<'_> {
    fn metadata(&self) -> &[usize] {
        match &self.exact_metadata {
            Some(value) => value.as_slice(),
            None => self.ordinary_metadata.as_ref().expect("ordinary geometry"),
        }
    }
    pub(super) fn shape(&self) -> &[usize] {
        &self.metadata()[..self.rank]
    }
    pub(super) fn checkpoint(&self, runtime: Option<&RuntimeContext>) -> BuiltinResult<()> {
        check_owner(runtime, self.owner.as_ref())?;
        check(runtime, self.receipt.as_ref())
    }
    pub(super) async fn source_index(
        &self,
        runtime: Option<&RuntimeContext>,
        index: usize,
        budget: &mut Option<crate::execution::CpuCooperationBudget>,
    ) -> BuiltinResult<Option<usize>> {
        let mut remaining = index;
        let mut input = Some(0usize);
        let source = ShapeSource(self.source);
        for axis in 0..self.rank {
            self.checkpoint(runtime)?;
            let coordinate = remaining % self.shape()[axis];
            remaining /= self.shape()[axis];
            if let Some(position) = mapped(
                coordinate,
                self.metadata()[2 * self.rank + axis],
                source.extent(axis),
                self.pattern,
            ) {
                input = input.map(|input| input + position * self.metadata()[self.rank + axis]);
            } else {
                input = None;
            }
            if let Some(budget) = budget {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            self.checkpoint(runtime)?;
        }
        Ok(input)
    }
}
pub(super) async fn prepare<'a>(
    runtime: Option<&RuntimeContext>,
    source_shape: &'a [usize],
    source_len: usize,
    target: &Value,
    options: Options<'_>,
    quote: impl FnOnce(usize, usize) -> Result<u64, HostAllocationError>,
) -> BuiltinResult<Option<Plan<'a>>> {
    let source = ShapeSource(source_shape);
    let sizes = Sizes::new(target)?;
    let dimensions = options.dimension.map(Sizes::new).transpose()?;
    if dimensions.is_some_and(|dimensions| dimensions.len() != sizes.len()) {
        return Err(invalid(
            "Dimension and m must have the same number of elements",
        ));
    }
    let owner = runtime
        .map(CapturedHostAllocation::capture)
        .transpose()
        .map_err(|cause| allocation(runtime, cause))?;
    let authority = || check_owner(runtime, owner.as_ref());
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for control in [Some(sizes), dimensions].into_iter().flatten() {
        let mut nonunit = 0usize;
        for (axis, &extent) in control.shape().iter().enumerate() {
            authority()?;
            nonunit += usize::from(extent > 1);
            if nonunit > 1 || (axis >= 2 && extent != 1) {
                return Err(invalid("sizes and dimensions must be vectors"));
            }
            if let Some(budget) = &mut budget {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|error| error.into_runtime_error_in_context(runtime))?;
            }
            authority()?;
        }
    }
    let source_rank = source.shape().len().max(2);
    let mut rank = source_rank;
    let mut first_nonunit = None;
    let mut source_length = Some(1usize);
    for (axis, &extent) in source.shape().iter().enumerate() {
        authority()?;
        if first_nonunit.is_none() && extent != 1 {
            first_nonunit = Some(axis);
        }
        source_length = if extent == 0 {
            Some(0)
        } else {
            source_length.and_then(|count| count.checked_mul(extent))
        };
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    if source_length != Some(source_len) {
        return Err(invalid("input shape disagrees with its storage"));
    }
    // Rank-one retained data is a row in this runtime, but a physical
    // one-element row still has no non-singleton MATLAB dimension.
    let auto_axis =
        first_nonunit.map_or(0, |axis| if source.shape().len() == 1 { 1 } else { axis });
    let mut changed = false;
    let mut trailing_product = Some(1usize);
    for index in 0..sizes.len() {
        authority()?;
        let target = sizes.at(index)?;
        let axis = selected_axis(sizes.len(), dimensions, auto_axis, index)?;
        if target > source.extent(axis) {
            changed = true;
            rank = rank.max(
                axis.checked_add(1)
                    .ok_or_else(|| invalid("dimension rank overflow"))?,
            );
            if axis >= source_rank {
                trailing_product = trailing_product.and_then(|product| product.checked_mul(target));
            }
        }
        if let Some(dimensions) = dimensions {
            for previous in 0..index {
                if dimensions.at(previous)? == axis + 1 {
                    return Err(invalid("Dimension cannot contain repeated dimensions"));
                }
                if let Some(budget) = &mut budget {
                    budget
                        .checkpoint(1)
                        .await
                        .map_err(|error| error.into_runtime_error_in_context(runtime))?;
                }
                authority()?;
            }
        }
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    if !changed {
        authority()?;
        return Ok(None);
    }
    let metadata_len = rank
        .checked_mul(3)
        .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
    let scratch = HostTypedWorkspace::<usize>::quoted_bytes(metadata_len)
        .map_err(|cause| allocation(runtime, cause))?;
    // Implicit singleton axes do not contribute to the extent product. Only
    // explicitly growing trailing axes can change it. Never walk the full
    // result rank until the result geometry and its backing are admitted.
    let mut count = trailing_product;
    for axis in 0..source_rank {
        let extent = output_extent(
            runtime,
            source,
            sizes,
            dimensions,
            auto_axis,
            axis,
            &mut budget,
            &authority,
        )
        .await?;
        count = if extent == 0 {
            Some(0)
        } else {
            count.and_then(|count| count.checked_mul(extent))
        };
    }
    let count = count.ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
    let source_empty = source_len == 0;
    if count != 0 && options.pattern != Pattern::Constant && source_empty {
        return Err(invalid(
            "nonconstant patterns cannot extend an empty source axis",
        ));
    }
    let retained = quote(count, rank).map_err(|cause| allocation(runtime, cause))?;
    let plan =
        HostAllocationPlan::new(scratch, retained).map_err(|cause| allocation(runtime, cause))?;
    let receipt = match runtime.zip(owner.as_ref()) {
        Some((runtime, owner)) => owner
            .admit(runtime, plan)
            .map_err(|cause| allocation(Some(runtime), cause))?,
        None => None,
    };
    authority()?;
    let mut exact_metadata = receipt
        .as_ref()
        .map(|receipt| {
            receipt.temporary_typed::<usize>(runtime.expect("receipt has runtime"), metadata_len)
        })
        .transpose()
        .map_err(|cause| allocation(runtime, cause))?;
    let mut ordinary_metadata = if receipt.is_none() {
        let mut metadata = runmat_value::exact_capacity_vec(metadata_len)
            .map_err(|cause| allocation(runtime, cause.into()))?;
        metadata.resize(metadata_len, 0);
        Some(metadata)
    } else {
        None
    };
    let metadata = match &mut exact_metadata {
        Some(metadata) => metadata.as_mut_slice(),
        None => ordinary_metadata
            .as_mut()
            .expect("ordinary metadata")
            .as_mut_slice(),
    };
    let (shape, rest) = metadata.split_at_mut(rank);
    let (strides, offsets) = rest.split_at_mut(rank);
    let mut stride = usize::from(!source_empty);
    for axis in 0..rank {
        let extent = source.extent(axis);
        shape[axis] = extent;
        check(runtime, receipt.as_ref())?;
        strides[axis] = stride;
        stride = stride
            .checked_mul(extent)
            .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
        cooperate(runtime, &mut budget, &authority).await?;
    }
    for index in 0..sizes.len() {
        let axis = selected_axis(sizes.len(), dimensions, auto_axis, index)?;
        let target = sizes.at(index)?;
        if target > source.extent(axis) {
            shape[axis] = target;
            offsets[axis] = options.side.leading_count(target - source.extent(axis));
        }
        cooperate(runtime, &mut budget, &authority).await?;
    }
    check(runtime, receipt.as_ref())?;
    Ok(Some(Plan {
        source: source_shape,
        exact_metadata,
        ordinary_metadata,
        receipt,
        owner,
        count,
        rank,
        pattern: options.pattern,
    }))
}

fn check_owner(
    runtime: Option<&RuntimeContext>,
    owner: Option<&CapturedHostAllocation>,
) -> BuiltinResult<()> {
    match (runtime, owner) {
        (Some(runtime), Some(owner)) => owner
            .check(runtime)
            .map_err(|cause| allocation(Some(runtime), cause)),
        (None, None) => Ok(()),
        _ => Err(allocation(runtime, HostAllocationError::StaleAuthority)),
    }
}

fn selected_axis(
    count: usize,
    dimensions: Option<Sizes<'_>>,
    auto_axis: usize,
    index: usize,
) -> BuiltinResult<usize> {
    match dimensions {
        Some(dimensions) => dimensions
            .at(index)?
            .checked_sub(1)
            .ok_or_else(|| invalid("Dimension must contain positive integers")),
        None if count == 1 => Ok(auto_axis),
        None => Ok(index),
    }
}

async fn cooperate(
    runtime: Option<&RuntimeContext>,
    budget: &mut Option<crate::execution::CpuCooperationBudget>,
    authority: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    if let Some(budget) = budget {
        budget
            .checkpoint(1)
            .await
            .map_err(|error| error.into_runtime_error_in_context(runtime))?;
    }
    authority()
}

/// Signed coordinates use i128 so every platform-sized extent and doubled
/// reflection period remain representable without truncation or abs overflow.
fn mapped(coordinate: usize, leading: usize, extent: usize, pattern: Pattern) -> Option<usize> {
    let position = coordinate as i128 - leading as i128;
    let length = extent as i128;
    if position >= 0 && position < length {
        return Some(position as usize);
    }
    if pattern == Pattern::Constant || extent == 0 {
        return None;
    }
    Some(match pattern {
        Pattern::Edge => position.clamp(0, length - 1) as usize,
        Pattern::Circular => position.rem_euclid(length) as usize,
        Pattern::Flip => {
            let phase = position.rem_euclid(2 * length);
            (if phase < length {
                phase
            } else {
                2 * length - 1 - phase
            }) as usize
        }
        Pattern::Reflect if extent == 1 => 0,
        Pattern::Reflect => {
            let period = 2 * (length - 1);
            let phase = position.rem_euclid(period);
            (if phase < length {
                phase
            } else {
                period - phase
            }) as usize
        }
        Pattern::Constant => unreachable!(),
    })
}

async fn output_extent(
    runtime: Option<&RuntimeContext>,
    source: ShapeSource<'_>,
    sizes: Sizes<'_>,
    dimensions: Option<Sizes<'_>>,
    auto_axis: usize,
    axis: usize,
    budget: &mut Option<crate::execution::CpuCooperationBudget>,
    authority: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<usize> {
    let mut extent = source.extent(axis);
    for index in 0..sizes.len() {
        authority()?;
        let selected = selected_axis(sizes.len(), dimensions, auto_axis, index)?;
        if selected == axis {
            extent = extent.max(sizes.at(index)?);
        }
        if let Some(budget) = budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    Ok(extent)
}
