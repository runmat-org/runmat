use super::controls::{Options, Pattern, Side, Sizes};
use super::*;
use crate::context::host_allocation::{HostAllocationPlan, HostTypedWorkspace};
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
    let owner = HostAllocationReceipt::capture_owner(runtime)
        .map_err(|cause| allocation(runtime, cause))?;
    let authority = || match &owner {
        Some(owner) => owner
            .check(runtime.expect("owner has runtime"))
            .map_err(|cause| allocation(runtime, cause)),
        None => check(runtime, None),
    };
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    for control in [Some(sizes), dimensions].into_iter().flatten() {
        let mut nonunit = 0usize;
        for &extent in control.shape() {
            authority()?;
            nonunit += usize::from(extent > 1);
            if nonunit > 1 {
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
    let mut rank = source.shape().len().max(2);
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
    let mut auto_axis = 0;
    if sizes.len() == 1 && dimensions.is_none() {
        auto_axis = first_nonunit.unwrap_or(0);
        if source.shape().len() == 1 {
            auto_axis = 1;
        }
    }
    for index in 0..sizes.len() {
        authority()?;
        sizes.at(index)?;
        let axis = match dimensions {
            Some(dimensions) => dimensions
                .at(index)?
                .checked_sub(1)
                .ok_or_else(|| invalid("Dimension must contain positive integers"))?,
            None if sizes.len() == 1 => auto_axis,
            None => index,
        };
        rank = rank.max(
            axis.checked_add(1)
                .ok_or_else(|| invalid("dimension rank overflow"))?,
        );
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
    let metadata_len = rank
        .checked_mul(3)
        .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
    let scratch = HostTypedWorkspace::<usize>::quoted_bytes(metadata_len)
        .map_err(|cause| allocation(runtime, cause))?;
    let mut changed = false;
    let mut has_zero = false;
    for axis in 0..rank {
        authority()?;
        let size = output_extent(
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
        changed |= size != source.extent(axis);
        has_zero |= size == 0;
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(1)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
        authority()?;
    }
    if !changed {
        return Ok(None);
    }
    let mut count = usize::from(!has_zero);
    if !has_zero {
        for axis in 0..rank {
            count = count
                .checked_mul(
                    output_extent(
                        runtime,
                        source,
                        sizes,
                        dimensions,
                        auto_axis,
                        axis,
                        &mut budget,
                        &authority,
                    )
                    .await?,
                )
                .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
        }
    }
    if count != 0
        && options.pattern != Pattern::Constant
        && (0..rank).any(|axis| source.extent(axis) == 0)
    {
        return Err(invalid(
            "nonconstant patterns cannot extend an empty source axis",
        ));
    }
    let retained = quote(count, rank).map_err(|cause| allocation(runtime, cause))?;
    let receipt = HostAllocationReceipt::admit(
        runtime,
        HostAllocationPlan::new(scratch, retained).map_err(|cause| allocation(runtime, cause))?,
    )
    .map_err(|cause| allocation(runtime, cause))?;
    authority()?;
    let mut exact_metadata = receipt
        .as_ref()
        .map(|receipt| {
            receipt.temporary_typed::<usize>(runtime.expect("receipt has runtime"), metadata_len)
        })
        .transpose()
        .map_err(|cause| allocation(runtime, cause))?;
    let mut ordinary_metadata = if receipt.is_none() {
        Some(vec![0usize; metadata_len])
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
    let source_empty = (0..rank).any(|axis| source.extent(axis) == 0);
    let mut stride = usize::from(!source_empty);
    for axis in 0..rank {
        shape[axis] = output_extent(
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
        check(runtime, receipt.as_ref())?;
        strides[axis] = stride;
        stride = stride
            .checked_mul(source.extent(axis))
            .ok_or_else(|| allocation(runtime, HostAllocationError::Overflow))?;
        let extra = shape[axis] - source.extent(axis);
        offsets[axis] = match options.side {
            Side::Trailing => 0,
            Side::Leading => extra,
            Side::Both => extra / 2,
        };
    }
    check(runtime, receipt.as_ref())?;
    Ok(Some(Plan {
        source: source_shape,
        exact_metadata,
        ordinary_metadata,
        receipt,
        count,
        rank,
        pattern: options.pattern,
    }))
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
        let selected = match dimensions {
            Some(dimensions) => dimensions.at(index)? - 1,
            None if sizes.len() == 1 => auto_axis,
            None => index,
        };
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
