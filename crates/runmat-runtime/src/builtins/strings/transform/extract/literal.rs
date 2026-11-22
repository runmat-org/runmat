//! Count a literal match stream and publish one shared matched-text owner.
use super::*;
use crate::builtins::common::character_output::{self, CharacterBuildErrors};
use crate::context::host_allocation::HostAllocationPlan;
use runmat_value::{
    ExactArrayInitializationError, ExactArrayStorage, OutputListStorage, SharedShape, Utf16CodeUnit,
};

/// The same result geometry used by ordinary pattern extraction. Keeping the
/// dimensions lazy avoids an unadmitted temporary shape vector in finite calls.
pub(super) struct ResultShape<'a> {
    source: &'a [usize],
    len: usize,
    width: usize,
    prefix: usize,
    cell_output: bool,
}
impl<'a> ResultShape<'a> {
    pub(super) fn new(text: &TextArray<'a>, width: usize, cell_output: bool) -> Self {
        let mut prefix = text.shape.len();
        while prefix > 1 && text.shape[prefix - 1] == 1 {
            prefix -= 1;
        }
        Self {
            source: text.shape,
            len: text.len,
            width,
            prefix,
            cell_output,
        }
    }
    fn rank(&self) -> usize {
        if self.len == 0 {
            self.source.len().max(if self.cell_output { 2 } else { 0 })
        } else if self.len == 1 {
            2
        } else {
            self.prefix + 1
        }
    }
    fn dimension(&self, axis: usize) -> usize {
        if self.len == 0 {
            match (self.cell_output, self.source) {
                (true, []) => 0,
                (true, [length]) => [1, *length][axis],
                _ => self.source[axis],
            }
        } else if self.len == 1 {
            if axis == 0 {
                self.width
            } else {
                1
            }
        } else if axis == self.prefix {
            self.width
        } else {
            self.source[axis]
        }
    }
    pub(super) fn to_vec(&self) -> Vec<usize> {
        (0..self.rank()).map(|axis| self.dimension(axis)).collect()
    }

    fn plan<T>(
        &self,
        size: usize,
        runtime: Option<&RuntimeContext>,
    ) -> BuiltinResult<HostAllocationPlan> {
        let failed = |cause| text_match::allocation(NAME, runtime, cause);
        let physical = ExactArrayStorage::<T>::requested_bytes(size)
            .map_err(|cause| failed(cause.into()))?
            .checked_add(
                SharedShape::requested_bytes_for_rank(self.rank())
                    .map_err(|cause| failed(cause.into()))?,
            )
            .ok_or_else(|| failed(HostAllocationError::Overflow))?;
        let retained = HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(physical).map_err(|_| failed(HostAllocationError::Overflow))?,
            usize::from(size != 0) + 1,
        )
        .map_err(failed)?;
        HostAllocationPlan::new(0, retained).map_err(failed)
    }

    fn admitted(
        &self,
        runtime: &RuntimeContext,
        receipt: &HostAllocationReceipt,
    ) -> BuiltinResult<SharedShape> {
        let failed = |cause| allocation(runtime, cause);
        receipt
            .with_output_construction(runtime, |permit| {
                let mut output = SharedShape::begin_exact(self.rank(), permit)
                    .map_err(|cause| failed(cause.into()))?;
                for axis in 0..self.rank() {
                    if axis.is_multiple_of(256) {
                        receipt.checkpoint(runtime).map_err(failed)?;
                    }
                    output
                        .try_push(self.dimension(axis))
                        .map_err(|_| invalid("result rank exceeded admission"))?;
                }
                output
                    .try_finish()
                    .map_err(|_| invalid("result rank did not fill admission"))
            })
            .map_err(failed)?
    }
}

pub(super) async fn extract(
    text: &TextArray<'_>,
    matcher: &mut Matcher<'_>,
    cell_output: bool,
    runtime: Option<&RuntimeContext>,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    let mut width = None;
    for index in 0..text.len {
        let subject = text
            .at_selected(index, work)?
            .ok_or_else(|| invalid("pattern extraction from missing text is not supported"))?;
        let mut count = 0usize;
        matcher
            .visit(subject.as_str(), work, |_| {
                count = count
                    .checked_add(1)
                    .ok_or_else(|| invalid("match count exceeds platform limits"))?;
                Ok(())
            })
            .await?;
        if width.is_some_and(|width| width != count) {
            return Err(invalid(
                "pattern extraction requires the same number of matches in each element",
            ));
        }
        width = Some(count);
        work.checkpoint(1).await?;
    }
    let Matcher::Literal(literal) = matcher else {
        unreachable!("literal dispatch")
    };
    let width = width.unwrap_or(0);
    let size = text
        .len
        .checked_mul(width)
        .ok_or_else(|| invalid("match array size exceeds platform limits"))?;
    let shape = ResultShape::new(text, width, cell_output);
    if cell_output {
        return cells(
            literal.as_ref().map(|text| text.as_str()),
            shape,
            size,
            runtime,
            work,
        )
        .await;
    }
    // All literal matches have exactly this value. One exact UTF8 owner is
    // shared by every output slot, rather than copied once per occurrence.
    let matched = if size == 0 {
        None
    } else {
        let literal = literal.as_ref().expect("a match has a present literal");
        Some(StringElement::Text(crate::call::argument_text::copy_str(
            literal.as_str(),
            runtime,
        )?))
    };
    if text.len == 1 && width == 1 {
        let matched = matched.expect("one literal match");
        if !matched.has_retained_claim() && matched.capacity() != 0 {
            require_unbounded_workspace(
                runtime,
                NAME,
                "host allocation policy changed during literal text construction",
            )?;
        }
        return Ok(Value::String(matched));
    }
    let failed = |cause| text_match::allocation(NAME, runtime, cause);
    let receipt = work.admit(shape.plan::<StringElement>(size, runtime)?)?;
    let result = if let Some(receipt) = receipt {
        let runtime = runtime.expect("managed result has explicit context");
        let shape = shape.admitted(runtime, &receipt)?;
        let data = receipt
            .with_output_construction(runtime, |permit| {
                ExactArrayStorage::try_initialize(size, permit, |index| {
                    if index % 256 == 0 {
                        receipt.checkpoint(runtime).map_err(failed)?;
                    }
                    Ok(matched
                        .as_ref()
                        .expect("nonempty result has matched text")
                        .clone())
                })
            })
            .map_err(failed)?
            .map_err(|cause| match cause {
                ExactArrayInitializationError::Allocation(cause) => failed(cause.into()),
                ExactArrayInitializationError::Element(cause) => cause,
            })?;
        let result = StringArray::from_admitted(data, shape).map_err(|detail| invalid(&detail))?;
        receipt.checkpoint(runtime).map_err(failed)?;
        result
    } else {
        require_unbounded_workspace(
            runtime,
            NAME,
            "literal result assembly requires unrestricted workspace without an admission receipt",
        )?;
        let mut values = reserved(size)?;
        for _ in 0..size {
            values.push(matched.as_ref().expect("nonempty matches").clone());
        }
        let output = StringArray::from_elements_unbounded(values, shape.to_vec())
            .map_err(|detail| invalid(&detail))?;
        require_unbounded_workspace(
            runtime,
            NAME,
            "host allocation policy changed during literal result construction",
        )?;
        output
    };
    Ok(Value::StringArray(result))
}

async fn cells(
    matched: Option<&str>,
    shape: ResultShape<'_>,
    size: usize,
    runtime: Option<&RuntimeContext>,
    work: &mut Work<'_>,
) -> BuiltinResult<Value> {
    let receipt = work.admit(shape.plan::<Value>(size, runtime)?)?;
    let matched = if size == 0 {
        None
    } else {
        Some(matched.ok_or_else(|| invalid("nonempty matches require a present literal"))?)
    };
    let result = if let (Some(receipt), Some(runtime)) = (receipt, runtime) {
        let failed = |cause| allocation(runtime, cause);
        let child = if let Some(text) = matched {
            // Check the selected invocation while measuring the one shared row.
            let mut length = 0;
            for (index, unit) in text.chars().enumerate() {
                if index.is_multiple_of(256) {
                    work.checkpoint(256).await?;
                }
                length += unit.len_utf16();
            }
            let captured = work
                .captured_host_allocation()?
                .ok_or_else(|| failed(HostAllocationError::MissingManagedOwner))?;
            let value = character_output::build_captured(
                runtime,
                captured,
                2,
                length,
                0,
                |axis| Ok([1, length][axis]),
                |data, _, receipt| {
                    for (index, (slot, unit)) in
                        data.iter_mut().zip(text.encode_utf16()).enumerate()
                    {
                        if index.is_multiple_of(256) {
                            receipt.checkpoint(runtime).map_err(failed)?;
                        }
                        *slot = Utf16CodeUnit::from_raw(unit);
                    }
                    Ok(())
                },
                CharacterBuildErrors {
                    admission: allocation,
                    invalid: |detail| invalid(&detail),
                },
            )?;
            Some(Value::CharArray(value))
        } else {
            None
        };
        let shape = shape.admitted(runtime, &receipt)?;
        let data = receipt
            .with_output_construction(runtime, |permit| {
                OutputListStorage::try_initialize(size, permit, |index| {
                    if index.is_multiple_of(256) {
                        receipt.checkpoint(runtime).map_err(failed)?;
                    }
                    Ok(child
                        .as_ref()
                        .expect("nonempty matches have a child")
                        .clone())
                })
            })
            .map_err(failed)?
            .map_err(|cause| match cause {
                ExactArrayInitializationError::Allocation(cause) => failed(cause.into()),
                ExactArrayInitializationError::Element(cause) => cause,
            })?;
        let result = CellArray::from_admitted(data, shape).map_err(|detail| invalid(&detail))?;
        receipt.checkpoint(runtime).map_err(failed)?;
        result
    } else {
        require_unbounded_workspace(
            runtime,
            NAME,
            "cell output requires a selected allocation receipt",
        )?;
        let mut values = reserved(size)?;
        if let Some(text) = matched {
            let child = Value::CharArray(CharArray::new_row(text));
            for index in 0..size {
                if index.is_multiple_of(256) {
                    work.checkpoint(256).await?;
                }
                values.push(child.clone());
            }
        }
        require_unbounded_workspace(
            runtime,
            NAME,
            "host allocation policy changed during cell extraction",
        )?;
        CellArray::from_column_major(values, shape.to_vec()).map_err(|detail| invalid(&detail))?
    };
    work.check()?;
    Ok(Value::Cell(result))
}
