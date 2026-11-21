//! Project only the immutable top-level paths in the current worker's receipt.

use std::{path::Path, rc::Rc};

use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError,
        HostAllocationPlan,
    },
    CapturedWorkerAttachments, RuntimeContext,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{
    exact_capacity_vec, CellArray, CharArray, ExactArrayInitializationError, ExactArrayStorage,
    ExactHostAllocationPermit, OutputListStorage, SharedShape, Utf16CodeUnit, Value,
};

const MAX_SUFFIX_BYTES: usize = 4096;

#[derive(Clone, Copy)]
pub(crate) enum AttachmentSuffix<'a> {
    Utf8(&'a str),
    Utf16 {
        units: &'a [Utf16CodeUnit],
        bytes: usize,
    },
}

impl<'a> AttachmentSuffix<'a> {
    pub(crate) fn parse(value: &'a Value) -> BuiltinResult<Self> {
        let text = match value {
            Value::String(text) => text.as_str(),
            Value::StringArray(array) if array.data().len() == 1 => array.data()[0].as_str(),
            Value::CharArray(row)
                if row.shape().len() <= 2 && row.rows == 1 && row.data().len() == row.cols =>
            {
                let units = row.data();
                if units.len() > MAX_SUFFIX_BYTES {
                    return Err(invalid_suffix());
                }
                let mut bytes = 0;
                for scalar in char::decode_utf16(units.iter().copied().map(Utf16CodeUnit::raw)) {
                    let scalar = scalar.map_err(|_| invalid_suffix())?;
                    bytes += scalar.len_utf8();
                    if bytes > MAX_SUFFIX_BYTES || scalar == '\0' {
                        return Err(invalid_suffix());
                    }
                }
                return Ok(Self::Utf16 { units, bytes });
            }
            _ => None,
        };
        let text = text
            .filter(|text| text.len() <= MAX_SUFFIX_BYTES && !text.contains('\0'))
            .ok_or_else(invalid_suffix)?;
        Ok(Self::Utf8(text))
    }

    fn matches(self, name: &str) -> bool {
        match self {
            Self::Utf8(text) => name.len().checked_sub(text.len()).is_some_and(|offset| {
                name.as_bytes()[offset..]
                    .iter()
                    .copied()
                    .eq(text
                        .bytes()
                        .map(|byte| if byte == b'\\' { b'/' } else { byte }))
            }),
            Self::Utf16 { units, bytes } => name
                .len()
                .checked_sub(bytes)
                .and_then(|offset| name.get(offset..))
                .is_some_and(|suffix| {
                    suffix
                        .encode_utf16()
                        .eq(units.iter().map(|unit| match unit.raw() {
                            0x5c => 0x2f,
                            raw => raw,
                        }))
                }),
        }
    }
}

pub fn attached_files(context: &RuntimeContext, filename: Option<&str>) -> BuiltinResult<Value> {
    project_attached_files(context, filename.map(AttachmentSuffix::Utf8))
}

pub(crate) fn project_attached_files(
    runtime: &RuntimeContext,
    filename: Option<AttachmentSuffix<'_>>,
) -> BuiltinResult<Value> {
    let attachments = runtime.worker_attachments();
    if attachments.is_none() && runtime.is_worker_attachment_invocation() {
        return Err(missing_root());
    }
    let work = ProjectionOwner {
        runtime,
        allocation: CapturedHostAllocation::capture(runtime)
            .map_err(|error| allocation_error(runtime, error))?,
        attachments: attachments.as_ref(),
    };
    work.check()?;
    let mut quote = OutputQuote::default();
    let output = match (attachments.as_deref(), filename) {
        (None, _) => Output::Char { text: "", rows: 0 },
        (Some(root), None) => Output::Char {
            text: path_text(root.root())?,
            rows: 1,
        },
        (Some(root), Some(suffix)) => {
            let mut first = None;
            let mut count = 0;
            // Inspect only admitted receipt metadata. Count and describe the
            // matches without allocating an argument copy or a path list.
            for entry in root.entries() {
                work.check()?;
                if suffix.matches(&entry.logical_name) {
                    let path = path_text(&entry.destination)?;
                    first.get_or_insert(path);
                    count += 1;
                    quote
                        .char_row(path)
                        .map_err(|error| allocation_error(runtime, error))?;
                }
            }
            if let (1, Some(text)) = (count, first) {
                return work.publish(Output::Char { text, rows: 1 }, quote);
            }
            quote
                .array::<Value>(count)
                .map_err(|error| allocation_error(runtime, error))?;
            return work.publish(
                Output::Cell {
                    root,
                    suffix,
                    count,
                },
                quote,
            );
        }
    };
    if let Output::Char { text, .. } = output {
        quote
            .char_row(text)
            .map_err(|error| allocation_error(runtime, error))?;
    }
    work.publish(output, quote)
}

struct ProjectionOwner<'a> {
    runtime: &'a RuntimeContext,
    allocation: CapturedHostAllocation,
    attachments: Option<&'a Rc<CapturedWorkerAttachments>>,
}

impl ProjectionOwner<'_> {
    fn check(&self) -> BuiltinResult<()> {
        self.allocation
            .check(self.runtime)
            .map_err(|error| allocation_error(self.runtime, error))?;
        match (self.attachments, self.runtime.worker_attachments()) {
            (Some(selected), Some(current)) if Rc::ptr_eq(selected, &current) => Ok(()),
            (None, None) if !self.runtime.is_worker_attachment_invocation() => Ok(()),
            _ => Err(missing_root()),
        }
    }

    fn publish(&self, output: Output<'_>, quote: OutputQuote) -> BuiltinResult<Value> {
        self.check()?;
        let plan = quote
            .plan()
            .map_err(|error| allocation_error(self.runtime, error))?;
        let receipt = self
            .allocation
            .admit(self.runtime, plan)
            .map_err(|error| allocation_error(self.runtime, error))?;
        self.check()?;
        let value = match receipt {
            Some(receipt) => receipt
                .with_output_construction(self.runtime, |permit| {
                    output.construct(self, Some(permit))
                })
                .map_err(|error| allocation_error(self.runtime, error))??,
            None => output.construct(self, None)?,
        };
        self.check()?;
        Ok(value)
    }
}

enum Output<'a> {
    Char {
        text: &'a str,
        rows: usize,
    },
    Cell {
        root: &'a CapturedWorkerAttachments,
        suffix: AttachmentSuffix<'a>,
        count: usize,
    },
}

impl Output<'_> {
    fn construct(
        self,
        work: &ProjectionOwner<'_>,
        permit: Option<&dyn ExactHostAllocationPermit>,
    ) -> BuiltinResult<Value> {
        let (root, suffix, count) = match self {
            Self::Char { text, rows } => return character(work.runtime, text, rows, permit),
            Self::Cell {
                root,
                suffix,
                count,
            } => (root, suffix, count),
        };
        let shape = [usize::from(count != 0), count];
        let mut entries = root.entries().iter();
        let mut next_path = |_: usize| {
            for entry in entries.by_ref() {
                work.check()?;
                if suffix.matches(&entry.logical_name) {
                    return character(work.runtime, path_text(&entry.destination)?, 1, permit);
                }
            }
            Err(missing_root())
        };
        let cell = if let Some(permit) = permit {
            let shape = SharedShape::new_admitted_from_slice(&shape, permit)
                .map_err(|error| allocation_error(work.runtime, error.into()))?;
            let data = OutputListStorage::try_initialize(count, permit, next_path)
                .map_err(|error| initialization_error(work.runtime, error))?;
            CellArray::from_admitted(data, shape)
        } else {
            let mut values = exact_capacity_vec(count)
                .map_err(|error| allocation_error(work.runtime, error.into()))?;
            for index in 0..count {
                values.push(next_path(index)?);
            }
            CellArray::new(values, shape[0], shape[1])
        };
        cell.map(Value::Cell)
            .map_err(|cause| crate::build_runtime_error(cause).build())
    }
}

#[derive(Default)]
struct OutputQuote {
    bytes: u64,
    claims: usize,
}

impl OutputQuote {
    fn char_row(&mut self, text: &str) -> Result<(), HostAllocationError> {
        self.array::<Utf16CodeUnit>(text.encode_utf16().count())
    }

    fn array<T>(&mut self, count: usize) -> Result<(), HostAllocationError> {
        let bytes = ExactArrayStorage::<T>::requested_bytes(count)?
            .checked_add(SharedShape::requested_bytes_for_rank(2)?)
            .ok_or(HostAllocationError::Overflow)?;
        self.bytes = self
            .bytes
            .checked_add(u64::try_from(bytes).map_err(|_| HostAllocationError::Overflow)?)
            .ok_or(HostAllocationError::Overflow)?;
        self.claims = self
            .claims
            .checked_add(1 + usize::from(count != 0))
            .ok_or(HostAllocationError::Overflow)?;
        Ok(())
    }

    fn plan(self) -> Result<HostAllocationPlan, HostAllocationError> {
        HostAllocationPlan::new(
            0,
            HostAllocationPlan::retained_exact_output_bytes(self.bytes, self.claims)?,
        )
    }
}

fn character(
    runtime: &RuntimeContext,
    text: &str,
    rows: usize,
    permit: Option<&dyn ExactHostAllocationPermit>,
) -> BuiltinResult<Value> {
    let value = if let Some(permit) = permit {
        let count = text.encode_utf16().count();
        let shape = SharedShape::new_admitted_from_slice(&[rows, count], permit)
            .map_err(|error| allocation_error(runtime, error.into()))?;
        let mut units = text.encode_utf16();
        let data = ExactArrayStorage::try_initialize(count, permit, |_| {
            Ok::<_, RuntimeError>(Utf16CodeUnit::from_raw(
                units.next().expect("quoted UTF-16 length"),
            ))
        })
        .map_err(|error| initialization_error(runtime, error))?;
        CharArray::from_admitted(data, shape)
    } else if rows == 0 {
        CharArray::from_code_units(Vec::new(), 0, 0)
    } else {
        Ok(CharArray::new_row(text))
    };
    value
        .map(Value::CharArray)
        .map_err(|cause| crate::build_runtime_error(cause).build())
}

fn path_text(path: &Path) -> BuiltinResult<&str> {
    path.to_str().ok_or_else(|| {
        crate::runtime_error::semantic_error(
            "RunMat:getAttachedFilesFolder:UnrepresentablePath",
            "the captured worker attachment path cannot be represented as MATLAB text",
        )
    })
}

fn missing_root() -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:getAttachedFilesFolder:AttachmentRootUnavailable",
        "this worker has no captured attachment-root receipt for its exact invocation; program source, foreign-artifact staging and ambient directories are not job attachments",
    )
}

fn invalid_suffix() -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:getAttachedFilesFolder:InvalidInput",
        "filename must be nonmissing scalar text of at most 4096 UTF-8 bytes without NUL",
    )
}

fn initialization_error(
    context: &RuntimeContext,
    error: ExactArrayInitializationError<RuntimeError>,
) -> RuntimeError {
    match error {
        ExactArrayInitializationError::Allocation(error) => allocation_error(context, error.into()),
        ExactArrayInitializationError::Element(error) => error,
    }
}

fn allocation_error(context: &RuntimeContext, error: HostAllocationError) -> RuntimeError {
    host_allocation_runtime_error(
        Some(context),
        "RunMat:getAttachedFilesFolder:Output",
        "getAttachedFilesFolder attachment path output",
        error,
    )
}
