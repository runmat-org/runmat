use std::cell::RefCell;
use std::ffi::c_void;
use std::rc::Rc;

use runmat_value::Value;

use crate::{NativeLibraryMetadata, NativePointer, NativeScalar, NativeType, PointerOwnership};

use super::arguments::{owned_pointee, PointeeSlot};
use super::outputs::decode_pointee;
use super::InvocationError;

/// Stable, typed storage owned by a RunMat session for use with native pointer
/// arguments. Its address is never exposed as a numerical value.
pub struct NativePointerResource {
    pointee: NativeType,
    ownership: PointerOwnership,
    storage: Rc<RefCell<Option<PointeeSlot>>>,
    offset: usize,
    view_shape: RefCell<Option<Vec<usize>>>,
}

impl std::fmt::Debug for NativePointerResource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativePointerResource")
            .field("pointee", &self.pointee)
            .field("ownership", &self.ownership)
            .finish_non_exhaustive()
    }
}

impl NativePointerResource {
    pub fn new(
        pointee: NativeType,
        initial_value: &Value,
        metadata: &NativeLibraryMetadata,
    ) -> Result<Self, InvocationError> {
        let storage = owned_pointee(&pointee, initial_value, metadata).map_err(|message| {
            InvocationError::Argument {
                symbol: "libpointer".into(),
                argument: 2,
                name: "initial_value".into(),
                message,
            }
        })?;
        Ok(Self {
            pointee,
            ownership: PointerOwnership::CallerOwned,
            storage: Rc::new(RefCell::new(Some(storage))),
            offset: 0,
            view_shape: RefCell::new(None),
        })
    }

    pub fn null(pointee: NativeType) -> Self {
        Self {
            pointee,
            ownership: PointerOwnership::CallerOwned,
            storage: Rc::new(RefCell::new(None)),
            offset: 0,
            view_shape: RefCell::new(None),
        }
    }

    pub fn pointee(&self) -> &NativeType {
        &self.pointee
    }

    pub fn ownership(&self) -> PointerOwnership {
        self.ownership
    }

    pub fn is_null(&self) -> bool {
        self.storage.borrow().is_none()
    }

    /// Keep the backing allocation live, even if the original variable is cleared.
    pub fn offset_by(&self, displacement: isize) -> Result<Self, InvocationError> {
        let storage = self.storage.borrow();
        let Some(PointeeSlot::Array { storage, .. }) = storage.as_ref() else {
            return Err(pointer_output_error(
                "pointer arithmetic requires a numeric array",
            ));
        };
        let offset = self
            .offset
            .checked_add_signed(displacement)
            .filter(|i| *i < storage.len())
            .ok_or_else(|| pointer_output_error("pointer offset is outside the allocation"))?;
        Ok(Self {
            pointee: self.pointee.clone(),
            ownership: self.ownership,
            storage: Rc::clone(&self.storage),
            offset,
            view_shape: RefCell::new(Some(vec![1, 1])),
        })
    }

    pub fn set_view_shape(&self, shape: Vec<usize>) -> Result<(), InvocationError> {
        let storage = self.storage.borrow();
        let Some(PointeeSlot::Array { storage, .. }) = storage.as_ref() else {
            return Err(pointer_output_error(
                "pointer view requires a numeric array",
            ));
        };
        let count = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d));
        if shape.is_empty() || !matches!(count,Some(n) if n>0 && n<=storage.len()-self.offset) {
            return Err(pointer_output_error("pointer view exceeds the allocation"));
        }
        *self.view_shape.borrow_mut() = Some(shape);
        Ok(())
    }

    pub fn value(&self, metadata: &NativeLibraryMetadata) -> Result<Value, InvocationError> {
        let storage = self.storage.borrow();
        let Some(storage) = storage.as_ref() else {
            return Ok(Value::Tensor(
                runmat_value::Tensor::new(Vec::new(), vec![0, 0])
                    .expect("empty pointer value has a valid shape"),
            ));
        };
        if let (Some(shape), PointeeSlot::Array { storage, .. }) =
            (self.view_shape.borrow().as_ref(), storage)
        {
            let count = shape.iter().product::<usize>();
            let mut out = runmat_value::NumericStorage::zeros(storage.numeric_dtype(), count);
            for i in 0..count {
                let value = storage
                    .value_at(self.offset + i)
                    .ok_or_else(|| pointer_output_error("pointer index outside allocation"))?;
                out.set_value(i, value).map_err(pointer_output_error)?;
            }
            return runmat_value::Tensor::from_numeric_storage(out, shape.clone())
                .map(Value::Tensor)
                .map_err(pointer_output_error);
        }
        decode_pointee("libpointer", &self.pointee, storage, metadata).map_err(|message| {
            InvocationError::Output {
                symbol: "libpointer".into(),
                message,
            }
        })
    }

    pub fn set_value(
        &self,
        value: &Value,
        metadata: &NativeLibraryMetadata,
    ) -> Result<(), InvocationError> {
        let replacement = owned_pointee(&self.pointee, value, metadata).map_err(|message| {
            InvocationError::Argument {
                symbol: "libpointer".into(),
                argument: 2,
                name: "value".into(),
                message,
            }
        })?;
        let mut storage = self.storage.borrow_mut();
        if let Some(storage) = storage.as_mut() {
            if let (Some(shape), PointeeSlot::Array { storage, .. }) =
                (self.view_shape.borrow().as_ref(), &mut *storage)
            {
                let count = shape.iter().product::<usize>();
                match replacement {
                    PointeeSlot::Array {
                        storage: source, ..
                    } if source.len() == count => {
                        for i in 0..count {
                            storage
                                .set_value(
                                    self.offset + i,
                                    source.value_at(i).expect("validated element count"),
                                )
                                .map_err(pointer_output_error)?;
                        }
                    }
                    PointeeSlot::Scalar(slot) if count == 1 => {
                        let NativeType::Scalar { scalar } = &self.pointee else {
                            return Err(pointer_output_error("expected scalar pointer"));
                        };
                        let typed = super::arguments::scalar_slot_value(*scalar, &slot);
                        let value = super::arguments::numeric_scalar(&typed)
                            .map_err(pointer_output_error)?;
                        storage
                            .set_value(self.offset, value)
                            .map_err(pointer_output_error)?;
                    }
                    _ => {
                        return Err(pointer_output_error(
                            "replacement size differs from pointer view",
                        ))
                    }
                }
                return Ok(());
            }
            replace_storage(storage, replacement).map_err(|message| InvocationError::Argument {
                symbol: "libpointer".into(),
                argument: 2,
                name: "value".into(),
                message,
            })
        } else {
            *storage = Some(replacement);
            Ok(())
        }
    }

    pub(super) fn address(&self) -> *mut c_void {
        let mut storage = self.storage.borrow_mut();
        let Some(slot) = storage.as_mut() else {
            return std::ptr::null_mut();
        };
        // Only checked numeric views can have nonzero offsets. Replacements
        // preserve the element type and the allocation length.
        let bytes = match slot {
            PointeeSlot::Array { storage, .. } => self.offset * storage.numeric_dtype().byte_size(),
            _ => 0,
        };
        slot.address().wrapping_byte_add(bytes)
    }
}

/// Copy a caller-declared view of an opaque native pointer into a RunMat
/// value. The copy is bounded and keeps raw memory access inside this crate.
pub fn copy_pointer_value(
    pointer: &NativePointer,
    pointee: &NativeType,
    shape: &[usize],
    metadata: &NativeLibraryMetadata,
) -> Result<Value, InvocationError> {
    const MAX_COPY_BYTES: usize = 512 * 1024 * 1024;

    if shape.is_empty() || shape.contains(&0) {
        return Err(pointer_output_error(
            "pointer views require one or more positive dimensions",
        ));
    }
    let element_count = shape
        .iter()
        .try_fold(1usize, |count, dimension| count.checked_mul(*dimension));
    let Some(element_count) = element_count else {
        return Err(pointer_output_error(
            "pointer view dimensions overflow usize",
        ));
    };
    if pointer.is_null() {
        return Err(pointer_output_error(
            "a null pointer cannot be copied into a nonempty value",
        ));
    }

    match pointee {
        NativeType::Scalar { scalar }
        | NativeType::Enumeration {
            storage: scalar, ..
        } => copy_scalar_pointer(pointer, *scalar, element_count, shape, MAX_COPY_BYTES),
        NativeType::Structure { .. } if element_count == 1 => {
            let (size, _) = super::abi::type_layout("lib.pointer", pointee, metadata)?;
            if size > MAX_COPY_BYTES {
                return Err(pointer_output_error("pointer view exceeds the copy limit"));
            }
            let bytes = copy_address(pointer, size);
            super::outputs::decode_pointer_structure(pointee, &bytes, metadata)
        }
        NativeType::Structure { .. } => Err(pointer_output_error(
            "arrays of structures require an explicit prepared copy contract",
        )),
        _ => Err(pointer_output_error(
            "pointer view type is not supported for direct copying",
        )),
    }
}

fn copy_scalar_pointer(
    pointer: &NativePointer,
    scalar: NativeScalar,
    element_count: usize,
    shape: &[usize],
    max_bytes: usize,
) -> Result<Value, InvocationError> {
    macro_rules! copy_numeric {
        ($native:ty, $variant:ident) => {{
            let byte_len = element_count
                .checked_mul(std::mem::size_of::<$native>())
                .ok_or_else(|| pointer_output_error("pointer view byte length overflowed"))?;
            if byte_len > max_bytes {
                return Err(pointer_output_error("pointer view exceeds the copy limit"));
            }
            let bytes = copy_address(pointer, byte_len);
            let values = bytes
                .chunks_exact(std::mem::size_of::<$native>())
                .map(|bytes| <$native>::from_ne_bytes(bytes.try_into().expect("exact chunk")))
                .collect::<Vec<_>>();
            let tensor = runmat_value::Tensor::from_numeric_storage(
                runmat_value::NumericStorage::$variant(values),
                shape.to_vec(),
            )
            .map_err(pointer_output_error)?;
            Ok(Value::Tensor(tensor))
        }};
    }

    match scalar {
        NativeScalar::Bool => {
            let bytes = copy_address(pointer, element_count);
            let logical = runmat_value::LogicalArray::new(
                bytes
                    .into_iter()
                    .map(|value| u8::from(value != 0))
                    .collect::<Vec<_>>(),
                shape.to_vec(),
            )
            .map_err(pointer_output_error)?;
            Ok(Value::LogicalArray(logical))
        }
        NativeScalar::Char | NativeScalar::SignedChar | NativeScalar::I8 => {
            copy_numeric!(i8, I8)
        }
        NativeScalar::UnsignedChar | NativeScalar::U8 => copy_numeric!(u8, U8),
        NativeScalar::Short | NativeScalar::I16 => copy_numeric!(i16, I16),
        NativeScalar::UnsignedShort | NativeScalar::U16 => copy_numeric!(u16, U16),
        NativeScalar::Int | NativeScalar::I32 => copy_numeric!(i32, I32),
        NativeScalar::UnsignedInt | NativeScalar::U32 => copy_numeric!(u32, U32),
        NativeScalar::Long => match std::mem::size_of::<std::ffi::c_long>() {
            4 => copy_numeric!(i32, I32),
            8 => copy_numeric!(i64, I64),
            _ => Err(pointer_output_error("unsupported C long width")),
        },
        NativeScalar::UnsignedLong => match std::mem::size_of::<std::ffi::c_ulong>() {
            4 => copy_numeric!(u32, U32),
            8 => copy_numeric!(u64, U64),
            _ => Err(pointer_output_error("unsupported C unsigned long width")),
        },
        NativeScalar::LongLong | NativeScalar::I64 => copy_numeric!(i64, I64),
        NativeScalar::UnsignedLongLong | NativeScalar::U64 => copy_numeric!(u64, U64),
        NativeScalar::Isize => {
            let byte_len = element_count
                .checked_mul(std::mem::size_of::<isize>())
                .ok_or_else(|| pointer_output_error("pointer view byte length overflowed"))?;
            if byte_len > max_bytes {
                return Err(pointer_output_error("pointer view exceeds the copy limit"));
            }
            let bytes = copy_address(pointer, byte_len);
            let values = bytes
                .chunks_exact(std::mem::size_of::<isize>())
                .map(|bytes| isize::from_ne_bytes(bytes.try_into().expect("exact chunk")) as i64)
                .collect();
            runmat_value::Tensor::from_numeric_storage(
                runmat_value::NumericStorage::I64(values),
                shape.to_vec(),
            )
            .map(Value::Tensor)
            .map_err(pointer_output_error)
        }
        NativeScalar::Usize => {
            let byte_len = element_count
                .checked_mul(std::mem::size_of::<usize>())
                .ok_or_else(|| pointer_output_error("pointer view byte length overflowed"))?;
            if byte_len > max_bytes {
                return Err(pointer_output_error("pointer view exceeds the copy limit"));
            }
            let bytes = copy_address(pointer, byte_len);
            let values = bytes
                .chunks_exact(std::mem::size_of::<usize>())
                .map(|bytes| usize::from_ne_bytes(bytes.try_into().expect("exact chunk")) as u64)
                .collect();
            runmat_value::Tensor::from_numeric_storage(
                runmat_value::NumericStorage::U64(values),
                shape.to_vec(),
            )
            .map(Value::Tensor)
            .map_err(pointer_output_error)
        }
        NativeScalar::F32 => copy_numeric!(f32, F32),
        NativeScalar::F64 => copy_numeric!(f64, F64),
    }
}

fn copy_address(pointer: &NativePointer, byte_len: usize) -> Vec<u8> {
    // SAFETY: `setdatatype` is an explicit caller assertion that the native
    // address is valid for the requested type and dimensions. The caller has
    // already checked a bounded, nonzero byte length. Native execution is
    // isolated by default so an invalid external pointer cannot corrupt the
    // driver process.
    unsafe { std::slice::from_raw_parts(pointer.address().cast::<u8>(), byte_len).to_vec() }
}

fn pointer_output_error(message: impl Into<String>) -> InvocationError {
    InvocationError::Output {
        symbol: "lib.pointer".into(),
        message: message.into(),
    }
}

fn replace_storage(current: &mut PointeeSlot, replacement: PointeeSlot) -> Result<(), String> {
    match (current, replacement) {
        (PointeeSlot::Scalar(current), PointeeSlot::Scalar(replacement))
            if std::mem::discriminant(current) == std::mem::discriminant(&replacement) =>
        {
            *current = replacement;
            Ok(())
        }
        (
            PointeeSlot::Array { storage, shape, .. },
            PointeeSlot::Array {
                storage: replacement,
                shape: replacement_shape,
                ..
            },
        ) if *shape == replacement_shape => replace_numeric_storage(storage, replacement),
        (PointeeSlot::Bytes(bytes), PointeeSlot::Bytes(replacement))
            if bytes.len() == replacement.len() =>
        {
            bytes.copy_from_slice(&replacement);
            Ok(())
        }
        (PointeeSlot::Structure(storage), PointeeSlot::Structure(replacement))
            if storage.bytes().len() == replacement.bytes().len() =>
        {
            storage.bytes_mut().copy_from_slice(replacement.bytes());
            Ok(())
        }
        _ => Err("replacement value changes the pointer type, shape, or allocation size".into()),
    }
}

fn replace_numeric_storage(
    current: &mut runmat_value::HostNumericBuffer,
    replacement: runmat_value::HostNumericBuffer,
) -> Result<(), String> {
    current.copy_from_same_type(&replacement)
}

#[derive(Debug)]
enum PointerBindingTarget<'pointer> {
    Resource(&'pointer NativePointerResource),
    Opaque(&'pointer NativePointer),
}

#[derive(Debug)]
pub struct PointerBinding<'pointer> {
    pub argument_index: usize,
    target: PointerBindingTarget<'pointer>,
}

impl<'pointer> PointerBinding<'pointer> {
    pub fn resource(argument_index: usize, pointer: &'pointer NativePointerResource) -> Self {
        Self {
            argument_index,
            target: PointerBindingTarget::Resource(pointer),
        }
    }

    pub fn opaque(argument_index: usize, pointer: &'pointer NativePointer) -> Self {
        Self {
            argument_index,
            target: PointerBindingTarget::Opaque(pointer),
        }
    }

    pub(super) fn pointee(&self) -> &NativeType {
        match self.target {
            PointerBindingTarget::Resource(pointer) => pointer.pointee(),
            PointerBindingTarget::Opaque(pointer) => &pointer.pointee,
        }
    }

    pub(super) fn address(&self) -> *mut c_void {
        match self.target {
            PointerBindingTarget::Resource(pointer) => pointer.address(),
            PointerBindingTarget::Opaque(pointer) => pointer.address(),
        }
    }
}
