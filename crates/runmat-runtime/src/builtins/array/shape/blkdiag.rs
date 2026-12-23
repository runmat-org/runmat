//! MATLAB-compatible `blkdiag` builtin.
//!
//! `blkdiag` constructs a block diagonal matrix by placing each input on the
//! diagonal and filling off-block entries with the class-appropriate zero.

#[cfg(test)]
use runmat_accelerate_api::HostTensorView;
use runmat_builtins::*;
use runmat_macros::runtime_builtin;
use runmat_value::{
    CharArray, ComplexTensor, IntValue, IntegerComplexStorage, IntegerStorage, LogicalArray,
    NumericDType, NumericScalar, NumericStorage, SparseTensor, Tensor, Value,
};

use crate::builtins::common::gpu_helpers;
use crate::builtins::common::tensor;
use crate::context::host_allocation::{HostAllocationPolicy, HostAllocationReceipt};
use crate::{build_runtime_error, BuiltinResult, RuntimeError};

const BUILTIN_NAME: &str = "blkdiag";

mod managed;

#[runtime_builtin(
    name = "blkdiag",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::array::shape::blkdiag"
)]
async fn blkdiag_builtin(
    context: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    ensure_integer_extensions_enabled(args.view())?;
    let has_gpu = args
        .iter()
        .any(|value| matches!(value, Value::GpuTensor(_)));
    if has_gpu {
        validate_blocks_before_provider(args.view())?;
        return blkdiag_gpu(context.as_ref(), args).await;
    }
    if let Some(context) = context.as_ref() {
        if HostAllocationReceipt::policy(Some(context))
            .map_err(|cause| managed::admission(context, cause))?
            == HostAllocationPolicy::Managed
        {
            if !args.is_empty()
                && args
                    .iter()
                    .all(|value| matches!(value, Value::CharArray(_)))
            {
                return managed::character(context, args.view());
            }
            if args
                .iter()
                .any(|value| matches!(value, Value::SparseTensor(_)))
            {
                if managed::has_nonreal_dense_complex(context, args.view())? {
                    return managed::dense(context, args.view());
                }
                return managed::sparse(context, args.view());
            }
            if args.iter().all(|value| {
                matches!(
                    value,
                    Value::Tensor(_)
                        | Value::ComplexTensor(_)
                        | Value::LogicalArray(_)
                        | Value::Num(_)
                        | Value::Int(_)
                        | Value::Bool(_)
                        | Value::Complex(_, _)
                )
            }) {
                return managed::dense(context, args.view());
            }
        }
    }
    blkdiag_host(args)
}

fn validate_blocks_before_provider(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    let mut rows = 0usize;
    let mut cols = 0usize;
    let has_char = args
        .iter()
        .any(|value| matches!(value, Value::CharArray(_)));
    let mut owner: Option<&dyn runmat_accelerate_api::AccelProvider> = None;
    for value in args {
        let shape = match value {
            Value::Tensor(tensor) => matrix_dims_from_shape(tensor.shape()),
            Value::ComplexTensor(tensor) => matrix_dims_from_shape(tensor.shape()),
            Value::LogicalArray(array) => matrix_dims_from_shape(&array.shape),
            Value::GpuTensor(handle) => {
                let provider =
                    runmat_accelerate_api::provider_for_handle(handle).ok_or_else(|| {
                        error_with_detail(
                            &BLKDIAG_ERROR_GPU,
                            "resident block has no owning provider",
                        )
                    })?;
                if owner.is_some_and(|first| {
                    !runmat_accelerate_api::same_provider_instance(first, provider)
                }) {
                    return Err(error_with_detail(
                        &BLKDIAG_ERROR_GPU,
                        "resident blocks belong to different providers",
                    ));
                }
                owner = Some(provider);
                matrix_dims_from_shape(handle.shape())
            }
            Value::SparseTensor(array) => Some((array.rows, array.cols)),
            Value::CharArray(array) => Some((array.rows, array.cols)),
            Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::Complex(_, _) => Some((1, 1)),
            _ => None,
        };
        let (height, width) = shape.ok_or_else(|| {
            error_with_detail(
                &BLKDIAG_ERROR_INVALID_INPUT,
                "unsupported block class or matrix shape",
            )
        })?;
        if has_char && !matches!(value, Value::CharArray(_)) {
            return Err(error_with_detail(
                &BLKDIAG_ERROR_INVALID_INPUT,
                "character blocks cannot be mixed with non-character blocks",
            ));
        }
        rows = rows.checked_add(height).ok_or_else(size_overflow)?;
        cols = cols.checked_add(width).ok_or_else(size_overflow)?;
    }
    Ok(())
}

fn ensure_integer_extensions_enabled(
    args: crate::call::FunctionArgumentView<'_>,
) -> BuiltinResult<()> {
    if args.iter().any(
        |value| matches!(value, Value::SparseTensor(sparse) if sparse.integer_storage().is_some()),
    ) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &BLKDIAG_SPARSE_INTEGER_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    if args.iter().any(
        |value| matches!(value, Value::ComplexTensor(tensor) if tensor.integer_storage().is_some()),
    ) {
        crate::compatibility::ensure_builtin_extension_enabled(
            &BLKDIAG_COMPLEX_INTEGER_EXTENSION,
            BUILTIN_NAME,
        )?;
    }
    Ok(())
}

async fn blkdiag_gpu(
    context: Option<&crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    let provider = args
        .iter()
        .find_map(|value| match value {
            Value::GpuTensor(handle) => runmat_accelerate_api::provider_for_handle(handle),
            _ => None,
        })
        .ok_or_else(|| {
            error_with_detail(&BLKDIAG_ERROR_GPU, "no acceleration provider is registered")
        })?;
    let gathered = args
        .try_map_preserving_roots_async(args.len(), context, |index| {
            let value = &args[index];
            async move {
                gpu_helpers::gather_value_async(value).await.map_err(|err| {
                    build_runtime_error(format!("blkdiag: gpuArray gather failed: {err}"))
                        .with_builtin(BUILTIN_NAME)
                        .with_identifier(
                            BLKDIAG_ERROR_GPU
                                .identifier
                                .expect("declared GPU identifier"),
                        )
                        .with_source(err)
                        .build()
                })
            }
        })
        .await?;
    let host = blkdiag_host(gathered)?;
    upload_gpu_result(provider, host)
}

fn blkdiag_host(args: crate::call::BuiltinArguments) -> BuiltinResult<Value> {
    if args.is_empty() {
        let tensor = Tensor::new(Vec::new(), vec![0, 0])
            .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))?;
        return Ok(Value::Tensor(tensor));
    }

    if let Some(result) = assemble_typed_complex_integer_blocks(args.view()) {
        return result;
    }
    if let Some(result) = assemble_typed_integer_sparse_blocks(args.view()) {
        return result;
    }
    if let Some(result) = assemble_typed_integer_blocks(args.view()) {
        return result;
    }

    let mut blocks = Vec::with_capacity(args.len());
    for value in args {
        blocks.push(Block::from_value(value)?);
    }
    assemble_blocks(blocks)
}

/// Assemble typed integer sparse blocks without reconstructing their stored values through f64.
///
/// Once a typed sparse input selects sparse output, every block must retain the same integer class until mixed-class sparse promotion has a MATLAB-validated policy.
fn assemble_typed_integer_sparse_blocks(
    args: crate::call::FunctionArgumentView<'_>,
) -> Option<BuiltinResult<Value>> {
    if !args.iter().any(
        |value| matches!(value, Value::SparseTensor(sparse) if sparse.integer_storage().is_some()),
    ) {
        return None;
    }

    struct IntegerSparseBlock {
        rows: usize,
        cols: usize,
        col_ptrs: Vec<usize>,
        row_indices: Vec<usize>,
        values: Vec<IntValue>,
    }

    let mut prototype: Option<IntegerStorage> = None;
    let mut blocks = Vec::with_capacity(args.len());
    for value in args {
        let (rows, cols, col_ptrs, row_indices, values, storage) = match value {
            Value::SparseTensor(sparse) => {
                let Some(storage) = sparse.integer_storage() else {
                    return Some(Err(error_with_detail(
                        &BLKDIAG_ERROR_INVALID_INPUT,
                        "blkdiag: typed sparse integer blocks require every input to use the same integer class",
                    )));
                };
                (
                    sparse.rows,
                    sparse.cols,
                    sparse.col_ptrs.to_vec(),
                    sparse.row_indices.to_vec(),
                    storage.exact_values(),
                    storage.clone(),
                )
            }
            Value::Tensor(tensor) => {
                let Some(storage) = tensor.integer_storage() else {
                    return Some(Err(error_with_detail(
                        &BLKDIAG_ERROR_INVALID_INPUT,
                        "blkdiag: typed sparse integer blocks require every input to use the same integer class",
                    )));
                };
                let (rows, cols) = match matrix_dims_from_shape(tensor.shape()) {
                    Some(dims) => dims,
                    None => return Some(Err(validate_matrix_shape(tensor.shape()).unwrap_err())),
                };
                let source = storage.exact_values();
                let mut col_ptrs = Vec::with_capacity(cols + 1);
                let mut row_indices = Vec::new();
                let mut values = Vec::new();
                col_ptrs.push(0);
                for col in 0..cols {
                    for row in 0..rows {
                        let value = source[row + col * rows].clone();
                        if !value.is_zero() {
                            row_indices.push(row);
                            values.push(value);
                        }
                    }
                    col_ptrs.push(values.len());
                }
                (rows, cols, col_ptrs, row_indices, values, storage.clone())
            }
            Value::Int(value) => {
                let storage = IntegerStorage::from_scalar(value.clone());
                let values: Vec<IntValue> = (!value.is_zero())
                    .then(|| value.clone())
                    .into_iter()
                    .collect();
                let row_indices = (!value.is_zero()).then_some(0).into_iter().collect();
                let col_ptrs = vec![0, values.len()];
                (1, 1, col_ptrs, row_indices, values, storage)
            }
            _ => {
                return Some(Err(error_with_detail(
                    &BLKDIAG_ERROR_INVALID_INPUT,
                    "blkdiag: typed sparse integer blocks require every input to use the same integer class",
                )));
            }
        };

        if let Some(existing) = prototype.as_ref() {
            if existing.numeric_dtype() != storage.numeric_dtype() {
                return Some(Err(error_with_detail(
                    &BLKDIAG_ERROR_INVALID_INPUT,
                    "blkdiag: typed sparse integer blocks require every input to use the same integer class",
                )));
            }
        } else {
            prototype = Some(storage);
        }
        blocks.push(IntegerSparseBlock {
            rows,
            cols,
            col_ptrs,
            row_indices,
            values,
        });
    }

    let prototype = prototype.expect("typed sparse input establishes an integer class");
    let (rows, cols) = match blocks
        .iter()
        .try_fold((0usize, 0usize), |(rows, cols), block| {
            Some((rows.checked_add(block.rows)?, cols.checked_add(block.cols)?))
        }) {
        Some(dims) => dims,
        None => return Some(Err(size_overflow())),
    };
    let mut col_ptrs = Vec::with_capacity(cols.saturating_add(1));
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs.push(0);
    let mut row_offset = 0usize;
    for block in blocks {
        for col in 0..block.cols {
            for index in block.col_ptrs[col]..block.col_ptrs[col + 1] {
                row_indices.push(row_offset + block.row_indices[index]);
                values.push(block.values[index].clone());
            }
            col_ptrs.push(values.len());
        }
        row_offset += block.rows;
    }
    let storage = match prototype.from_exact_values_like(values) {
        Ok(storage) => storage,
        Err(detail) => return Some(Err(error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))),
    };
    Some(
        SparseTensor::new_integer(rows, cols, col_ptrs, row_indices, storage)
            .map(Value::SparseTensor)
            .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail)),
    )
}

/// Assemble dense real/logical blocks in the class of the first integer block.
///
/// MATLAB's public matrix-combination rules make the first integer class dominant over
/// unlike integers, floating classes, and logical values. Integer sources remain exact and
/// all other values use destination-class assignment conversion.
fn assemble_typed_integer_blocks(
    args: crate::call::FunctionArgumentView<'_>,
) -> Option<BuiltinResult<Value>> {
    if args.iter().any(|value| {
        matches!(
            value,
            Value::SparseTensor(_)
                | Value::Complex(_, _)
                | Value::ComplexTensor(_)
                | Value::CharArray(_)
        )
    }) {
        return None;
    }

    let prototype = args.iter().find_map(|value| match value {
        Value::Tensor(tensor) => tensor.integer_storage().cloned(),
        Value::Int(value) => Some(IntegerStorage::from_scalar(value.clone())),
        _ => None,
    })?;

    enum DenseIntegerBlock<'a> {
        Tensor(&'a Tensor),
        Scalar(NumericScalar),
        Logical(&'a LogicalArray),
    }
    const SCALAR_SHAPE: [usize; 2] = [1, 1];

    impl DenseIntegerBlock<'_> {
        fn shape(&self) -> &[usize] {
            match self {
                Self::Tensor(tensor) => tensor.shape(),
                Self::Scalar(_) => &SCALAR_SHAPE,
                Self::Logical(array) => &array.shape,
            }
        }

        fn value_at(&self, index: usize) -> Option<NumericScalar> {
            match self {
                Self::Tensor(tensor) => tensor.numeric_value_at(index),
                Self::Scalar(value) => (index == 0).then_some(*value),
                Self::Logical(array) => array
                    .data
                    .get(index)
                    .copied()
                    .map(|value| NumericScalar::F64(f64::from(value))),
            }
        }
    }

    let mut blocks = Vec::with_capacity(args.len());
    for value in args {
        let block = match value {
            Value::Tensor(tensor) => DenseIntegerBlock::Tensor(tensor),
            Value::Num(value) => DenseIntegerBlock::Scalar(NumericScalar::F64(*value)),
            Value::Int(value) => DenseIntegerBlock::Scalar(NumericScalar::from(value.clone())),
            Value::Bool(value) => {
                DenseIntegerBlock::Scalar(NumericScalar::F64(if *value { 1.0 } else { 0.0 }))
            }
            Value::LogicalArray(array) => DenseIntegerBlock::Logical(array),
            _ => {
                return Some(Err(error_with_detail(
                    &BLKDIAG_ERROR_INVALID_INPUT,
                    "blkdiag: integer-dominant blocks must be real numeric or logical matrices",
                )))
            }
        };
        if let Err(error) = validate_matrix_shape(block.shape()) {
            return Some(Err(error));
        }
        blocks.push(block);
    }

    let (rows, cols) = match blocks
        .iter()
        .try_fold((0usize, 0usize), |(rows, cols), block| {
            let (block_rows, block_cols) = matrix_dims_from_shape(block.shape())?;
            Some((rows.checked_add(block_rows)?, cols.checked_add(block_cols)?))
        }) {
        Some(dims) => dims,
        None => return Some(Err(size_overflow())),
    };
    let len = match checked_len(rows, cols) {
        Ok(len) => len,
        Err(error) => return Some(Err(error)),
    };
    let storage = prototype.zeros_like(len);
    let mut output = match Tensor::new_integer(storage, vec![rows, cols]) {
        Ok(output) => output,
        Err(detail) => return Some(Err(error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))),
    };
    let mut row_offset = 0usize;
    let mut col_offset = 0usize;
    for block in blocks {
        let (block_rows, block_cols) =
            matrix_dims_from_shape(block.shape()).expect("integer block shape was checked above");
        for col in 0..block_cols {
            for row in 0..block_rows {
                let src = row + col * block_rows;
                let dst = (row_offset + row) + (col_offset + col) * rows;
                let Some(value) = block.value_at(src) else {
                    return Some(Err(error_with_detail(
                        &BLKDIAG_ERROR_INVALID_INPUT,
                        "blkdiag: block storage does not match its shape",
                    )));
                };
                if let Err(detail) = output.set_numeric_assignment_at(dst, value) {
                    return Some(Err(error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail)));
                }
            }
        }
        row_offset += block_rows;
        col_offset += block_cols;
    }
    Some(Ok(Value::Tensor(output)))
}

/// Assemble same-class complex integer blocks without consulting the lossy f64 mirror.
///
/// MATLAB does not permit complex integer arithmetic. `blkdiag` is a structural operation,
/// however, so same-class typed-complex inputs retain their paired integer components and the
/// off-diagonal elements are class-correct zeroes. Mixed representations need their own
/// conversion policy and are rejected before the legacy floating-point assembly path.
fn assemble_typed_complex_integer_blocks(
    args: crate::call::FunctionArgumentView<'_>,
) -> Option<BuiltinResult<Value>> {
    let has_typed_complex_integer = args.iter().any(
        |value| matches!(value, Value::ComplexTensor(tensor) if tensor.integer_storage().is_some()),
    );
    if !has_typed_complex_integer {
        return None;
    }

    let mut tensors = Vec::with_capacity(args.len());
    let mut prototype: Option<&IntegerComplexStorage> = None;
    for value in args {
        let Value::ComplexTensor(tensor) = value else {
            return Some(Err(error_with_detail(
                &BLKDIAG_ERROR_INVALID_INPUT,
                "typed complex integer blkdiag inputs must all use the same integer class",
            )));
        };
        let Some(storage) = tensor.integer_storage() else {
            return Some(Err(error_with_detail(
                &BLKDIAG_ERROR_INVALID_INPUT,
                "typed complex integer blkdiag inputs must all use the same integer class",
            )));
        };
        if let Some(existing) = prototype {
            if existing.numeric_dtype() != storage.numeric_dtype() {
                return Some(Err(error_with_detail(
                    &BLKDIAG_ERROR_INVALID_INPUT,
                    "typed complex integer blkdiag inputs must all use the same integer class",
                )));
            }
        } else {
            prototype = Some(storage);
        }
        if let Err(error) = validate_matrix_shape(tensor.shape()) {
            return Some(Err(error));
        }
        tensors.push(tensor);
    }

    let prototype = prototype.expect("typed complex input establishes an integer class");
    let rows = match tensors
        .iter()
        .try_fold(0usize, |total, tensor| total.checked_add(tensor.rows()))
    {
        Some(rows) => rows,
        None => return Some(Err(size_overflow())),
    };
    let cols = match tensors
        .iter()
        .try_fold(0usize, |total, tensor| total.checked_add(tensor.cols()))
    {
        Some(cols) => cols,
        None => return Some(Err(size_overflow())),
    };
    let len = match checked_len(rows, cols) {
        Ok(len) => len,
        Err(error) => return Some(Err(error)),
    };
    let mut real = prototype.real().zeros_like(len).exact_values();
    let mut imag = prototype.imag().zeros_like(len).exact_values();
    let mut row_offset = 0usize;
    let mut col_offset = 0usize;
    for tensor in tensors {
        let storage = tensor
            .integer_storage()
            .expect("typed complex input was checked above");
        let source_real = storage.real().exact_values();
        let source_imag = storage.imag().exact_values();
        for col in 0..tensor.cols() {
            for row in 0..tensor.rows() {
                let src = row + col * tensor.rows();
                let dst = (row_offset + row) + (col_offset + col) * rows;
                real[dst] = source_real[src].clone();
                imag[dst] = source_imag[src].clone();
            }
        }
        row_offset += tensor.rows();
        col_offset += tensor.cols();
    }
    let real = match prototype.real().from_exact_values_like(real) {
        Ok(storage) => storage,
        Err(detail) => return Some(Err(error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))),
    };
    let imag = match prototype.imag().from_exact_values_like(imag) {
        Ok(storage) => storage,
        Err(detail) => return Some(Err(error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))),
    };
    let storage = match IntegerComplexStorage::new(real, imag) {
        Ok(storage) => storage,
        Err(detail) => return Some(Err(error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))),
    };
    Some(
        ComplexTensor::new_integer(storage, vec![rows, cols])
            .map(Value::ComplexTensor)
            .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail)),
    )
}

fn assemble_blocks(blocks: Vec<Block>) -> BuiltinResult<Value> {
    let class = OutputClass::for_blocks(&blocks)?;
    match class {
        OutputClass::Char => assemble_char(blocks),
        OutputClass::Complex(dtype) => assemble_complex(blocks, dtype),
        OutputClass::Sparse(dtype) => assemble_sparse(blocks, dtype),
        OutputClass::Logical => assemble_logical(blocks),
        OutputClass::Real(dtype) => assemble_real(blocks, dtype),
    }
}

#[derive(Clone, Debug)]
enum Block {
    Real(Tensor),
    Logical(LogicalArray),
    Complex(ComplexTensor),
    Sparse(SparseTensor),
    Char(CharArray),
}

impl Block {
    fn from_value(value: Value) -> BuiltinResult<Self> {
        match value {
            Value::Tensor(tensor) => {
                validate_matrix_shape(tensor.shape())?;
                if tensor.shape().is_empty() {
                    return tensor
                        .reshape(vec![1, 1])
                        .map(Self::Real)
                        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail));
                }
                Ok(Self::Real(tensor))
            }
            Value::Num(value) => Tensor::new(vec![value], vec![1, 1])
                .map(Self::Real)
                .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail)),
            Value::Int(value) => {
                Tensor::new_integer(IntegerStorage::from_scalar(value), vec![1, 1])
                    .map(Self::Real)
                    .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))
            }
            Value::Bool(flag) => LogicalArray::new(vec![if flag { 1 } else { 0 }], vec![1, 1])
                .map(Self::Logical)
                .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail)),
            Value::LogicalArray(array) => {
                validate_matrix_shape(&array.shape)?;
                if array.shape.is_empty() {
                    return LogicalArray::from_host_buffer(array.data, vec![1, 1])
                        .map(Self::Logical)
                        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail));
                }
                Ok(Self::Logical(array))
            }
            Value::Complex(re, im) => ComplexTensor::new(vec![(re, im)], vec![1, 1])
                .map(Self::Complex)
                .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail)),
            Value::ComplexTensor(tensor) => {
                validate_matrix_shape(tensor.shape())?;
                if tensor.shape().is_empty() {
                    return ComplexTensor::new(tensor.materialize_f64(), vec![1, 1])
                        .map(Self::Complex)
                        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail));
                }
                Ok(Self::Complex(tensor))
            }
            Value::SparseTensor(sparse) => Ok(Self::Sparse(sparse)),
            Value::CharArray(chars) => Ok(Self::Char(chars)),
            Value::String(_) | Value::StringArray(_) | Value::Cell(_) => Err(error_with_detail(
                &BLKDIAG_ERROR_INVALID_INPUT,
                "string and cell inputs are not valid blkdiag blocks",
            )),
            Value::GpuTensor(_) => Err(error_with_detail(
                &BLKDIAG_ERROR_INVALID_INPUT,
                "gpuArray values must be handled by the GPU path",
            )),
            other => Err(error_with_detail(
                &BLKDIAG_ERROR_INVALID_INPUT,
                format!(
                    "unsupported input type {__vt_other}",
                    __vt_other = crate::value_text!(other)
                ),
            )),
        }
    }

    fn rows(&self) -> usize {
        match self {
            Self::Real(tensor) => matrix_dims_from_shape(tensor.shape()).map_or(0, |dims| dims.0),
            Self::Logical(array) => matrix_dims_from_shape(&array.shape).map_or(0, |dims| dims.0),
            Self::Complex(tensor) => tensor.rows(),
            Self::Sparse(sparse) => sparse.rows,
            Self::Char(chars) => chars.rows,
        }
    }

    fn cols(&self) -> usize {
        match self {
            Self::Real(tensor) => matrix_dims_from_shape(tensor.shape()).map_or(0, |dims| dims.1),
            Self::Logical(array) => matrix_dims_from_shape(&array.shape).map_or(0, |dims| dims.1),
            Self::Complex(tensor) => tensor.cols(),
            Self::Sparse(sparse) => sparse.cols,
            Self::Char(chars) => chars.cols,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputClass {
    Real(NumericDType),
    Logical,
    Complex(NumericDType),
    Sparse(Option<NumericDType>),
    Char,
}

impl OutputClass {
    fn for_blocks(blocks: &[Block]) -> BuiltinResult<Self> {
        let has_char = blocks.iter().any(|block| matches!(block, Block::Char(_)));
        if has_char {
            for block in blocks {
                if !matches!(block, Block::Char(_)) {
                    return Err(error_with_detail(
                        &BLKDIAG_ERROR_INVALID_INPUT,
                        "char blkdiag inputs cannot be mixed with numeric, logical, complex, or sparse blocks",
                    ));
                }
            }
            return Ok(Self::Char);
        }

        let has_complex = blocks
            .iter()
            .any(|block| matches!(block, Block::Complex(_)));
        let has_sparse = blocks.iter().any(|block| matches!(block, Block::Sparse(_)));
        if has_sparse && has_complex && !complex_blocks_are_real(blocks) {
            return Ok(Self::Complex(promoted_complex_dtype(blocks)));
        }

        if has_sparse {
            return Ok(Self::Sparse(promoted_sparse_dtype(blocks)));
        }

        if has_complex {
            return Ok(Self::Complex(promoted_complex_dtype(blocks)));
        }

        if blocks
            .iter()
            .all(|block| matches!(block, Block::Logical(_)))
        {
            return Ok(Self::Logical);
        }

        Ok(Self::Real(promoted_dense_dtype(blocks)))
    }
}

fn promoted_sparse_dtype(blocks: &[Block]) -> Option<NumericDType> {
    let has_numeric = blocks.iter().any(|block| match block {
        Block::Real(_) | Block::Complex(_) => true,
        Block::Sparse(tensor) => !tensor.is_logical(),
        Block::Logical(_) | Block::Char(_) => false,
    });
    if !has_numeric {
        return None;
    }
    if blocks.iter().any(|block| match block {
        Block::Real(tensor) => tensor.numeric_dtype() == NumericDType::F32,
        Block::Complex(tensor) => tensor.numeric_dtype() == NumericDType::F32,
        Block::Sparse(tensor) => tensor.numeric_dtype() == Some(NumericDType::F32),
        Block::Logical(_) | Block::Char(_) => false,
    }) {
        Some(NumericDType::F32)
    } else {
        Some(NumericDType::F64)
    }
}

fn promoted_complex_dtype(blocks: &[Block]) -> NumericDType {
    if blocks.iter().any(|block| match block {
        Block::Real(tensor) => tensor.numeric_dtype() == NumericDType::F32,
        Block::Complex(tensor) => tensor.numeric_dtype() == NumericDType::F32,
        Block::Sparse(tensor) => tensor.numeric_dtype() == Some(NumericDType::F32),
        Block::Logical(_) | Block::Char(_) => false,
    }) {
        NumericDType::F32
    } else {
        NumericDType::F64
    }
}

fn promoted_dense_dtype(blocks: &[Block]) -> NumericDType {
    let mut dtype: Option<NumericDType> = None;
    for block in blocks {
        match block {
            Block::Real(tensor) => match dtype {
                None => dtype = Some(tensor.numeric_dtype()),
                Some(existing) if existing == tensor.numeric_dtype() => {}
                Some(_) => return NumericDType::F64,
            },
            Block::Logical(_) => {}
            Block::Complex(_) | Block::Sparse(_) | Block::Char(_) => return NumericDType::F64,
        }
    }
    dtype.unwrap_or(NumericDType::F64)
}

fn complex_blocks_are_real(blocks: &[Block]) -> bool {
    blocks.iter().all(|block| match block {
        Block::Complex(tensor) => tensor.materialize_f64().iter().all(|&(_, im)| im == 0.0),
        _ => true,
    })
}

fn validate_matrix_shape(shape: &[usize]) -> BuiltinResult<()> {
    if shape.len() <= 2 || shape.iter().skip(2).all(|&dim| dim == 1) {
        return Ok(());
    }
    Err(error_with_detail(
        &BLKDIAG_ERROR_INVALID_INPUT,
        "inputs must be two-dimensional matrices or have only singleton trailing dimensions",
    ))
}

fn matrix_dims_from_shape(shape: &[usize]) -> Option<(usize, usize)> {
    match shape {
        [] => Some((1, 1)),
        [n] => Some((1, *n)),
        [rows, cols, rest @ ..] if rest.iter().all(|&dim| dim == 1) => Some((*rows, *cols)),
        _ => None,
    }
}

fn output_dims(blocks: &[Block]) -> BuiltinResult<(usize, usize)> {
    let mut rows = 0usize;
    let mut cols = 0usize;
    for block in blocks {
        rows = rows.checked_add(block.rows()).ok_or_else(size_overflow)?;
        cols = cols.checked_add(block.cols()).ok_or_else(size_overflow)?;
    }
    Ok((rows, cols))
}

fn checked_len(rows: usize, cols: usize) -> BuiltinResult<usize> {
    rows.checked_mul(cols).ok_or_else(size_overflow)
}

fn assemble_real(blocks: Vec<Block>, dtype: NumericDType) -> BuiltinResult<Value> {
    let (rows, cols) = output_dims(&blocks)?;
    let len = checked_len(rows, cols)?;
    let mut output =
        Tensor::from_numeric_storage(NumericStorage::zeros(dtype, len), vec![rows, cols])
            .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))?;
    let mut row_offset = 0usize;
    let mut col_offset = 0usize;
    for block in &blocks {
        match block {
            Block::Real(tensor) => {
                copy_real_block(&mut output, rows, row_offset, col_offset, tensor)?
            }
            Block::Logical(array) => {
                copy_logical_to_real_block(&mut output, rows, row_offset, col_offset, array)?
            }
            Block::Sparse(sparse) => {
                copy_sparse_to_real_block(&mut output, rows, row_offset, col_offset, sparse)?
            }
            Block::Complex(_) | Block::Char(_) => {
                return Err(error_with_detail(
                    &BLKDIAG_ERROR_INVALID_INPUT,
                    "invalid block type for real output",
                ))
            }
        }
        row_offset += block.rows();
        col_offset += block.cols();
    }
    Ok(tensor_into_blkdiag_value(output))
}

fn assemble_logical(blocks: Vec<Block>) -> BuiltinResult<Value> {
    let (rows, cols) = output_dims(&blocks)?;
    let len = checked_len(rows, cols)?;
    let mut data = filled_vec(0u8, len)?;
    let mut row_offset = 0usize;
    let mut col_offset = 0usize;
    for block in &blocks {
        match block {
            Block::Logical(array) => {
                let (block_rows, block_cols) =
                    matrix_dims_from_shape(&array.shape).ok_or_else(|| {
                        error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, "invalid logical shape")
                    })?;
                for col in 0..block_cols {
                    for row in 0..block_rows {
                        let src = row + col * block_rows;
                        let dst = (row_offset + row) + (col_offset + col) * rows;
                        data[dst] = array.data[src];
                    }
                }
            }
            _ => {
                return Err(error_with_detail(
                    &BLKDIAG_ERROR_INVALID_INPUT,
                    "invalid block type for logical output",
                ))
            }
        }
        row_offset += block.rows();
        col_offset += block.cols();
    }
    LogicalArray::new(data, vec![rows, cols])
        .map(Value::LogicalArray)
        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))
}

fn assemble_complex(blocks: Vec<Block>, dtype: NumericDType) -> BuiltinResult<Value> {
    let (rows, cols) = output_dims(&blocks)?;
    let len = checked_len(rows, cols)?;
    let mut data = filled_vec((0.0, 0.0), len)?;
    let mut row_offset = 0usize;
    let mut col_offset = 0usize;
    for block in &blocks {
        match block {
            Block::Complex(tensor) => {
                for col in 0..tensor.cols() {
                    for row in 0..tensor.rows() {
                        let src = row + col * tensor.rows();
                        let dst = (row_offset + row) + (col_offset + col) * rows;
                        data[dst] = tensor.materialize_f64()[src];
                    }
                }
            }
            Block::Real(tensor) => {
                let values = tensor::tensor_values_f64_cow(tensor);
                let (block_rows, block_cols) =
                    matrix_dims_from_shape(tensor.shape()).expect("real block shape was validated");
                for col in 0..block_cols {
                    for row in 0..block_rows {
                        let src = row + col * block_rows;
                        let dst = (row_offset + row) + (col_offset + col) * rows;
                        data[dst] = (values[src], 0.0);
                    }
                }
            }
            Block::Logical(array) => {
                let (block_rows, block_cols) =
                    matrix_dims_from_shape(&array.shape).ok_or_else(|| {
                        error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, "invalid logical shape")
                    })?;
                for col in 0..block_cols {
                    for row in 0..block_rows {
                        let src = row + col * block_rows;
                        let dst = (row_offset + row) + (col_offset + col) * rows;
                        data[dst] = (f64::from(array.data[src]), 0.0);
                    }
                }
            }
            Block::Sparse(sparse) => {
                let values: Vec<(f64, f64)> = if sparse.is_complex() {
                    sparse
                        .materialize_complex_f64()
                        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))?
                } else {
                    sparse
                        .materialize_f64()
                        .into_iter()
                        .map(|v| (v, 0.0))
                        .collect()
                };
                for col in 0..sparse.cols {
                    for idx in sparse.col_ptrs[col]..sparse.col_ptrs[col + 1] {
                        let row = sparse.row_indices[idx];
                        let dst = (row_offset + row) + (col_offset + col) * rows;
                        data[dst] = values[idx];
                    }
                }
            }
            Block::Char(_) => {
                return Err(error_with_detail(
                    &BLKDIAG_ERROR_INVALID_INPUT,
                    "char blocks cannot be converted to complex blkdiag output",
                ))
            }
        }
        row_offset += block.rows();
        col_offset += block.cols();
    }
    let tensor = ComplexTensor::from_f64_values_with_dtype(data, vec![rows, cols], dtype)
        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))?;
    Ok(complex_tensor_into_blkdiag_value(tensor))
}

fn assemble_sparse(blocks: Vec<Block>, dtype: Option<NumericDType>) -> BuiltinResult<Value> {
    let (rows, cols) = output_dims(&blocks)?;
    let mut sparse_blocks = Vec::with_capacity(blocks.len());
    for block in blocks {
        sparse_blocks.push(block_into_sparse(block)?);
    }

    let mut col_ptrs = Vec::new();
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs
        .try_reserve_exact(cols.checked_add(1).ok_or_else(size_overflow)?)
        .map_err(|_| allocation_error("sparse column pointer allocation failed"))?;
    let nnz = sparse_blocks
        .iter()
        .try_fold(0usize, |acc, block| acc.checked_add(block.nnz()))
        .ok_or_else(size_overflow)?;
    row_indices
        .try_reserve_exact(nnz)
        .map_err(|_| allocation_error("sparse row index allocation failed"))?;
    values
        .try_reserve_exact(nnz)
        .map_err(|_| allocation_error("sparse value allocation failed"))?;
    col_ptrs.push(0);
    let mut row_offset = 0usize;
    for block in sparse_blocks {
        let block_values = if block.is_complex() {
            block
                .materialize_complex_f64()
                .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))?
        } else {
            block
                .materialize_f64()
                .into_iter()
                .map(|v| (v, 0.0))
                .collect()
        };
        for col in 0..block.cols {
            for idx in block.col_ptrs[col]..block.col_ptrs[col + 1] {
                row_indices.push(row_offset + block.row_indices[idx]);
                values.push(block_values[idx]);
            }
            col_ptrs.push(values.len());
        }
        row_offset += block.rows;
    }

    if values.iter().any(|value: &(f64, f64)| value.1 != 0.0) {
        return if dtype == Some(NumericDType::F32) {
            let values = values
                .into_iter()
                .map(|v| (v.0 as f32, v.1 as f32))
                .collect();
            SparseTensor::new_complex_f32(rows, cols, col_ptrs, row_indices, values)
        } else {
            SparseTensor::new_complex(rows, cols, col_ptrs, row_indices, values)
        }
        .map(Value::SparseTensor)
        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail));
    }
    let values: Vec<f64> = values.into_iter().map(|value| value.0).collect();
    let sparse = match dtype {
        Some(NumericDType::F32) => SparseTensor::new_f32(
            rows,
            cols,
            col_ptrs,
            row_indices,
            values.into_iter().map(|value| value as f32).collect(),
        ),
        Some(NumericDType::F64) => SparseTensor::new(rows, cols, col_ptrs, row_indices, values),
        None => SparseTensor::new_logical(rows, cols, col_ptrs, row_indices),
        Some(_) => unreachable!("floating sparse block assembly requested integer output"),
    };
    sparse
        .map(Value::SparseTensor)
        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))
}

fn assemble_char(blocks: Vec<Block>) -> BuiltinResult<Value> {
    let (rows, cols) = output_dims(&blocks)?;
    let len = checked_len(rows, cols)?;
    let mut data = filled_vec(runmat_value::Utf16CodeUnit::from_raw(b' ' as u16), len)?;
    let mut row_offset = 0usize;
    let mut col_offset = 0usize;
    for block in &blocks {
        let Block::Char(chars) = block else {
            return Err(error_with_detail(
                &BLKDIAG_ERROR_INVALID_INPUT,
                "invalid block type for char output",
            ));
        };
        for row in 0..chars.rows {
            for col in 0..chars.cols {
                let src = row * chars.cols + col;
                let dst = (row_offset + row) * cols + (col_offset + col);
                data[dst] = chars.data()[src];
            }
        }
        row_offset += block.rows();
        col_offset += block.cols();
    }
    CharArray::from_code_units(data, rows, cols)
        .map(Value::CharArray)
        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))
}

fn block_into_sparse(block: Block) -> BuiltinResult<SparseTensor> {
    match block {
        Block::Sparse(sparse) => Ok(sparse),
        Block::Real(tensor) => {
            // Core sparse output is currently floating; expose the dense
            // conversion boundary instead of consulting a mirror.
            let values = tensor::tensor_values_f64_cow(&tensor);
            let (rows, cols) =
                matrix_dims_from_shape(tensor.shape()).expect("real block shape was validated");
            dense_to_sparse(values.as_ref(), rows, cols)
        }
        Block::Logical(array) => {
            let (rows, cols) = matrix_dims_from_shape(&array.shape).ok_or_else(|| {
                error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, "invalid logical shape")
            })?;
            logical_to_sparse(&array.data, rows, cols)
        }
        Block::Complex(tensor) => complex_to_real_sparse(&tensor),
        Block::Char(_) => Err(error_with_detail(
            &BLKDIAG_ERROR_INVALID_INPUT,
            "char blocks cannot be converted to sparse blkdiag output",
        )),
    }
}

fn dense_to_sparse(data: &[f64], rows: usize, cols: usize) -> BuiltinResult<SparseTensor> {
    let mut col_ptrs = Vec::new();
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs
        .try_reserve_exact(cols.checked_add(1).ok_or_else(size_overflow)?)
        .map_err(|_| allocation_error("sparse column pointer allocation failed"))?;
    col_ptrs.push(0);
    for col in 0..cols {
        for row in 0..rows {
            let value = data[row + col * rows];
            if value != 0.0 {
                row_indices.push(row);
                values.push(value);
            }
        }
        col_ptrs.push(values.len());
    }
    SparseTensor::new(rows, cols, col_ptrs, row_indices, values)
        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))
}

fn logical_to_sparse(data: &[u8], rows: usize, cols: usize) -> BuiltinResult<SparseTensor> {
    let mut col_ptrs = Vec::new();
    let mut row_indices = Vec::new();
    col_ptrs
        .try_reserve_exact(cols.checked_add(1).ok_or_else(size_overflow)?)
        .map_err(|_| allocation_error("sparse column pointer allocation failed"))?;
    col_ptrs.push(0);
    for col in 0..cols {
        for row in 0..rows {
            if data[row + col * rows] != 0 {
                row_indices.push(row);
            }
        }
        col_ptrs.push(row_indices.len());
    }
    SparseTensor::new_logical(rows, cols, col_ptrs, row_indices)
        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))
}

fn complex_to_real_sparse(tensor: &ComplexTensor) -> BuiltinResult<SparseTensor> {
    let mut col_ptrs = Vec::new();
    let mut row_indices = Vec::new();
    let mut values = Vec::new();
    col_ptrs
        .try_reserve_exact(tensor.cols().checked_add(1).ok_or_else(size_overflow)?)
        .map_err(|_| allocation_error("sparse column pointer allocation failed"))?;
    col_ptrs.push(0);
    for col in 0..tensor.cols() {
        for row in 0..tensor.rows() {
            let (re, _) = tensor.materialize_f64()[row + col * tensor.rows()];
            if re != 0.0 {
                row_indices.push(row);
                values.push(re);
            }
        }
        col_ptrs.push(values.len());
    }
    SparseTensor::new(tensor.rows(), tensor.cols(), col_ptrs, row_indices, values)
        .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))
}

fn copy_real_block(
    output: &mut Tensor,
    output_rows: usize,
    row_offset: usize,
    col_offset: usize,
    tensor: &Tensor,
) -> BuiltinResult<()> {
    let (block_rows, block_cols) =
        matrix_dims_from_shape(tensor.shape()).expect("real block shape was validated");
    for col in 0..block_cols {
        for row in 0..block_rows {
            let src = row + col * block_rows;
            let dst = (row_offset + row) + (col_offset + col) * output_rows;
            let value = tensor
                .numeric_value_at(src)
                .expect("validated block tensor index");
            output
                .set_numeric_assignment_at(dst, value)
                .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))?;
        }
    }
    Ok(())
}

fn copy_logical_to_real_block(
    output: &mut Tensor,
    output_rows: usize,
    row_offset: usize,
    col_offset: usize,
    array: &LogicalArray,
) -> BuiltinResult<()> {
    let (rows, cols) = matrix_dims_from_shape(&array.shape)
        .ok_or_else(|| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, "invalid logical shape"))?;
    for col in 0..cols {
        for row in 0..rows {
            let src = row + col * rows;
            let dst = (row_offset + row) + (col_offset + col) * output_rows;
            output
                .set_numeric_assignment_at(dst, NumericScalar::F64(f64::from(array.data[src])))
                .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))?;
        }
    }
    Ok(())
}

fn copy_sparse_to_real_block(
    output: &mut Tensor,
    output_rows: usize,
    row_offset: usize,
    col_offset: usize,
    sparse: &SparseTensor,
) -> BuiltinResult<()> {
    let values = sparse.materialize_f64();
    for col in 0..sparse.cols {
        for idx in sparse.col_ptrs[col]..sparse.col_ptrs[col + 1] {
            let row = sparse.row_indices[idx];
            let dst = (row_offset + row) + (col_offset + col) * output_rows;
            output
                .set_numeric_assignment_at(dst, NumericScalar::F64(values[idx]))
                .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_INVALID_INPUT, detail))?;
        }
    }
    Ok(())
}

fn tensor_into_blkdiag_value(tensor: Tensor) -> Value {
    if tensor.numeric_dtype() == NumericDType::F64 {
        tensor::tensor_into_value(tensor)
    } else {
        Value::Tensor(tensor)
    }
}

fn complex_tensor_into_blkdiag_value(tensor: ComplexTensor) -> Value {
    if tensor::is_scalar_complex_tensor(&tensor) && tensor.integer_storage().is_none() {
        let value = tensor::complex_tensor_value_complex64(&tensor, 0);
        Value::Complex(value.re, value.im)
    } else {
        Value::ComplexTensor(tensor)
    }
}

fn upload_gpu_result(
    provider: &dyn runmat_accelerate_api::AccelProvider,
    value: Value,
) -> BuiltinResult<Value> {
    match value {
        Value::Tensor(tensor) => {
            let handle = gpu_helpers::upload_tensor(provider, &tensor)?;
            gpu_helpers::resident_gpu_value(handle)
        }
        Value::Num(value) => {
            let tensor = Tensor::new(vec![value], vec![1, 1])
                .map_err(|cause| error_with_detail(&BLKDIAG_ERROR_GPU, cause))?;
            let handle = gpu_helpers::upload_tensor(provider, &tensor)?;
            gpu_helpers::resident_gpu_value(handle)
        }
        Value::LogicalArray(array) => {
            let view = runmat_accelerate_api::HostLogicalTensorView {
                data: &array.data,
                shape: &array.shape,
            };
            let output = provider.upload_logical(&view).map_err(|cause| {
                build_runtime_error(format!("blkdiag: logical upload failed: {cause}"))
                    .with_builtin(BUILTIN_NAME)
                    .with_source(cause)
                    .build()
            })?;
            gpu_helpers::logical_gpu_value(output)
        }
        Value::ComplexTensor(tensor) => gpu_helpers::upload_complex_tensor(provider, &tensor)
            .and_then(gpu_helpers::complex_gpu_value),
        Value::Complex(re, im) => {
            let tensor = ComplexTensor::new(vec![(re, im)], vec![1, 1])
                .map_err(|detail| error_with_detail(&BLKDIAG_ERROR_GPU, detail))?;
            gpu_helpers::upload_complex_tensor(provider, &tensor)
                .and_then(gpu_helpers::complex_gpu_value)
        }
        Value::SparseTensor(sparse) => Ok(Value::SparseTensor(sparse)),
        other => Err(error_with_detail(
            &BLKDIAG_ERROR_GPU,
            format!(
                "cannot upload blkdiag result {__vt_other}",
                __vt_other = crate::value_text!(other)
            ),
        )),
    }
}

fn size_overflow() -> RuntimeError {
    error_with_detail(
        &BLKDIAG_ERROR_SIZE_OVERFLOW,
        "output dimensions overflow usize",
    )
}

fn allocation_error(detail: impl std::fmt::Display) -> RuntimeError {
    error_with_detail(&BLKDIAG_ERROR_SIZE_OVERFLOW, detail)
}

fn filled_vec<T: Clone>(value: T, len: usize) -> BuiltinResult<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| allocation_error("output allocation failed"))?;
    data.resize(len, value);
    Ok(data)
}

fn error_with_detail(
    error: &'static BuiltinErrorDescriptor,
    detail: impl std::fmt::Display,
) -> RuntimeError {
    let mut builder =
        build_runtime_error(format!("{}: {}", error.message, detail)).with_builtin(BUILTIN_NAME);
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

#[cfg(test)]
mod tests;
