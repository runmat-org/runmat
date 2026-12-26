//! `[A B]` and `[A; B]` with a sparse operand, assembled into one admitted CSC output.

use super::{cat_err, BuiltinResult, FunctionArgumentView};
use crate::context::RuntimeContext;
use crate::indexing::plan::admission::Owner;
use crate::indexing::read_slice::sparse::output::{self, Element};
use runmat_value::{ComplexElement, NumericDType, NumericScalar, SparseTensor, Value};

fn dimensions(value: &Value) -> Option<(usize, usize)> {
    match value {
        Value::SparseTensor(sparse) => Some((sparse.rows, sparse.cols)),
        Value::Tensor(tensor) if tensor.shape().len() <= 2 => Some((tensor.rows(), tensor.cols())),
        Value::ComplexTensor(tensor) if tensor.shape().is_empty() => Some((1, 1)),
        Value::ComplexTensor(tensor) if tensor.shape().len() <= 2 => {
            Some((tensor.rows(), tensor.cols()))
        }
        Value::LogicalArray(array) => match *array.shape.as_slice() {
            [] => Some((1, 1)),
            [cols] => Some((1, cols)),
            [rows, cols] => Some((rows, cols)),
            _ => None,
        },
        Value::Num(_) | Value::Int(_) | Value::Bool(_) | Value::Complex(..) => Some((1, 1)),
        _ => None,
    }
}

fn numeric_dtype(value: &Value) -> Option<NumericDType> {
    match value {
        Value::SparseTensor(sparse) => sparse.numeric_dtype(),
        Value::Tensor(tensor) => Some(tensor.numeric_dtype()),
        Value::ComplexTensor(tensor) => Some(tensor.numeric_dtype()),
        Value::Int(value) => Some(NumericScalar::from(value.clone()).numeric_dtype()),
        Value::Num(_) | Value::Complex(..) => Some(NumericDType::F64),
        _ => None,
    }
}

fn is_complex(value: &Value) -> bool {
    matches!(value, Value::Complex(..) | Value::ComplexTensor(_))
        || matches!(value, Value::SparseTensor(sparse) if sparse.is_complex())
}

fn is_logical(value: &Value) -> bool {
    matches!(value, Value::Bool(_) | Value::LogicalArray(_))
        || matches!(value, Value::SparseTensor(sparse) if sparse.is_logical())
}

#[derive(Clone, Copy)]
enum Class {
    Logical,
    Real(NumericDType),
    Complex(NumericDType),
}

impl Class {
    fn of<'a>(parts: impl Iterator<Item = &'a Value> + Clone) -> BuiltinResult<Self> {
        let integer = parts
            .clone()
            .filter_map(numeric_dtype)
            .find(|dtype| dtype.integer_class().is_some());
        if let Some(dtype) = integer {
            if parts
                .clone()
                .all(|value| !is_complex(value) && numeric_dtype(value) == Some(dtype))
            {
                return Ok(Self::Real(dtype));
            }
            return Err(cat_err(
                "cat: sparse integer concatenation requires operands of one real integer class",
            ));
        }
        let single = parts
            .clone()
            .any(|value| numeric_dtype(value) == Some(NumericDType::F32));
        let dtype = if single {
            NumericDType::F32
        } else {
            NumericDType::F64
        };
        Ok(if parts.clone().any(is_complex) {
            Self::Complex(dtype)
        } else if parts.clone().next().is_some() && parts.clone().all(is_logical) {
            Self::Logical
        } else {
            Self::Real(dtype)
        })
    }

    fn prototype(self) -> BuiltinResult<SparseTensor> {
        match self {
            Self::Logical => Ok(SparseTensor::zeros_logical(0, 0)),
            Self::Real(NumericDType::F32) => Ok(SparseTensor::zeros_f32(0, 0)),
            Self::Real(NumericDType::F64) => Ok(SparseTensor::zeros(0, 0)),
            Self::Real(dtype) => runmat_value::NumericStorage::zeros(dtype, 0)
                .into_integer_storage()
                .map(|storage| SparseTensor::zeros_with_integer_storage(0, 0, &storage))
                .map_err(|_| cat_err("cat: unsupported sparse output class")),
            Self::Complex(NumericDType::F32) => Ok(SparseTensor::zeros_complex_f32(0, 0)),
            Self::Complex(_) => Ok(SparseTensor::zeros_complex(0, 0)),
        }
    }

    fn element(self, (re, im): (NumericScalar, NumericScalar)) -> Element {
        match self {
            Self::Logical => Element::Logical(!re.is_zero()),
            Self::Real(NumericDType::F32) => {
                Element::Numeric(NumericScalar::F32(re.materialize_f32()))
            }
            Self::Real(NumericDType::F64) => {
                Element::Numeric(NumericScalar::F64(re.materialize_f64()))
            }
            Self::Real(_) => Element::Numeric(re),
            Self::Complex(NumericDType::F32) => {
                Element::Complex32(ComplexElement(re.materialize_f32(), im.materialize_f32()))
            }
            Self::Complex(_) => {
                Element::Complex64(ComplexElement(re.materialize_f64(), im.materialize_f64()))
            }
        }
    }
}

/// Stored value `index` of a sparse operand, or column-major element `index` of a full one.
fn components(value: &Value, index: usize) -> Option<(NumericScalar, NumericScalar)> {
    let zero = NumericScalar::F64(0.0);
    let flag = |set: bool| NumericScalar::F64(f64::from(u8::from(set)));
    match value {
        Value::SparseTensor(sparse) => Some(match output::element(sparse, index) {
            Element::Logical(set) => (flag(set), zero),
            Element::Numeric(re) => (re, zero),
            Element::Complex32(ComplexElement(re, im)) => {
                (NumericScalar::F32(re), NumericScalar::F32(im))
            }
            Element::Complex64(ComplexElement(re, im)) => {
                (NumericScalar::F64(re), NumericScalar::F64(im))
            }
        }),
        Value::Tensor(tensor) => tensor.numeric_value_at(index).map(|re| (re, zero)),
        Value::ComplexTensor(tensor) => tensor.numeric_value_at(index),
        Value::LogicalArray(array) => array.data.get(index).map(|&set| (flag(set != 0), zero)),
        Value::Num(re) => Some((NumericScalar::F64(*re), zero)),
        Value::Int(re) => Some((NumericScalar::from(re.clone()), zero)),
        Value::Bool(set) => Some((flag(*set), zero)),
        Value::Complex(re, im) => Some((NumericScalar::F64(*re), NumericScalar::F64(*im))),
        _ => None,
    }
}

/// Visit the nonzeros of one operand column in row order.
fn visit_column(
    owner: &Owner<'_>,
    work: &mut usize,
    class: Class,
    value: &Value,
    col: usize,
    mut visit: impl FnMut(usize, Element) -> BuiltinResult<()>,
) -> BuiltinResult<()> {
    let (rows, _) = dimensions(value).ok_or_else(|| cat_err("cat: operand shape changed"))?;
    let range = match value {
        Value::SparseTensor(sparse) => sparse.col_ptrs[col]..sparse.col_ptrs[col + 1],
        _ => col * rows..(col + 1) * rows,
    };
    for index in range {
        output::step(owner, work)?;
        let element = class.element(
            components(value, index).ok_or_else(|| cat_err("cat: operand payload is missing"))?,
        );
        if !element.is_zero() {
            let row = match value {
                Value::SparseTensor(sparse) => sparse.row_indices[index],
                _ => index - col * rows,
            };
            visit(row, element)?;
        }
    }
    Ok(())
}

/// None when an operand is outside the sparse path.
pub(super) fn concatenate(
    context: Option<&RuntimeContext>,
    dim_zero: usize,
    inputs: FunctionArgumentView<'_>,
) -> BuiltinResult<Option<Value>> {
    if inputs.iter().any(|value| dimensions(value).is_none()) {
        return Ok(None);
    }
    let shaped = inputs
        .iter()
        .filter(|value| dimensions(value) != Some((0, 0)));
    let class = if shaped.clone().next().is_some() {
        Class::of(shaped.clone())?
    } else {
        Class::of(inputs.iter())?
    };
    let filled =
        |value: &Value| dimensions(value).is_some_and(|(rows, cols)| rows != 0 && cols != 0);
    let any_filled = inputs.iter().any(filled);
    let parts = shaped.filter(|value| !any_filled || filled(value));
    let overflow = || cat_err("cat: sparse concatenation size overflows usize");
    let owner = Owner::new(context)?;
    let mut work = 0;
    let (mut rows, mut cols, mut nnz) = (0usize, 0usize, 0usize);
    for (ordinal, value) in parts.clone().enumerate() {
        let (height, width) = dimensions(value).expect("checked operand shape");
        let (along, across, fixed, extent) = if dim_zero == 0 {
            (&mut rows, &mut cols, width, height)
        } else {
            (&mut cols, &mut rows, height, width)
        };
        if ordinal > 0 && *across != fixed {
            return Err(cat_err(
                "cat: dimensions of arrays being concatenated are not consistent",
            ));
        }
        *across = fixed;
        *along = along.checked_add(extent).ok_or_else(overflow)?;
        for col in 0..width {
            visit_column(&owner, &mut work, class, value, col, |_, _| {
                nnz = nnz.checked_add(1).ok_or_else(overflow)?;
                Ok(())
            })?;
        }
    }
    let result = output::build(context, &class.prototype()?, rows, cols, nnz, |target| {
        let mut written = 0usize;
        target.pointer(0, 0)?;
        if dim_zero == 0 {
            for col in 0..cols {
                let mut offset = 0usize;
                for value in parts.clone() {
                    visit_column(&owner, &mut work, class, value, col, |row, element| {
                        target.set(written, offset + row, element)?;
                        written += 1;
                        Ok(())
                    })?;
                    offset += dimensions(value).expect("checked operand shape").0;
                }
                target.pointer(col + 1, written)?;
            }
        } else {
            let mut column = 0usize;
            for value in parts.clone() {
                for col in 0..dimensions(value).expect("checked operand shape").1 {
                    visit_column(&owner, &mut work, class, value, col, |row, element| {
                        target.set(written, row, element)?;
                        written += 1;
                        Ok(())
                    })?;
                    column += 1;
                    target.pointer(column, written)?;
                }
            }
        }
        Ok(())
    })?;
    Ok(Some(Value::SparseTensor(result)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::host_effect::ManagedHostEffectLedger;
    use crate::context::{
        ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    use runmat_value::{ComplexTensor, IntegerStorage, LogicalArray, Tensor};
    use std::rc::Rc;

    struct ManagedParallel(ManagedHostEffectLedger);

    impl RuntimeParallelService for ManagedParallel {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }

    fn runtime(ledger: &ManagedHostEffectLedger) -> RuntimeContext {
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default()
                    .with_parallel(Rc::new(ManagedParallel(ledger.clone()))),
            )
    }

    fn join(dim_zero: usize, operands: &[Value]) -> SparseTensor {
        match concatenate(None, dim_zero, FunctionArgumentView::from_slice(operands)).unwrap() {
            Some(Value::SparseTensor(sparse)) => sparse,
            other => panic!("sparse result expected, got {other:?}"),
        }
    }

    fn column(values: Vec<f64>) -> SparseTensor {
        let rows = values.len();
        SparseTensor::new(
            rows,
            1,
            vec![0, rows],
            (0..rows).collect::<Vec<_>>(),
            values,
        )
        .unwrap()
    }

    fn logical_column() -> Value {
        Value::SparseTensor(SparseTensor::new_logical(2, 1, vec![0, 1], vec![1]).unwrap())
    }

    #[test]
    fn logical_operands_give_a_logical_sparse_result() {
        let full = Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![2, 1]).unwrap());
        let joined = join(1, &[logical_column(), full, logical_column()]);
        assert!(joined.is_logical());
        assert_eq!((joined.rows, joined.cols, joined.nnz()), (2, 3, 3));
        assert_eq!(joined.logical_at(0, 1), Some(true));
        assert_eq!(joined.logical_at(1, 2), Some(true));
    }

    #[test]
    fn a_full_logical_operand_joins_a_double_sparse_operand() {
        let full = Value::LogicalArray(LogicalArray::new(vec![1, 1], vec![2, 1]).unwrap());
        let operands = [Value::SparseTensor(column(vec![1.0, 2.0])), full];
        let wide = join(1, &operands);
        assert_eq!(
            wide.to_dense().unwrap().materialize_f64(),
            [1.0, 2.0, 1.0, 1.0]
        );
        let tall = join(0, &operands);
        assert_eq!((tall.rows, tall.cols), (4, 1));
        assert_eq!(
            tall.to_dense().unwrap().materialize_f64(),
            [1.0, 2.0, 1.0, 1.0]
        );
    }

    #[test]
    fn single_integer_and_complex_classes_are_kept() {
        let single = Value::SparseTensor(
            SparseTensor::new_f32(1, 1, vec![0, 1], vec![0], vec![1.5]).unwrap(),
        );
        let joined = join(0, &[Value::SparseTensor(column(vec![2.0])), single.clone()]);
        assert_eq!(joined.as_f32_slice(), Some([2.0f32, 1.5].as_slice()));

        let complex =
            Value::ComplexTensor(ComplexTensor::new(vec![(0.0, 2.0)], vec![1, 1]).unwrap());
        assert_eq!(
            join(1, &[single, complex])
                .as_complex_f32_slice()
                .map(<[_]>::len),
            Some(2)
        );

        let wide = (1u64 << 53) + 1;
        let integer = Value::SparseTensor(
            SparseTensor::new_integer(1, 1, vec![0, 1], vec![0], IntegerStorage::U64(vec![wide]))
                .unwrap(),
        );
        let joined = join(1, &[integer.clone(), integer.clone()]);
        assert_eq!(
            joined.integer_storage(),
            Some(&IntegerStorage::U64(vec![wide, wide]))
        );
        let mixed = [integer, Value::Num(1.0)];
        assert!(concatenate(None, 1, FunctionArgumentView::from_slice(&mixed)).is_err());
    }

    #[test]
    fn empty_operands_are_skipped_and_mismatched_extents_are_errors() {
        let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).unwrap());
        assert!(join(0, &[empty, logical_column()]).is_logical());
        let mismatch = [logical_column(), Value::SparseTensor(column(vec![1.0]))];
        assert!(concatenate(None, 1, FunctionArgumentView::from_slice(&mismatch)).is_err());
    }

    #[test]
    fn sparse_cat_output_is_charged_and_denied_past_the_budget() {
        let column = runmat_value::SparseTensor::new(
            256,
            1,
            vec![0, 256],
            (0..256).collect::<Vec<_>>(),
            vec![1.0; 256],
        )
        .unwrap();
        let operands = [
            Value::SparseTensor(column.clone()),
            Value::SparseTensor(column),
        ];
        let join = |ledger: &ManagedHostEffectLedger| {
            let context = runtime(ledger);
            futures::executor::block_on(crate::call_builtin_async_in_context(
                &context, "vertcat", &operands,
            ))
        };
        let ledger = ManagedHostEffectLedger::new(1 << 20);
        let joined = join(&ledger).unwrap();
        assert!(ledger.snapshot().live_claimed_bytes >= 512 * 16);
        drop(joined);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        assert!(join(&ManagedHostEffectLedger::new(4096)).is_err());
    }

    #[test]
    fn shaped_empty_operands_are_omitted_next_to_a_nonempty_one() {
        let empty = |rows, cols| Value::Tensor(Tensor::new(Vec::new(), vec![rows, cols]).unwrap());
        let filled = Value::SparseTensor(column(vec![1.0, 2.0]));
        for operands in [[filled.clone(), empty(0, 4)], [empty(0, 4), filled.clone()]] {
            let joined = join(0, &operands);
            assert_eq!((joined.rows, joined.cols, joined.nnz()), (2, 1, 2));
        }
        assert_eq!(join(1, &[empty(3, 0), filled]).cols, 1);
        let hollow = Value::SparseTensor(SparseTensor::zeros(0, 2));
        let joined = join(1, &[hollow, empty(0, 4)]);
        assert_eq!((joined.rows, joined.cols), (0, 6));
    }

    #[test]
    fn a_rank_zero_complex_operand_is_a_scalar() {
        let scalar =
            Value::ComplexTensor(ComplexTensor::from_f32(vec![(2.0, 3.0)], vec![]).unwrap());
        let joined = join(1, &[Value::SparseTensor(column(vec![1.0])), scalar]);
        assert_eq!((joined.rows, joined.cols, joined.nnz()), (1, 2, 2));
        let values = joined.as_complex_f32_slice().unwrap();
        assert_eq!((values[1].0, values[1].1), (2.0, 3.0));
    }

    #[test]
    fn an_explicit_like_prototype_is_rejected() {
        let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
        let operands = [
            Value::Num(2.0),
            logical_column(),
            logical_column(),
            Value::from("like"),
            Value::Bool(true),
        ];
        let error = futures::executor::block_on(crate::call_builtin_async("cat", &operands))
            .expect_err("sparse 'like' is unsupported");
        assert!(error
            .message()
            .contains("'like' does not support sparse arrays"));
    }

    #[test]
    fn dense_temporaries_of_sparse_operands_are_charged_and_denied_past_the_budget() {
        let mut pointers = vec![1; 1025];
        pointers[0] = 0;
        let sparse = Value::SparseTensor(
            SparseTensor::new(1024, 1024, pointers, vec![3], vec![5.0]).unwrap(),
        );
        let equal = |ledger: &ManagedHostEffectLedger| {
            futures::executor::block_on(crate::call_builtin_async_in_context(
                &runtime(ledger),
                "eq",
                &[sparse.clone(), Value::Num(5.0)],
            ))
        };
        let Value::LogicalArray(result) = equal(&ManagedHostEffectLedger::new(1 << 26))
            .unwrap()
            .value()
            .clone()
        else {
            panic!("full logical result expected")
        };
        assert_eq!(result.data.iter().filter(|&&set| set != 0).count(), 1);
        assert_eq!(result.data[3], 1);
        assert!(equal(&ManagedHostEffectLedger::new(4 << 20)).is_err());

        let densify = crate::indexing::write_slice::densify_sparse_rhs;
        let ledger = ManagedHostEffectLedger::new(1 << 26);
        let dense = densify(Some(&runtime(&ledger)), sparse.clone()).unwrap();
        assert!(ledger.snapshot().live_claimed_bytes >= 8 << 20);
        drop(dense);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        let denied = runtime(&ManagedHostEffectLedger::new(4 << 20));
        assert!(densify(Some(&denied), sparse.clone()).is_err());
    }
}
