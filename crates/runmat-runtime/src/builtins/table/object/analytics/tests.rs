use super::*;
use runmat_value::IntegerStorage;

#[test]
fn typed_integer_group_atoms_and_table_ordering_remain_exact() {
    let large = 9_007_199_254_740_992_u64;
    let value = Value::Tensor(
        Tensor::new_integer(IntegerStorage::U64(vec![large, large + 1]), vec![2, 1]).unwrap(),
    );

    let first = cell_group_atom(&value, 0).unwrap();
    let second = cell_group_atom(&value, 1).unwrap();
    assert_ne!(first, second);
    assert_eq!(compare_table_cells(&value, 0, 1).unwrap(), Ordering::Less);
    assert_eq!(group_atom_label(&second), (large + 1).to_string());
}

#[test]
fn cell_key_string_reads_typed_integer_storage_exactly() {
    let large = 9_007_199_254_740_993_u64;
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![large]), vec![1, 1]).unwrap();

    assert_eq!(
        cell_key_string(&Value::Tensor(tensor), 0).unwrap(),
        "9007199254740993"
    );
}
