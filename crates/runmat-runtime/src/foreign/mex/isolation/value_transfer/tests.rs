use runmat_value::{NumericStorage, Tensor};

use super::*;

#[test]
fn large_typed_values_use_verified_snapshots() {
    let store = SharedSnapshotStore::create().unwrap();
    let value = Value::Tensor(
        Tensor::from_numeric_storage(
            NumericStorage::U64((0..32_768_u64).collect()),
            vec![256, 128],
        )
        .unwrap(),
    );
    let transfer = encode_value_transfer(&value, &store).unwrap();
    assert!(matches!(transfer, MexValueTransfer::Snapshot(_)));
    assert_eq!(
        decode_value_transfer_rooted_value(&transfer, &store)
            .unwrap()
            .value(),
        &value
    );
}
