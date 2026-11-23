use super::*;
use arrow_array::{builder::StringDictionaryBuilder, types::Int8Type, Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};
use std::sync::Arc;

#[test]
fn parquet_arrow_result_frames_keep_exact_types_and_ordinals() {
    let ids = UInt64Array::from(vec![Some(u64::MAX - 1), None]);
    let mut dictionary = StringDictionaryBuilder::<Int8Type>::new();
    dictionary.append("first").unwrap();
    dictionary.append_null();
    let dictionary = dictionary.finish();
    let dictionary_field =
        Field::new("units", dictionary.data_type().clone(), true).with_dict_is_ordered(true);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, true),
        dictionary_field,
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(ids.clone()), Arc::new(dictionary.clone())],
    )
    .unwrap();
    let encoded = encode_parquet_arrow_batch(&batch, 8192).unwrap();
    assert!(encode_parquet_arrow_batch(&batch, encoded.len() - 1).is_err());
    let mut unacknowledged = ParquetPartitionResults::new(Arc::clone(&schema), 2, encoded.len());
    unacknowledged.prepare(0, encoded.clone()).unwrap();
    assert!(unacknowledged.finish(1).is_err());
    let mut selected = ParquetPartitionResults::new(Arc::clone(&schema), 2, encoded.len());
    assert!(selected.prepare(1, encoded.clone()).is_err());
    let mut oversized_backing = Vec::with_capacity(encoded.len() + 1);
    oversized_backing.extend_from_slice(&encoded);
    assert!(selected.prepare(0, oversized_backing).is_err());
    let mut truncated = encoded.clone();
    truncated[4..8].copy_from_slice(&i32::MAX.to_le_bytes());
    assert!(selected.prepare(0, truncated).is_err());
    assert!(selected
        .prepare(0, encoded[..encoded.len() - 1].to_vec())
        .is_err());
    let roundtrip = selected
        .prepare(0, encoded.clone())
        .unwrap()
        .decode()
        .unwrap();
    assert!(selected.prepare(0, encoded.clone()).is_err());
    assert_eq!(roundtrip.column(0).as_any().downcast_ref(), Some(&ids));
    assert_eq!(
        roundtrip.column(1).as_any().downcast_ref(),
        Some(&dictionary)
    );
    assert_eq!(roundtrip.schema().field(1).dict_is_ordered(), Some(true));
    selected.confirm().unwrap();
    assert!(selected.confirm().is_err());
    assert!(selected.prepare(0, encoded.clone()).is_err());
    assert!(selected.prepare(1, encoded.clone()).is_err());
    selected.finish(1).unwrap();

    let unordered = Arc::new(Schema::new(vec![
        schema.field(0).clone(),
        schema.field(1).clone().with_dict_is_ordered(false),
    ]));
    let mut incompatible = ParquetPartitionResults::new(unordered, 2, encoded.len());
    assert!(incompatible.prepare(0, encoded).unwrap().decode().is_err());
}
