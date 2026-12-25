use super::*;
use crate::value::{
    CharacterEncoding, DenseValue, ElementType, SparseValue, StructField, ValueLimits,
};
use std::cell::RefCell;
use std::collections::HashMap;

#[derive(Default)]
struct Memory(RefCell<HashMap<Digest, Vec<u8>>>);

impl StoredValueStore for Memory {
    fn write(
        &self,
        encode: &mut dyn FnMut(&mut dyn Write) -> std::io::Result<()>,
    ) -> std::io::Result<(Digest, u64)> {
        let mut bytes = Vec::new();
        encode(&mut bytes)?;
        let digest = Digest::sha256(&bytes);
        let length = bytes.len() as u64;
        self.0.borrow_mut().insert(digest, bytes);
        Ok((digest, length))
    }
    fn read(
        &self,
        digest: Digest,
        length: u64,
        decode: &mut dyn FnMut(&mut dyn Read) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        let objects = self.0.borrow();
        let bytes = objects.get(&digest).expect("stored object");
        assert_eq!(bytes.len() as u64, length);
        decode(&mut bytes.as_slice())
    }
}

fn inline(value: InlineValue) -> ValuePayload {
    ValuePayload::Inline(Box::new(value))
}

fn dense(element_type: ElementType, elements: u64) -> ValuePayload {
    let bytes = elements * element_type.byte_width();
    inline(InlineValue::Dense(DenseValue {
        element_type,
        shape: vec![elements, 1],
        little_endian_data: (0..bytes).map(|index| (index % 251) as u8).collect(),
    }))
}

fn samples() -> Vec<ValuePayload> {
    vec![
        dense(ElementType::F64, 1_000_000),
        dense(ElementType::F32, 300_000),
        dense(ElementType::ComplexF64, 100_000),
        dense(ElementType::I16, 700_000),
        dense(ElementType::F64, 3),
        dense(ElementType::F64, 0),
        inline(InlineValue::Char {
            encoding: CharacterEncoding::Utf16CodeUnitsV1,
            shape: vec![1, 400_000],
            code_units: (0..400_000u32).map(|unit| unit as u16).collect(),
        }),
        inline(InlineValue::Sparse(SparseValue {
            element_type: ElementType::F64,
            rows: 50_000,
            columns: 2,
            column_offsets: vec![0, 0, 50_000],
            row_indices: (0..50_000).collect(),
            little_endian_data: vec![7; 400_000],
        })),
        inline(InlineValue::Struct(vec![
            StructField {
                name: "a".into(),
                value: inline(InlineValue::Cell {
                    shape: vec![1, 2],
                    values: vec![
                        dense(ElementType::U8, 2_000_000),
                        inline(InlineValue::StringArray {
                            shape: vec![1, 2],
                            values: vec!["x".repeat(3_000_000).into(), "π".into()],
                        }),
                    ],
                }),
            },
            StructField {
                name: "b".into(),
                value: inline(InlineValue::F64Bits(f64::NAN.to_bits())),
            },
        ])),
    ]
}

#[test]
fn large_arrays_leave_the_message_and_come_back_unchanged() {
    let original = samples();
    assert!(ValuePayload::validate_all(&original, ValueLimits::default()).is_err());
    let store = Memory::default();
    let mut message = original.clone();
    store_large_arrays(&mut message, &store).unwrap();
    ValuePayload::validate_all(&message, ValueLimits::default()).unwrap();
    assert!(serde_json::to_vec(&message).unwrap().len() < 16 * 1024);
    assert_eq!(message[4], original[4]);
    assert!(stored_array_bytes(&message) > 8_000_000);
    load_stored_arrays(&mut message, &store).unwrap();
    assert_eq!(message, original);
}

#[test]
fn many_medium_arrays_leave_the_message_and_small_messages_stay() {
    let store = Memory::default();
    let mut small = vec![dense(ElementType::F64, 5_000); 5];
    let kept = small.clone();
    store_large_arrays(&mut small, &store).unwrap();
    assert_eq!(small, kept);
    assert!(store.0.borrow().is_empty());
    let mut many = vec![dense(ElementType::F64, 5_000); 100];
    let original = many.clone();
    store_large_arrays(&mut many, &store).unwrap();
    ValuePayload::validate_all(&many, ValueLimits::default()).unwrap();
    assert_eq!(store.0.borrow().len(), 1, "equal arrays share one object");
    load_stored_arrays(&mut many, &store).unwrap();
    assert_eq!(many, original);
}

#[test]
fn damaged_stored_values_are_refused() {
    let mut values = samples();
    let original = values.clone();
    let mut bytes = Vec::new();
    write_stored_values(&mut values, &mut bytes).unwrap();
    assert_eq!(values, original);
    let maximum = bytes.len() as u64;
    assert_eq!(
        read_stored_values(&mut bytes.as_slice(), maximum).unwrap(),
        original
    );
    assert!(read_stored_values(&mut &bytes[..bytes.len() - 1], maximum).is_err());
    assert!(read_stored_values(&mut bytes.as_slice(), 1_000_000).is_err());
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(read_stored_values(&mut longer.as_slice(), maximum).is_err());
    bytes[0] ^= 1;
    assert!(read_stored_values(&mut bytes.as_slice(), maximum).is_err());
}
