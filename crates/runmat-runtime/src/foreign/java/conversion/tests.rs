use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn java_numeric_array_admission_preserves_low_rank_exact_values() {
    for shape in [Vec::new(), vec![2]] {
        let count = shape.iter().product::<usize>();
        let value = Value::Tensor(
            Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX; count]), shape).unwrap(),
        );
        assert_eq!(
            value_to_java(value).unwrap(),
            JavaValue::Array {
                component: JavaParameterType::Object("java.math.BigInteger".into()),
                elements: vec![JavaValue::UnsignedLong(u64::MAX); count],
            }
        );
    }
    let matrix = Value::Tensor(Tensor::new(vec![1.0; 4], vec![2, 2]).unwrap());
    assert!(value_to_java(matrix).is_err());
}

#[test]
fn preserves_signed_and_widened_unsigned_integer_values() {
    assert_eq!(
        value_to_java(Value::Int(IntValue::I32(-7))).unwrap(),
        JavaValue::Int(-7)
    );
    assert_eq!(
        value_to_java(Value::Int(IntValue::U32(u32::MAX))).unwrap(),
        JavaValue::Long(i64::from(u32::MAX))
    );
    assert_eq!(
        value_to_java(Value::Int(IntValue::U64(u64::MAX))).unwrap(),
        JavaValue::UnsignedLong(u64::MAX)
    );
}

#[test]
fn maps_each_numeric_vector_to_an_exact_java_array_component() {
    let cases = [
        (
            IntegerStorage::I8(vec![-8]),
            JavaParameterType::Byte,
            JavaValue::Byte(-8),
        ),
        (
            IntegerStorage::I16(vec![-16]),
            JavaParameterType::Short,
            JavaValue::Short(-16),
        ),
        (
            IntegerStorage::I32(vec![-32]),
            JavaParameterType::Int,
            JavaValue::Int(-32),
        ),
        (
            IntegerStorage::I64(vec![-64]),
            JavaParameterType::Long,
            JavaValue::Long(-64),
        ),
        (
            IntegerStorage::U8(vec![u8::MAX]),
            JavaParameterType::Short,
            JavaValue::Short(i16::from(u8::MAX)),
        ),
        (
            IntegerStorage::U16(vec![u16::MAX]),
            JavaParameterType::Int,
            JavaValue::Int(i32::from(u16::MAX)),
        ),
        (
            IntegerStorage::U32(vec![u32::MAX]),
            JavaParameterType::Long,
            JavaValue::Long(i64::from(u32::MAX)),
        ),
        (
            IntegerStorage::U64(vec![u64::MAX]),
            JavaParameterType::Object("java.math.BigInteger".into()),
            JavaValue::UnsignedLong(u64::MAX),
        ),
    ];

    for (storage, component, element) in cases {
        let value = Value::Tensor(Tensor::new_integer(storage, vec![1, 1]).unwrap());
        assert_eq!(
            value_to_java(value).unwrap(),
            JavaValue::Array {
                component,
                elements: vec![element],
            }
        );
    }
}

#[test]
fn java_arrays_become_row_vectors_without_numeric_widening() {
    let value = array_from_java(
        JavaParameterType::Long,
        vec![JavaValue::Long(i64::MIN), JavaValue::Long(i64::MAX)],
    )
    .unwrap();
    let Value::Tensor(value) = value else {
        panic!("Java long[] must become a numeric tensor");
    };
    assert_eq!(value.shape(), &[1, 2]);
    assert_eq!(
        value.integer_storage(),
        Some(&IntegerStorage::I64(vec![i64::MIN, i64::MAX]))
    );
}

#[test]
fn does_not_treat_runtime_foreign_handles_as_java_object_handles() {
    let reference = runmat_value::ForeignRef::detached(
        runmat_value::ForeignResourceKey {
            host_identity: "java-process".into(),
            handle: 17,
            generation: 4,
        },
        runmat_types::ForeignTypeIdentity {
            family: runmat_java::JAVA_ADAPTER_ID.into(),
            name: "java.lang.Object".into(),
            version: runmat_java::JAVA_ADAPTER_VERSION,
        },
        runmat_types::ForeignOwnership::Shared,
        runmat_types::ForeignAffinity::OriginProcess,
        runmat_types::ForeignLifetime::Session,
    );
    assert!(value_to_java(Value::Foreign(reference)).is_err());
}
