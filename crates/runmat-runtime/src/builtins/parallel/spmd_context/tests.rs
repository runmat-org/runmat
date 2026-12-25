use super::*;

#[test]
fn serial_context_is_one_based_for_all_four_bindings() {
    let readers: [fn() -> crate::BuiltinResult<Value>; 4] = [
        spmd_index_builtin,
        spmd_size_builtin,
        labindex_builtin,
        numlabs_builtin,
    ];
    for read in readers {
        assert_eq!(read().unwrap(), Value::Num(1.0));
    }
}

#[test]
fn every_binding_rejects_excess_outputs_before_context_read() {
    let _guard = crate::output_count::push_output_count(Some(2)).expect("output-count scope");
    struct Case {
        read: fn() -> crate::BuiltinResult<Value>,
        expected: Option<&'static str>,
    }
    let cases = [
        Case {
            read: spmd_index_builtin,
            expected: SPMD_INDEX_TOO_MANY_OUTPUTS.identifier,
        },
        Case {
            read: spmd_size_builtin,
            expected: SPMD_SIZE_TOO_MANY_OUTPUTS.identifier,
        },
        Case {
            read: labindex_builtin,
            expected: LABINDEX_TOO_MANY_OUTPUTS.identifier,
        },
        Case {
            read: numlabs_builtin,
            expected: NUMLABS_TOO_MANY_OUTPUTS.identifier,
        },
    ];
    for Case { read, expected } in cases {
        assert_eq!(read().unwrap_err().identifier(), expected);
    }
}
