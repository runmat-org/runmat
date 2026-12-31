//! Runtime binding for canonical class/category membership query.
use crate::builtins::introspection::class_identity::value_is_instance_of;
use crate::builtins::logical::tests::metadata::MetadataBoundary;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use runmat_accelerate_api::{handle_integer_type, handle_is_logical};
use runmat_builtins::{BuiltinErrorDescriptor, ISA_ERROR_TYPE_NAME_INVALID};
use runmat_macros::runtime_builtin;
mod designator;
use designator::IsaTypeDesignator;
use runmat_value::Value;

#[runtime_builtin(
    name = "isa",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::isa"
)]
fn isa_builtin(value: Value, class_designator: Value) -> crate::BuiltinResult<Value> {
    let type_name = parse_type_name(&class_designator)?;
    let result = value_is_a(&value, &type_name);
    Ok(Value::Bool(result))
}

fn parse_type_name(value: &Value) -> BuiltinResult<Option<IsaTypeDesignator>> {
    match value {
        Value::String(runmat_value::StringElement::Text(s)) => Ok(IsaTypeDesignator::parse(s)),
        Value::StringArray(sa) => {
            if sa.rows == 1 && sa.cols == 1 && !sa.data().is_empty() && !sa.data()[0].is_missing() {
                Ok(IsaTypeDesignator::parse(
                    sa.data()[0].as_str().expect("checked nonmissing string"),
                ))
            } else {
                Err(isa_error(&ISA_ERROR_TYPE_NAME_INVALID).into())
            }
        }
        Value::CharArray(ca) => {
            if ca.rows == 1 {
                let text = super::text::decode_utf16_with_error(ca.data(), || {
                    isa_error(&ISA_ERROR_TYPE_NAME_INVALID).into()
                })?;
                Ok(IsaTypeDesignator::parse(&text))
            } else {
                Err(isa_error(&ISA_ERROR_TYPE_NAME_INVALID).into())
            }
        }
        _ => Err(isa_error(&ISA_ERROR_TYPE_NAME_INVALID).into()),
    }
}

fn isa_error(error: &'static BuiltinErrorDescriptor) -> RuntimeError {
    let mut builder = build_runtime_error(error.message).with_builtin("isa");
    if let Some(identifier) = error.identifier {
        builder = builder.with_identifier(identifier);
    }
    builder.build()
}

fn value_is_a(value: &Value, requested: &Option<IsaTypeDesignator>) -> bool {
    let Some(requested) = requested else {
        return false;
    };
    if matches!(value, Value::GpuTensor(handle) if runmat_accelerate_api::handle_is_explicit(handle))
    {
        return requested.concrete_is(runmat_types::standard::GPU_ARRAY);
    }
    match requested {
        IsaTypeDesignator::Numeric => is_numeric(value),
        IsaTypeDesignator::Float => is_float(value),
        IsaTypeDesignator::Integer => is_integer(value),
        IsaTypeDesignator::Logical => is_logical(value),
        IsaTypeDesignator::Character => matches!(value, Value::CharArray(_)),
        IsaTypeDesignator::String => matches!(value, Value::String(_) | Value::StringArray(_)),
        IsaTypeDesignator::Cell => matches!(value, Value::Cell(_)),
        IsaTypeDesignator::Struct => matches!(value, Value::Struct(_) | Value::StructArray(_)),
        IsaTypeDesignator::FunctionHandle => value.is_function_handle(),
        IsaTypeDesignator::GpuArray => false,
        IsaTypeDesignator::Listener => matches!(value, Value::Listener(_)),
        IsaTypeDesignator::MetaClass => matches!(value, Value::ClassRef(_)),
        IsaTypeDesignator::Exception => matches!(value, Value::MException(_)),
        IsaTypeDesignator::Handle => is_handle_like(value),
        IsaTypeDesignator::Concrete(class) => value_is_instance_of(value, class),
    }
}

/// Share `isa(value, "integer")` with metadata-only variable selectors.
pub(in crate::builtins) fn matches_integer_category(value: &Value) -> bool {
    value_is_a(value, &Some(IsaTypeDesignator::Integer))
}

fn is_numeric(value: &Value) -> bool {
    match value {
        Value::Num(_)
        | Value::Tensor(_)
        | Value::ComplexTensor(_)
        | Value::Complex(_, _)
        | Value::Int(_) => true,
        Value::SparseTensor(sparse) => !sparse.is_logical(),
        Value::GpuTensor(handle) => !handle_is_logical(handle),
        Value::Object(object) => object.half_array().is_some(),
        _ => false,
    }
}

#[runtime_builtin(
    name = "isfloat",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::isa"
)]
fn isfloat_builtin(value: Value) -> crate::BuiltinResult<Value> {
    const BOUNDARY: MetadataBoundary =
        MetadataBoundary::new(&runmat_builtins::ISFLOAT_CATALOG_ENTRY);
    BOUNDARY.execute(value)
}

pub(in crate::builtins) fn is_float(value: &Value) -> bool {
    match value {
        Value::Num(_) | Value::Complex(_, _) => true,
        Value::Tensor(tensor) => tensor.integer_storage().is_none(),
        Value::ComplexTensor(tensor) => tensor.integer_storage().is_none(),
        Value::SparseTensor(sparse) => !sparse.is_logical() && sparse.integer_storage().is_none(),
        Value::GpuTensor(handle) => {
            !handle_is_logical(handle) && handle_integer_type(handle).is_none()
        }
        Value::Object(object) => object.half_array().is_some(),
        _ => false,
    }
}

#[runtime_builtin(
    name = "isinteger",
    binding_variant = "default",
    builtin_path = "crate::builtins::introspection::isa"
)]
fn isinteger_builtin(value: Value) -> crate::BuiltinResult<Value> {
    const BOUNDARY: MetadataBoundary =
        MetadataBoundary::new(&runmat_builtins::ISINTEGER_CATALOG_ENTRY);
    BOUNDARY.execute(value)
}

pub(in crate::builtins) fn is_integer(value: &Value) -> bool {
    match value {
        Value::Int(_) => true,
        Value::Tensor(tensor) => tensor.integer_storage().is_some(),
        Value::ComplexTensor(tensor) => tensor.integer_storage().is_some(),
        Value::SparseTensor(sparse) => sparse.integer_storage().is_some(),
        Value::GpuTensor(handle) => handle_integer_type(handle).is_some(),
        _ => false,
    }
}

fn is_logical(value: &Value) -> bool {
    match value {
        Value::Bool(_) | Value::LogicalArray(_) => true,
        Value::SparseTensor(sparse) => sparse.is_logical(),
        Value::GpuTensor(handle) => handle_is_logical(handle),
        _ => false,
    }
}

fn is_handle_like(value: &Value) -> bool {
    match value {
        Value::HandleObject(_) | Value::Listener(_) => true,
        Value::ObjectArray(_) | Value::Object(_) => {
            value_is_instance_of(value, &runmat_types::standard::HANDLE.owned())
        }
        _ => false,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::builtins::common::{gpu_helpers, test_support};
    use runmat_accelerate_api::{HostIntegerDataView, HostIntegerTensorView, HostTensorView};
    use runmat_value::{
        CellArray, CharArray, ComplexTensor, HandleRef, IntValue, IntegerComplexStorage,
        IntegerStorage, Listener, LogicalArray, ObjectInstance, SparseTensor, StringArray, Tensor,
    };
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_CLASS_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn test_handle_target() -> runmat_gc::GcHandle {
        runmat_gc::gc_allocate(Value::Num(0.0)).expect("gc allocation")
    }

    fn unique_class_name(prefix: &str) -> String {
        let id = TEST_CLASS_COUNTER.fetch_add(1, Ordering::Relaxed);
        format!("{}_{}", prefix, id)
    }

    fn error_message(err: crate::RuntimeError) -> String {
        err.message().to_string()
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_reports_expected_results_for_doubles() {
        let double_result = isa_builtin(Value::Num(42.0), Value::from("double")).expect("isa");
        assert_eq!(double_result, Value::Bool(true));

        let numeric_result = isa_builtin(Value::Num(42.0), Value::from("numeric")).expect("isa");
        assert_eq!(numeric_result, Value::Bool(true));

        let integer_result = isa_builtin(Value::Num(42.0), Value::from("integer")).expect("isa");
        assert_eq!(integer_result, Value::Bool(false));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_integer_category_matches_int_values() {
        for value in [Value::Num(1.0), Value::Bool(true), Value::from("1")] {
            assert_eq!(isinteger_builtin(value).unwrap(), Value::Bool(false));
        }
        let value = Value::Int(IntValue::I16(12));
        let int_result = isa_builtin(value.clone(), Value::from("integer")).expect("isa");
        assert_eq!(int_result, Value::Bool(true));

        let float_result = isa_builtin(value, Value::from("float")).expect("isa");
        assert_eq!(float_result, Value::Bool(false));
    }

    #[test]
    fn isa_integer_category_matches_exact_integer_arrays() {
        let dense = Value::Tensor(
            Tensor::new_integer(
                IntegerStorage::U64(vec![u64::MAX, 9_007_199_254_740_993]),
                vec![1, 2],
            )
            .expect("uint64 tensor"),
        );
        assert_eq!(isinteger_builtin(dense.clone()).unwrap(), Value::Bool(true));
        assert_eq!(
            isa_builtin(dense.clone(), Value::from("integer")).expect("isa"),
            Value::Bool(true)
        );
        assert_eq!(
            isa_builtin(dense.clone(), Value::from("float")).expect("isa"),
            Value::Bool(false)
        );
        assert_eq!(
            isa_builtin(dense, Value::from("uint64")).expect("isa"),
            Value::Bool(true)
        );

        let sparse = Value::SparseTensor(
            SparseTensor::new_integer(
                2,
                1,
                vec![0, 1],
                vec![1],
                IntegerStorage::I64(vec![i64::MIN]),
            )
            .expect("int64 sparse"),
        );
        assert_eq!(
            isinteger_builtin(sparse.clone()).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            isa_builtin(sparse.clone(), Value::from("integer")).expect("isa"),
            Value::Bool(true)
        );
        assert_eq!(
            isa_builtin(sparse.clone(), Value::from("float")).expect("isa"),
            Value::Bool(false)
        );
        assert_eq!(
            isa_builtin(sparse, Value::from("int64")).expect("isa"),
            Value::Bool(true)
        );

        let typed_complex = Value::ComplexTensor(
            ComplexTensor::new_integer(
                IntegerComplexStorage::new(
                    IntegerStorage::I16(vec![-1, i16::MAX]),
                    IntegerStorage::I16(vec![2, i16::MIN]),
                )
                .expect("matching complex integer storage"),
                vec![1, 2],
            )
            .expect("typed complex integer tensor"),
        );
        assert_eq!(
            isinteger_builtin(typed_complex.clone()).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            isa_builtin(typed_complex.clone(), Value::from("integer")).expect("isa"),
            Value::Bool(true)
        );
        assert_eq!(
            isa_builtin(typed_complex.clone(), Value::from("float")).expect("isa"),
            Value::Bool(false)
        );
        assert_eq!(
            isa_builtin(typed_complex, Value::from("int16")).expect("isa"),
            Value::Bool(true)
        );
    }

    #[test]
    fn isa_float_category_excludes_only_integer_backed_numeric_arrays() {
        let dense_float =
            Value::Tensor(Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("double tensor"));
        assert_eq!(
            isa_builtin(dense_float, Value::from("float")).expect("isa"),
            Value::Bool(true)
        );

        let sparse_float = Value::SparseTensor(
            SparseTensor::new(2, 1, vec![0, 1], vec![1], vec![2.5]).expect("double sparse"),
        );
        assert_eq!(
            isa_builtin(sparse_float, Value::from("float")).expect("isa"),
            Value::Bool(true)
        );

        let complex_float = Value::ComplexTensor(
            ComplexTensor::new(vec![(1.0, 2.0)], vec![1, 1]).expect("double complex tensor"),
        );
        assert_eq!(
            isa_builtin(complex_float, Value::from("float")).expect("isa"),
            Value::Bool(true)
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_handles_logical_and_char_types() {
        let logical = Value::LogicalArray(LogicalArray::new(vec![1], vec![1]).unwrap());
        assert_eq!(
            isa_builtin(logical, Value::from("logical")).expect("isa"),
            Value::Bool(true)
        );

        let char_array = Value::CharArray(CharArray::new_row("RunMat"));
        assert_eq!(
            isa_builtin(char_array, Value::from("char")).expect("isa"),
            Value::Bool(true)
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_string_and_struct_detection() {
        let string_scalar = Value::String("runmat".into());
        assert_eq!(
            isa_builtin(string_scalar, Value::from("string")).expect("isa"),
            Value::Bool(true)
        );

        let mut st = runmat_value::UnboundedStructValueBuilder::new();
        st.fields.insert("field".into(), Value::Num(1.0));
        assert_eq!(
            isa_builtin(Value::Struct(st.finish()), Value::from("struct")).expect("isa"),
            Value::Bool(true)
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_cell_and_function_handle() {
        let cell = Value::Cell(CellArray::new(vec![Value::Num(1.0)], 1, 1).unwrap());
        assert_eq!(
            isa_builtin(cell, Value::from("cell")).expect("isa"),
            Value::Bool(true)
        );

        let func = Value::FunctionHandle("sin".into());
        assert_eq!(
            isa_builtin(func, Value::from("function_handle")).expect("isa"),
            Value::Bool(true)
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_distinguishes_automatic_numeric_class_from_explicit_wrapper() {
        test_support::with_test_provider(|provider| {
            let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
            let view = HostTensorView {
                data: &tensor.materialize_f64(),
                shape: tensor.shape(),
            };
            let handle = provider.upload(&view).expect("upload");
            let caller_alias = handle.clone();
            let lease = handle.allocation_lease().downgrade();
            let original = handle.wire_descriptor();
            provider.reset_telemetry();
            let gpu_value = Value::GpuTensor(handle);

            let numeric = isa_builtin(gpu_value.clone(), Value::from("numeric")).expect("isa");
            assert_eq!(numeric, Value::Bool(true));

            let double = isa_builtin(gpu_value.clone(), Value::from("double")).expect("isa");
            assert_eq!(double, Value::Bool(true));
            assert_eq!(
                isa_builtin(gpu_value.clone(), Value::from("gpuArray")).expect("automatic isa"),
                Value::Bool(false)
            );
            let Value::GpuTensor(handle) = gpu_value else {
                unreachable!()
            };
            let gpu_value = Value::GpuTensor(
                handle
                    .with_provenance(runmat_accelerate_api::GpuHandleProvenance::Explicit)
                    .expect("explicit immutable view"),
            );
            drop(handle);
            assert_eq!(
                isa_builtin(gpu_value.clone(), Value::from("gpuArray")).expect("explicit isa"),
                Value::Bool(true)
            );
            assert_eq!(
                isa_builtin(gpu_value, Value::from("numeric")).expect("wrapper category"),
                Value::Bool(false)
            );
            assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
            assert_eq!(caller_alias.wire_descriptor(), original);
            assert!(lease.acquire().is_some());
            drop(caller_alias);
            assert!(lease.acquire().is_none());
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_gpu_logical_handles_preserve_automatic_transparency() {
        test_support::with_test_provider(|provider| {
            let handle = provider
                .upload_logical(&runmat_accelerate_api::HostLogicalTensorView {
                    data: &[1, 0, 1, 0],
                    shape: &[2, 2],
                })
                .expect("logical producer upload");
            let lease = handle.allocation_lease().downgrade();
            let original = handle.wire_descriptor();
            let logical_value =
                gpu_helpers::logical_gpu_value(handle.clone()).expect("adopt logical output");
            provider.reset_telemetry();

            let logical = isa_builtin(logical_value.clone(), Value::from("logical")).expect("isa");
            assert_eq!(logical, Value::Bool(true));

            let numeric =
                isa_builtin(logical_value, Value::from("numeric")).expect("isa numeric false");
            assert_eq!(numeric, Value::Bool(false));
            assert_eq!(provider.telemetry_snapshot().download_bytes, 0);
            assert_eq!(handle.wire_descriptor(), original);
            assert!(lease.acquire().is_some());
            drop(handle);
            assert!(lease.acquire().is_none());
        });
    }

    #[test]
    fn isa_gpu_integer_handles_preserve_automatic_transparency() {
        test_support::with_test_provider(|provider| {
            let values = [u64::MAX, 9_007_199_254_740_993];
            let shape = [1usize, 2usize];
            let handle = provider
                .upload_integer(&HostIntegerTensorView {
                    data: HostIntegerDataView::U64(&values),
                    shape: &shape,
                })
                .expect("upload integer gpu tensor");
            let gpu_value = Value::GpuTensor(handle);

            assert_eq!(
                isa_builtin(gpu_value.clone(), Value::from("gpuArray")).expect("isa gpuArray"),
                Value::Bool(false)
            );
            assert_eq!(
                isa_builtin(gpu_value.clone(), Value::from("numeric")).expect("isa numeric"),
                Value::Bool(true)
            );
            assert_eq!(
                isa_builtin(gpu_value.clone(), Value::from("integer")).expect("isa integer"),
                Value::Bool(true)
            );
            assert_eq!(
                isa_builtin(gpu_value, Value::from("float")).expect("isa float"),
                Value::Bool(false)
            );
        });
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_handle_aliases_and_inheritance() {
        let handle = HandleRef {
            class_name: "TestHandle".into(),
            target: test_handle_target(),
            valid: true,
        };
        assert_eq!(
            isa_builtin(Value::HandleObject(handle), Value::from("handle")).expect("isa"),
            Value::Bool(true)
        );

        // Register a class that derives from handle and ensure inheritance is respected.
        let class_name = "pkg.TestHandle";
        let def = crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: class_name.into(),
            parent: Some("handle".into()),
            properties: HashMap::new(),
            methods: HashMap::new(),
        };
        crate::class_registry::register_class(def);
        let obj = Value::Object(ObjectInstance::new(class_name));
        let handle_result = isa_builtin(obj.clone(), Value::from("handle")).expect("isa");
        assert_eq!(handle_result, Value::Bool(true));
        let exact = isa_builtin(obj, Value::from(class_name)).expect("isa");
        assert_eq!(exact, Value::Bool(true));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_inheritance_walk_handles_parent_cycles() {
        let class_a = unique_class_name("runmat.unittest.CycleA");
        let class_b = unique_class_name("runmat.unittest.CycleB");

        crate::class_registry::register_class(crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: class_a.clone().into(),
            parent: Some(class_b.clone().into()),
            properties: HashMap::new(),
            methods: HashMap::new(),
        });
        crate::class_registry::register_class(crate::class_registry::RuntimeClass {
            display: None,
            events: Default::default(),
            name: class_b.clone().into(),
            parent: Some(class_a.clone().into()),
            properties: HashMap::new(),
            methods: HashMap::new(),
        });

        let obj = Value::Object(ObjectInstance::new(class_a.clone()));
        let not_found = isa_builtin(obj.clone(), Value::from("nonexistentType")).expect("isa");
        assert_eq!(not_found, Value::Bool(false));

        let parent_match = isa_builtin(obj, Value::from(class_b)).expect("isa");
        assert_eq!(parent_match, Value::Bool(true));
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_listener_alias_matches() {
        let listener = Listener {
            lifetime: None,
            id: 1,
            target: test_handle_target(),
            target_class_name: "EventTarget".into(),
            event_name: "Changed".into(),
            callback: test_handle_target(),
            enabled: true,
            valid: true,
        };
        let value = Value::Listener(listener);
        assert_eq!(
            isa_builtin(value.clone(), Value::from("listener")).expect("isa"),
            Value::Bool(true)
        );
        assert_eq!(
            isa_builtin(value.clone(), Value::from("event.listener")).expect("isa"),
            Value::Bool(true)
        );
        assert_eq!(
            isa_builtin(value, Value::from("handle")).expect("isa"),
            Value::Bool(true)
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_meta_class_detection() {
        let meta = Value::ClassRef("Point".into());
        assert_eq!(
            isa_builtin(meta, Value::from("meta.class")).expect("isa"),
            Value::Bool(true)
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    fn isa_errors_on_invalid_type_designator() {
        let type_array = Value::StringArray(
            StringArray::new(vec!["double".into(), "single".into()], vec![1, 2]).unwrap(),
        );
        let err = isa_builtin(Value::Num(1.0), type_array).unwrap_err();
        let message = error_message(err);
        assert_eq!(
            message,
            "isa: TYPE must be a string scalar or character vector"
        );
    }

    #[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
    #[test]
    #[cfg(feature = "wgpu")]
    fn isa_automatic_wgpu_value_matches_underlying_numeric_class() {
        use runmat_accelerate::backend::wgpu::provider::ensure_wgpu_provider;

        let provider = match ensure_wgpu_provider() {
            Ok(Some(p)) => p,
            _ => return,
        };

        let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).unwrap();
        let handle = crate::builtins::common::gpu_helpers::upload_tensor(provider, &tensor)
            .expect("wgpu upload");
        let value = Value::GpuTensor(handle);

        let numeric = isa_builtin(value.clone(), Value::from("numeric")).expect("isa numeric");
        assert_eq!(numeric, Value::Bool(true));

        let dbl = isa_builtin(value, Value::from("double")).expect("isa double");
        assert_eq!(dbl, Value::Bool(true));
    }
}
