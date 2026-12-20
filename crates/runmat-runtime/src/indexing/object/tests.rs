use runmat_value::{ObjectInstance, Value};

use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn numeric_delete_rhs_uses_exact_empty_shape_cardinality() {
    let scalar = Value::Tensor(runmat_value::Tensor::new(vec![0.0], Vec::new()).unwrap());
    let empty = Value::Tensor(runmat_value::Tensor::new(Vec::new(), vec![0]).unwrap());
    assert!(!is_empty_delete_rhs(&scalar));
    assert!(is_empty_delete_rhs(&empty));
}

fn object(name: &str) -> Value {
    let mut object = ObjectInstance::new("parallel.FevalFuture");
    object.replace_property_unbounded("Name".into(), Value::String(name.into()));
    Value::Object(object)
}

#[test]
fn contiguous_linear_assignment_promotes_a_scalar_to_a_row_array() {
    let value = assign_scalar_indices(object("first"), &[2], object("second"), false)
        .expect("contiguous object assignment");
    let Value::ObjectArray(array) = value else {
        panic!("expected object array");
    };
    assert_eq!(array.shape(), &[1, 2]);
    assert_eq!(array.len(), 2);
}

#[test]
fn assignment_rejects_class_drift_and_gap_filling_without_a_constructor() {
    let mut other = ObjectInstance::new("Other");
    other.replace_property_unbounded("Name".into(), Value::String("other".into()));
    assert!(assign_scalar_indices(object("first"), &[2], Value::Object(other), false).is_err());
    let error = assign_scalar_indices(object("first"), &[3], object("third"), false)
        .expect_err("gap requires class construction");
    assert_eq!(
        error.identifier(),
        Some("RunMat:ObjectArrayDefaultConstructionRequired")
    );
}
