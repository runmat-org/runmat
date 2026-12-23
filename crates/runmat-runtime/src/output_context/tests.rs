use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn direct_guards_remove_their_exact_out_of_order_overlay() {
    let first = push_output_count(1).expect("output-count scope");
    let second = push_output_count(2).expect("output-count scope");
    assert_eq!(requested_output_count(), Some(2));

    drop(first);
    assert_eq!(requested_output_count(), Some(2));
    drop(second);
    assert_eq!(requested_output_count(), None);
}
