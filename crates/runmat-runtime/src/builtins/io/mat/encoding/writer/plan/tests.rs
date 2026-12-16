use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn oversized_enclosing_matrix_rejects_without_a_payload_allocation() {
    let owner = MatEncodingOwner::Save;
    let mut payload = MatrixPayload::new();
    payload
        .add(u32::MAX as usize, owner)
        .expect("maximum tag length");
    let error = payload
        .add(16, owner)
        .expect_err("enclosing matrix length must be bounded before encoding");
    assert_eq!(error.identifier(), Some("RunMat:save:Io"));
    assert!(error.message().contains("uint32 length"));
    assert_eq!(tagged_length(8, owner).expect("aligned tag"), 16);
    assert_eq!(tagged_length(9, owner).expect("padded tag"), 24);
}
