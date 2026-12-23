use super::*;

#[test]
fn immutable_cast_adopts_exact_input_alias_without_retiring_caller() {
    super::super::super::cast_owner_tests::immutable_cast_adopts_exact_input_alias_without_retiring_caller(
            CAST_PRECISION,
            |handle, borrowed| futures::executor::block_on(cast_from_gpu(handle, borrowed)),
        );
}

#[test]
fn immutable_cast_rejects_unrelated_borrowed_prototype_alias() {
    super::super::super::cast_owner_tests::immutable_cast_rejects_unrelated_borrowed_prototype_alias(
            CAST_PRECISION,
            |handle, borrowed| futures::executor::block_on(cast_from_gpu(handle, borrowed)),
        );
}
