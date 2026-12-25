use super::*;

#[test]
fn geometry_overflow_is_an_image_error_before_allocation() {
    let error = samples(usize::MAX, 2, 4).expect_err("geometry must overflow");
    assert_eq!(error.identifier(), IMWRITE_ERROR_INVALID_IMAGE.identifier);
    let error = samples(usize::MAX / 2, 1, 3).expect_err("channels must overflow");
    assert_eq!(error.identifier(), IMWRITE_ERROR_INVALID_IMAGE.identifier);
    assert_eq!(samples(2, 3, 4).unwrap(), 24);
}

#[test]
fn native_byte_capacity_rejects_before_reservation() {
    let too_many_u16 = (isize::MAX as usize / std::mem::size_of::<u16>()) + 1;
    let error = reserve::<u16>(too_many_u16).expect_err("unaddressable allocation");
    assert_eq!(error.identifier(), IMWRITE_ERROR_INVALID_IMAGE.identifier);
    let error = reserve::<u16>(usize::MAX).expect_err("byte multiplication overflow");
    assert_eq!(error.identifier(), IMWRITE_ERROR_INVALID_IMAGE.identifier);
    assert!(reserve::<u16>(3).unwrap().capacity() >= 3);
}
