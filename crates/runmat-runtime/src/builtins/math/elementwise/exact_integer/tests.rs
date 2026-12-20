use super::*;

#[test]
fn accepts_signed_and_unsigned_binary64_boundaries() {
    let boundary = 1_u64 << 53;
    assert!(is_exact_binary64(&IntegerStorage::I64(vec![
        -(boundary as i64),
        boundary as i64,
    ])));
    assert!(is_exact_binary64(&IntegerStorage::U64(vec![boundary])));
}

#[test]
fn rejects_values_beyond_binary64_exact_integer_range() {
    let beyond = (1_u64 << 53) + 1;
    assert!(!is_exact_binary64(&IntegerStorage::I64(vec![
        -(beyond as i64),
        beyond as i64,
    ])));
    assert!(!is_exact_binary64(&IntegerStorage::U64(vec![beyond])));
}

#[test]
fn all_narrow_integer_storage_is_exact() {
    assert!(is_exact_binary64(&IntegerStorage::I32(vec![
        i32::MIN,
        i32::MAX
    ])));
    assert!(is_exact_binary64(&IntegerStorage::U32(vec![
        u32::MIN,
        u32::MAX
    ])));
}
