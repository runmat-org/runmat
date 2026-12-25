use runmat_value::IntegerStorage;

const MAX_EXACT_BINARY64_INTEGER: i128 = 1_i128 << 53;

pub(super) fn is_exact_binary64(storage: &IntegerStorage) -> bool {
    match storage {
        IntegerStorage::I8(_) | IntegerStorage::I16(_) | IntegerStorage::I32(_) => true,
        IntegerStorage::I64(values) => values.iter().all(|&value| {
            (-MAX_EXACT_BINARY64_INTEGER..=MAX_EXACT_BINARY64_INTEGER).contains(&i128::from(value))
        }),
        IntegerStorage::U8(_) | IntegerStorage::U16(_) | IntegerStorage::U32(_) => true,
        IntegerStorage::U64(values) => values
            .iter()
            .all(|&value| u128::from(value) <= MAX_EXACT_BINARY64_INTEGER as u128),
    }
}

#[cfg(test)]
mod tests;
