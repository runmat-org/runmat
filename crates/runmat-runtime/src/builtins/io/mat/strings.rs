//! MCOS string arrays share the same saveobj schema across MAT containers.
use runmat_value::StringElement;

pub(crate) fn metadata(n: u32) -> Option<Vec<u8>> {
    let length = 48u32.checked_mul(n)?.checked_add(144)?;
    let mut result = Vec::new();
    result.try_reserve_exact(length as usize).ok()?;
    let mut words = |data: &[u32]| result.extend(data.iter().flat_map(|x| x.to_le_bytes()));
    // Class names, class table, saveobj properties, object table, regular
    // properties, dynamic properties, aliases and trailer.
    words(&[
        4,
        2,
        56,
        88,
        96 + 16 * n,
        120 + 40 * n,
        128 + 40 * n,
        136 + 48 * n,
        136 + 48 * n,
        length,
    ]);
    for b in b"any\0string\0\0\0\0\0\0".chunks_exact(4) {
        words(&[u32::from_le_bytes(b.try_into().unwrap())]);
    }
    words(&[0, 0, 0, 0, 0, 2, 0, 0, 0, 0]);
    for i in 0..n {
        words(&[1, 1, 1, i]);
    }
    words(&[0; 6]);
    for i in 1..=n {
        words(&[1, 0, 0, i, 0, i]);
    }
    words(&[0; 4]);
    for _ in 0..n {
        words(&[0, 0]);
    }
    words(&[0, 0]);
    debug_assert_eq!(result.len(), length as usize);
    Some(result)
}
pub(crate) fn payload<'a>(
    dims: &'a [usize],
    values: &'a [StringElement],
) -> impl Iterator<Item = u64> + 'a {
    let lengths = values.iter().map(|value| {
        value
            .as_str()
            .map_or(u64::MAX, |s| s.encode_utf16().count() as u64)
    });
    let mut units = values
        .iter()
        .filter_map(StringElement::as_str)
        .flat_map(str::encode_utf16);
    let packed = std::iter::from_fn(move || {
        let mut word = u64::from(units.next()?);
        for shift in [16, 32, 48] {
            word |= u64::from(units.next().unwrap_or(0)) << shift
        }
        Some(word)
    });
    [1, dims.len() as u64]
        .into_iter()
        .chain(dims.iter().map(|d| *d as u64))
        .chain(lengths)
        .chain(packed)
}
