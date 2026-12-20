pub(in crate::builtins::cells::core) fn column_major_coordinates(
    mut linear: usize,
    shape: &[usize],
) -> Vec<usize> {
    shape
        .iter()
        .map(|extent| {
            if *extent == 0 {
                0
            } else {
                let coordinate = linear % *extent;
                linear /= *extent;
                coordinate
            }
        })
        .collect()
}

#[cfg(test)]
mod tests;
