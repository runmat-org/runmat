//! The closest accepted name for one no rule reads.

/// `; did you mean `<name>`?` for the closest of `accepted`, or nothing when none is close: at
/// most one edit per three characters, and at least one.
pub fn did_you_mean<'a>(written: &str, accepted: impl IntoIterator<Item = &'a str>) -> String {
    let limit = (written.chars().count() / 3).max(1);
    accepted
        .into_iter()
        .map(|name| (edits(written, name), name))
        .filter(|(distance, _)| *distance <= limit)
        .min()
        .map(|(_, name)| format!("; did you mean `{name}`?"))
        .unwrap_or_default()
}

/// The Levenshtein distance of two names.
fn edits(left: &str, right: &str) -> usize {
    let right = right.chars().collect::<Vec<_>>();
    let mut row = (0..=right.len()).collect::<Vec<_>>();
    for (index, character) in left.chars().enumerate() {
        let mut diagonal = row[0];
        row[0] = index + 1;
        for (column, other) in right.iter().enumerate() {
            let substituted = diagonal + usize::from(character != *other);
            diagonal = row[column + 1];
            row[column + 1] = substituted.min(diagonal + 1).min(row[column] + 1);
        }
    }
    row[right.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_close_name_is_suggested_and_a_distant_one_is_not() {
        let accepted = ["load_cases", "initial_conditions", "time_step"];
        assert_eq!(
            did_you_mean("load_case", accepted),
            "; did you mean `load_cases`?"
        );
        assert_eq!(
            did_you_mean("timestep", accepted),
            "; did you mean `time_step`?"
        );
        assert_eq!(did_you_mean("banana", accepted), "");
    }
}
