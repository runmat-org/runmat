use super::*;

#[test]
fn nearest_matches_original_neighbor_oracle_for_all_eight_entry_patterns() {
    for pattern in 0..256u16 {
        for step in [1, 2] {
            let original: Vec<StringElement> = (0..8)
                .map(|index| {
                    if pattern & (1 << index) == 0 {
                        format!("value-{index}").into()
                    } else {
                        StringElement::Missing
                    }
                })
                .collect();
            let mut data = vec![StringElement::text("other-line"); 8 * step + 1];
            for (index, value) in original.iter().enumerate() {
                data[1 + index * step] = value.clone();
            }
            fill_nearest_line_text(&mut data, 1, 8, step);
            for (index, value) in original.iter().enumerate() {
                let expected = if !is_missing_text(value) {
                    value.clone()
                } else {
                    original
                        .iter()
                        .enumerate()
                        .filter(|(_, value)| !is_missing_text(value))
                        .min_by_key(|(source, _)| (index.abs_diff(*source), *source))
                        .map_or_else(|| StringElement::Missing, |(_, value)| value.clone())
                };
                assert_eq!(
                    data[1 + index * step],
                    expected,
                    "pattern {pattern}, step {step}, index {index}"
                );
            }
            assert!(data
                .iter()
                .enumerate()
                .filter(|(index, _)| *index == 0 || (index - 1) % step != 0)
                .all(|(_, value)| value == "other-line"));
        }
    }
}
