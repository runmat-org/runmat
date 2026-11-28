use super::*;

#[test]
fn comparison_lists_references_and_this_computer_fastest_first() {
    let this = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let rows = comparison_rows(Some(&this));
    assert_eq!(rows.len(), BENCH_REFERENCES.len() + 1);
    assert_eq!(rows.iter().filter(|row| row.this_computer).count(), 1);
    assert!(rows
        .windows(2)
        .all(|pair| pair[0].total() <= pair[1].total()));
    let table = comparison_table(&rows);
    assert!(table.starts_with("Computer"));
    for heading in ["LU", "FFT", "ODE", "Sparse", "2-D", "3-D", "Total"] {
        assert!(table.lines().next().unwrap().contains(heading), "{heading}");
    }
    assert!(table.contains("This computer"));
    let source = comparison_figure_source(&rows);
    assert!(source.contains("barh(totals);"));
    assert!(source.contains("'This computer'"));
    assert!(source.contains("highlight("));
}

#[test]
fn reference_only_comparison_has_no_local_row() {
    let rows = comparison_rows(None);
    assert_eq!(rows.len(), BENCH_REFERENCES.len());
    assert!(rows.iter().all(|row| !row.this_computer));
    assert!(!comparison_figure_source(&rows).contains("highlight"));
}

#[test]
fn references_are_labelled_and_complete() {
    assert!(!BENCH_REFERENCES.is_empty());
    for reference in BENCH_REFERENCES {
        assert!(!reference.label.is_empty());
        assert!(!reference.measured_with.is_empty());
        assert!(reference
            .times
            .iter()
            .all(|seconds| seconds.is_finite() && *seconds > 0.0));
    }
}
