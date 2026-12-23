use super::*;

#[test]
fn wide_row_resumes_across_each_normalization_phase() {
    let row = (0..8193)
        .map(|index| index as f64 + 1.0)
        .collect::<Vec<_>>();
    let mut work = DirectionWork::new(&row, true);
    let mut pending = 0;
    let actual = loop {
        match work.advance().unwrap() {
            DirectionProgress::Pending(units) => {
                assert!(units > 0 && units <= MAX_UNINTERRUPTED_ELEMENTS);
                pending += 1;
            }
            DirectionProgress::Complete(result, _) => break result.unwrap(),
        }
    };
    assert!(pending >= 5);
    assert_eq!(actual.len(), row.len());
    assert!(actual[0] < 0.0 && actual[row.len() - 1] > 0.0);
    let norm = actual.iter().map(|value| value * value).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1.0e-12);
}
