use super::*;

const SAMPLE: RecoveredFieldSample = RecoveredFieldSample::Final;

fn scalars(values: &[f64]) -> Vec<Vec<f64>> {
    values.iter().map(|value| vec![*value]).collect()
}

#[test]
fn parts_are_as_far_apart_as_their_closest_elements() {
    let sample = measure(
        SAMPLE,
        &[
            scalars(&[200.0, 190.0]),
            scalars(&[110.0, 120.0]),
            scalars(&[189.0]),
        ],
    );
    assert_eq!(sample.scale, 200.0);
    assert_eq!(sample.distances, [70.0, 1.0]);
}

#[test]
fn tensors_differ_by_their_largest_component() {
    let sample = measure(SAMPLE, &[vec![vec![5.0, -3.0]], vec![vec![4.0, 1.0]]]);
    assert_eq!(sample.scale, 5.0);
    assert_eq!(sample.distances, [4.0]);
}

fn sample(mode: usize, scale: f64, distances: &[f64]) -> Sample {
    Sample {
        coordinate: RecoveredFieldSample::ModeIndex(mode),
        scale,
        distances: distances.to_vec(),
    }
}

#[test]
fn parts_differ_above_two_percent_of_the_larger_value() {
    let below = sample(0, 200.0, &[3.98]);
    let above = sample(0, 200.0, &[4.02]);
    assert!(differing_parts(&[below], &[]).is_empty());
    assert_eq!(differing_parts(&[above], &[]), BTreeSet::from([0]));
}

#[test]
fn parts_that_are_both_zero_do_not_differ() {
    let zero = measure(SAMPLE, &[scalars(&[0.0, 0.0]), scalars(&[0.0])]);
    assert_eq!((zero.scale, zero.distances.as_slice()), (0.0, &[0.0][..]));
    assert!(differing_parts(&[zero], &[SAMPLE]).is_empty());
}

#[test]
fn a_series_is_judged_where_its_value_comes_from() {
    let series = [
        sample(0, 0.0, &[0.0, 0.0]),
        sample(1, 200.0, &[90.0, 1.0]),
        sample(2, 1.0, &[0.5, 0.5]),
    ];
    let at = |mode: usize| [series[mode].coordinate];
    assert_eq!(differing_parts(&series, &at(1)), BTreeSet::from([0]));
    assert!(differing_parts(&series, &at(0)).is_empty());
    assert_eq!(differing_parts(&series, &at(2)), BTreeSet::from([0, 1]));
    // Without one judged sample the state near zero is measured against the whole series.
    assert_eq!(differing_parts(&series, &[]), BTreeSet::from([0]));
}

#[test]
fn the_text_tells_bodies_of_one_name_apart() {
    assert_eq!(
        message("s", "steel", &["copper"]),
        "Output `s` is on the border between parts. Its value comes from `steel`; `copper` has \
         another value there. For the value of one part, use a point just inside it."
    );
    assert_eq!(
        message("s", "steel", &["copper", "epoxy"]),
        "Output `s` is on the border between parts. Its value comes from `steel`; `copper` and \
         `epoxy` have other values there. For the value of one part, use a point just inside it."
    );
    assert_eq!(
        message("s", "block", &["block"]),
        "Output `s` is on the border between parts. Its value comes from one of the bodies of \
         `block`; another body of `block` has another value there. For the value of one part, \
         use a point just inside it."
    );
}
