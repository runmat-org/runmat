use super::*;

#[test]
fn strip_geometry_is_finite_monotone_and_has_a_rejection_layer() {
    let strips = strips();
    assert_eq!(strips.cutoff[1], 0);
    assert!(strips.cutoff[0] > 0);
    for index in 1..STRIPS {
        assert!(strips.width[index].is_finite());
        assert!(strips.width[index] > 0.0);
        assert!(strips.density[index].is_finite());
    }
    for index in 2..STRIPS {
        assert!(strips.width[index] >= strips.width[index - 1]);
    }
}
