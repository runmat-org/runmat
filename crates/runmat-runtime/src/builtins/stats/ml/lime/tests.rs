use super::regression_tree;
use super::weights::kernel;

#[test]
fn kernel_is_one_at_the_query_and_decays_with_distance() {
    let weights = kernel(&[0.0, 0.75, 1.5], 1, 0.75).expect("weights");
    assert_eq!(weights[0], 1.0);
    assert!((weights[1] - (-0.5f64).exp()).abs() < 1e-15);
    assert!((weights[2] - (-2.0f64).exp()).abs() < 1e-15);
    // sqrt(p) scales the width: the same distance weighs more with more predictors.
    let wide = kernel(&[0.75], 4, 0.75).expect("weights");
    assert!((wide[0] - (-0.125f64).exp()).abs() < 1e-15);
    assert!(kernel(&[1e300], 1, 0.75).is_err());
}

#[test]
fn regression_tree_splits_on_the_informative_predictor_level_by_level() {
    let n = 40;
    let x1: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let x2: Vec<f64> = (0..n).map(|i| ((i * 7) % 5) as f64).collect();
    let y: Vec<f64> = x1
        .iter()
        .map(|v| if *v < 20.0 { 1.0 } else { 5.0 })
        .collect();
    let w = vec![1.0; n];
    let tree = regression_tree::fit(&[x1, x2], &[false, false], &y, &w, 1).expect("tree");
    assert_eq!(tree.nodes.len(), 3);
    let (predictor, _, _, _) = tree.nodes[0].split.as_ref().expect("root split");
    assert_eq!(*predictor, 0);
    assert_eq!(tree.predict(&[3.0, 0.0]), 1.0);
    assert_eq!(tree.predict(&[30.0, 0.0]), 5.0);
}

#[test]
fn regression_tree_groups_categories_by_mean_response() {
    let codes: Vec<f64> = (0..30).map(|i| (i % 3) as f64).collect();
    let y: Vec<f64> = codes
        .iter()
        .map(|c| if *c == 1.0 { 10.0 } else { 0.0 })
        .collect();
    let w = vec![1.0; 30];
    let tree = regression_tree::fit(&[codes], &[true], &y, &w, 1).expect("tree");
    assert_eq!(tree.predict(&[1.0]), 10.0);
    assert_eq!(tree.predict(&[0.0]), 0.0);
    assert_eq!(tree.predict(&[2.0]), 0.0);
}
