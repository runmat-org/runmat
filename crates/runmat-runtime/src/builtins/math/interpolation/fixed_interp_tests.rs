use super::*;
use futures::executor::block_on;

fn row(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).unwrap())
}

fn col(values: &[f64]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), vec![values.len(), 1]).unwrap())
}

fn mat(values: &[f64], shape: &[usize]) -> Value {
    Value::Tensor(Tensor::new(values.to_vec(), shape.to_vec()).unwrap())
}

fn text(s: &str) -> Value {
    Value::String(s.into())
}

fn data(value: Value) -> (Vec<f64>, Vec<usize>) {
    match value {
        Value::Num(x) => (vec![x], vec![1, 1]),
        Value::Tensor(t) => (t.materialize_f64(), t.shape().to_vec()),
        other => panic!("unexpected {other:?}"),
    }
}

fn identifier(result: BuiltinResult<Value>) -> String {
    result
        .unwrap_err()
        .identifier()
        .unwrap_or_default()
        .to_string()
}

#[test]
fn interp1_methods_and_default_extrapval() {
    let x = row(&[1.0, 2.0, 4.0]);
    let v = row(&[10.0, 20.0, 40.0]);
    let q = row(&[0.0, 1.5, 3.0, 4.0, 5.0]);
    let (out, shape) = data(block_on(interp1(vec![x.clone(), v.clone(), q.clone()])).unwrap());
    assert_eq!(shape, vec![1, 5]);
    assert!(out[0].is_nan() && out[4].is_nan());
    assert_eq!(&out[1..4], &[15.0, 30.0, 40.0]);
    for (method, expected) in [
        // 1.5 is halfway between 1 and 2: the tie goes to the upper sample.
        ("nearest", [20.0, 40.0]),
        ("next", [20.0, 40.0]),
        ("previous", [10.0, 20.0]),
    ] {
        let q = row(&[1.5, 3.0]);
        let (out, _) =
            data(block_on(interp1(vec![x.clone(), v.clone(), q, text(method)])).unwrap());
        assert_eq!(out, expected, "{method}");
    }
}

#[test]
fn interp1_extrapval_is_clamped_to_the_value_range() {
    let x = row(&[1.0, 2.0, 3.0]);
    let v = row(&[5.0, 7.0, 6.0]);
    for (extrapval, expected) in [(100.0, 7.0), (-3.0, 5.0), (6.5, 6.5), (0.0, 0.0)] {
        let (out, _) = data(
            block_on(interp1(vec![
                x.clone(),
                v.clone(),
                Value::Num(9.0),
                text("linear"),
                Value::Num(extrapval),
            ]))
            .unwrap(),
        );
        assert_eq!(out, vec![expected], "extrapval {extrapval}");
    }
}

#[test]
fn interp1_columns_are_value_sets() {
    // v is 3x2; xq a row of 2 gives 2x2; xq a 2x2 matrix gives 2x2x2.
    let v = mat(&[1.0, 2.0, 3.0, 10.0, 20.0, 30.0], &[3, 2]);
    let (out, shape) = data(block_on(interp1(vec![v.clone(), row(&[1.5, 3.0])])).unwrap());
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(out, vec![1.5, 3.0, 15.0, 30.0]);
    let q = mat(&[1.0, 2.0, 2.5, 3.0], &[2, 2]);
    let (out, shape) = data(block_on(interp1(vec![v, q])).unwrap());
    assert_eq!(shape, vec![2, 2, 2]);
    assert_eq!(out, vec![1.0, 2.0, 2.5, 3.0, 10.0, 20.0, 25.0, 30.0]);
}

#[test]
fn interp2_and_interp3_use_meshgrid_order() {
    // V(i,j) = 10*y + x with x = [1 2 3] (columns) and y = [1 2] (rows).
    let v = mat(&[11.0, 21.0, 12.0, 22.0, 13.0, 23.0], &[2, 3]);
    let (out, _) = data(
        block_on(interp_meshgrid(
            Form::Two,
            vec![v.clone(), Value::Num(2.5), Value::Num(1.5)],
        ))
        .unwrap(),
    );
    assert_eq!(out, vec![17.5]);
    // Mixed-orientation vectors span a grid: length(Yq)-by-length(Xq).
    let (out, shape) = data(
        block_on(interp_meshgrid(
            Form::Two,
            vec![
                row(&[1.0, 2.0, 3.0]),
                col(&[1.0, 2.0]),
                v.clone(),
                row(&[1.0, 3.0]),
                col(&[1.0, 1.5, 2.0]),
            ],
        ))
        .unwrap(),
    );
    assert_eq!(shape, vec![3, 2]);
    assert_eq!(out, vec![11.0, 16.0, 21.0, 13.0, 18.0, 23.0]);
    // V(i,j,k) = 100*z + 10*y + x.
    let mut values = Vec::new();
    for z in 1..=2 {
        for x in 1..=3 {
            for y in 1..=2 {
                values.push((100 * z + 10 * y + x) as f64);
            }
        }
    }
    let v3 = mat(&values, &[2, 3, 2]);
    let (out, _) = data(
        block_on(interp_meshgrid(
            Form::Three,
            vec![
                v3,
                Value::Num(2.5),
                Value::Num(1.5),
                Value::Num(1.25),
                text("linear"),
            ],
        ))
        .unwrap(),
    );
    assert!((out[0] - (125.0 + 15.0 + 2.5)).abs() < 1e-12);
}

#[test]
fn interpn_forms_and_refinement() {
    let v = mat(&[11.0, 21.0, 12.0, 22.0, 13.0, 23.0], &[2, 3]);
    // ndgrid order: X1 runs down the rows.
    let (out, _) = data(
        block_on(interpn(vec![
            col(&[1.0, 2.0]),
            row(&[1.0, 2.0, 3.0]),
            v.clone(),
            Value::Num(1.5),
            Value::Num(2.5),
        ]))
        .unwrap(),
    );
    assert_eq!(out, vec![17.5]);
    let (out, shape) = data(block_on(interpn(vec![v.clone()])).unwrap());
    assert_eq!(shape, vec![3, 5]);
    assert_eq!(out[1], 16.0);
    assert_eq!(out[14], 23.0);
    // Trailing dimensions of V are value sets.
    let sets = mat(&[1.0, 2.0, 10.0, 20.0], &[2, 2]);
    let (out, shape) =
        data(block_on(interpn(vec![col(&[0.0, 1.0]), sets, row(&[0.5, 0.25])])).unwrap());
    assert_eq!(shape, vec![2, 2]);
    assert_eq!(out, vec![1.5, 1.25, 15.0, 12.5]);
}

#[test]
fn errors_name_the_rule() {
    let single = Value::Tensor(Tensor::from_f32(vec![1.0, 2.0], vec![1, 2]).unwrap());
    assert_eq!(
        identifier(block_on(interp1(vec![
            row(&[1.0, 2.0]),
            single,
            Value::Num(1.5)
        ]))),
        "RunMat:fixed.interp1:ClassMismatch"
    );
    assert_eq!(
        identifier(block_on(interp1(vec![
            row(&[2.0, 1.0]),
            row(&[1.0, 2.0]),
            Value::Num(1.5)
        ]))),
        "RunMat:fixed.interp1:InvalidInput"
    );
    assert_eq!(
        identifier(block_on(interp_meshgrid(
            Form::Two,
            vec![
                mat(&[1.0, 2.0, 3.0, 4.0], &[2, 2]),
                Value::Num(1.0),
                Value::Num(1.0),
                text("next")
            ]
        ))),
        "RunMat:fixed.interp2:InvalidMethod"
    );
    assert_eq!(
        identifier(block_on(interp1(vec![
            row(&[1.0, 2.0]),
            Value::Num(1.5),
            text("cubic")
        ]))),
        "RunMat:fixed.interp1:InvalidMethod"
    );
}
