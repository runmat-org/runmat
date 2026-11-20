use super::*;

pub(super) fn check(values: Value, method: Value) {
    let dates = block_on(builtin(
        None,
        "datetime",
        vec![tensor(
            &[
                2016., 2016., 2016., 2016., 2016., 2016., 1., 1., 1., 2., 2., 2., 24., 30., 31.,
                6., 7., 7., 0., 23., 0., 23., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
                0.,
            ],
            6,
            6,
        )],
    ))
    .unwrap();
    for (edge, sums, first_label) in [
        (
            "left",
            [23., 23., 21., 21., 24., 24.],
            "[24-Jan-2016, 30-Jan-2016)",
        ),
        (
            "right",
            [30., 30., 30., 25., 25., 13.],
            "[24-Jan-2016, 30-Jan-2016]",
        ),
    ] {
        let _count = crate::output_count::push_output_count(Some(2)).unwrap();
        let result = transform(
            values.clone(),
            dates.value().clone(),
            vec![
                Value::string("week"),
                method.clone(),
                Value::string("IncludedEdge"),
                Value::string(edge),
            ],
        )
        .unwrap();
        let Value::OutputList(outputs) = result.value() else {
            panic!("expected data and calendar week groups");
        };
        assert_eq!(numeric(&outputs[0]), sums, "{edge}");
        let Value::Object(categories) = &outputs[1] else {
            panic!("expected ordinal calendar weeks");
        };
        let names = categorical_categories(categories).unwrap();
        assert_eq!(names.len(), 3);
        assert_eq!(names[0], first_label, "{edge}");
    }
}
