use super::*;

pub(super) fn check(values: Value, method: Value) {
    let dates = january(&[1., 2., 2., 4., 5., 7.]);
    let bins = january(&[1., 2., 3., 4., 7.]);
    for (edge, sums, categories) in [
        (
            "left",
            [3., 27., 27., 38., 38., 38.],
            [
                "[01-Jan-2020, 02-Jan-2020)",
                "[02-Jan-2020, 03-Jan-2020)",
                "[03-Jan-2020, 04-Jan-2020)",
                "[04-Jan-2020, 07-Jan-2020]",
            ],
        ),
        (
            "right",
            [30., 30., 30., 14., 24., 24.],
            [
                "[01-Jan-2020, 02-Jan-2020]",
                "(02-Jan-2020, 03-Jan-2020]",
                "(03-Jan-2020, 04-Jan-2020]",
                "(04-Jan-2020, 07-Jan-2020]",
            ],
        ),
    ] {
        let _count = crate::output_count::push_output_count(Some(2)).unwrap();
        let output = transform(
            values.clone(),
            dates.value().clone(),
            vec![
                bins.value().clone(),
                method.clone(),
                Value::string("IncludedEdge"),
                Value::string(edge),
            ],
        )
        .unwrap();
        let Value::OutputList(results) = output.value() else {
            panic!("expected data and bins with explicit datetime edges");
        };
        assert_eq!(numeric(&results[0]), sums);
        let Value::Object(labels) = &results[1] else {
            panic!("expected ordinal categorical interval labels");
        };
        assert_eq!(labels.property("Ordinal"), Some(&Value::Bool(true)));
        assert_eq!(categorical_categories(labels).unwrap(), categories);
    }
    let repeated = january(&[1., 2., 2., 7.]);
    let Err(error) = transform(
        values,
        dates.value().clone(),
        vec![repeated.value().clone(), method],
    ) else {
        panic!("repeated datetime edges must be rejected");
    };
    assert!(error.message().contains("strictly increasing"));
}

fn january(day: &[f64]) -> RootedValue {
    let rows = day.len();
    let mut components = vec![2020.; rows];
    components.extend(std::iter::repeat_n(1., rows));
    components.extend_from_slice(day);
    block_on(builtin(
        None,
        "datetime",
        vec![tensor(&components, rows, 3)],
    ))
    .unwrap()
}
