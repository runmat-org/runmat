use super::*;

pub(super) fn check(values: Value, method: Value) {
    let dates = block_on(builtin(
        None,
        "datetime",
        vec![tensor(
            &[
                2000., 2000., 2000., 2000., 2000., 2000., // leap year starting on Saturday
                1., 1., 1., 1., 2., 12., 1., 2., 2., 31., 29., 31., 23., 0., 0., 12., 12., 23.,
                59., 0., 0., 1., 1., 59., 59.9, 0., 1., 0., 0., 59.,
            ],
            6,
            6,
        )],
    ))
    .unwrap();
    for (unit, rows, sums, domain) in [
        (
            "secondofminute",
            [59, 0, 1, 0, 0, 59],
            [16., 45., 7., 45., 45., 16.],
            (0, 59),
        ),
        (
            "minuteofhour",
            [59, 0, 0, 1, 1, 59],
            [16., 27., 27., 25., 25., 16.],
            (0, 59),
        ),
        (
            "hourofday",
            [23, 0, 0, 12, 12, 23],
            [16., 27., 27., 25., 25., 16.],
            (0, 23),
        ),
        (
            "dayofweek",
            [7, 1, 1, 2, 3, 1],
            [3., 40., 40., 14., 11., 40.],
            (1, 7),
        ),
        (
            "dayofmonth",
            [1, 2, 2, 31, 29, 31],
            [3., 27., 27., 27., 11., 27.],
            (1, 31),
        ),
        (
            "dayofyear",
            [1, 2, 2, 31, 60, 366],
            [3., 27., 27., 14., 11., 13.],
            (1, 366),
        ),
        (
            "weekofmonth",
            [1, 2, 2, 6, 5, 6],
            [3., 27., 27., 27., 11., 27.],
            (1, 6),
        ),
        (
            "weekofyear",
            [1, 2, 2, 6, 10, 54],
            [3., 27., 27., 14., 11., 13.],
            (1, 54),
        ),
        (
            "monthofyear",
            [1, 1, 1, 1, 2, 12],
            [44., 44., 44., 44., 11., 13.],
            (1, 12),
        ),
        (
            "quarterofyear",
            [1, 1, 1, 1, 1, 4],
            [55., 55., 55., 55., 55., 13.],
            (1, 4),
        ),
    ] {
        let _count = crate::output_count::push_output_count(Some(2)).unwrap();
        let grouped = transform(
            values.clone(),
            dates.value().clone(),
            vec![Value::string(unit), method.clone()],
        )
        .unwrap();
        let Value::OutputList(results) = grouped.value() else {
            panic!("expected data and recurring bins");
        };
        assert_eq!(numeric(&results[0]), sums, "{unit}");
        let Value::Object(labels) = &results[1] else {
            panic!("expected categorical recurring bins");
        };
        let domain_labels: Vec<_> = (domain.0..=domain.1).map(|key| key.to_string()).collect();
        assert_eq!(categorical_categories(labels).unwrap(), domain_labels);
        assert_eq!(
            crate::builtins::table::categorical_observation_labels(labels).unwrap(),
            rows.map(|key| Some(key.to_string())),
            "{unit}"
        );
    }
}
