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
    check_zoned(values, method);
}

fn check_zoned(values: Value, method: Value) {
    use runmat_value::zoned_datetime::PosixInstant;
    let instants = [
        (3, 8, 6, 0),
        (3, 8, 7, 0),
        (11, 1, 5, 0),
        (11, 1, 6, 0),
        (11, 1, 7, 0),
        (11, 2, 4, 30),
    ]
    .map(|(month, day, hour, minute)| {
        let time = chrono::NaiveDate::from_ymd_opt(2020, month, day)
            .unwrap()
            .and_hms_opt(hour, minute, 0)
            .unwrap()
            .and_utc();
        PosixInstant::new(time.timestamp(), 0).unwrap()
    });
    let dates = super::edges::zoned_instants(&instants, "America/New_York");
    for (field, rows, sums) in [
        (
            "hourofday",
            [1, 3, 1, 1, 2, 23],
            [24., 20., 24., 24., 11., 13.],
        ),
        (
            "dayofmonth",
            [8, 8, 1, 1, 1, 1],
            [23., 23., 45., 45., 45., 45.],
        ),
    ] {
        let _count = crate::output_count::push_output_count(Some(2)).unwrap();
        let output = transform(
            values.clone(),
            dates.clone(),
            vec![Value::string(field), method.clone()],
        )
        .unwrap();
        let Value::OutputList(results) = output.value() else {
            panic!("expected zoned component groups");
        };
        assert_eq!(numeric(&results[0]), sums, "{field}");
        let Value::Object(labels) = &results[1] else {
            panic!("expected categorical zoned component labels");
        };
        assert_eq!(
            crate::builtins::table::categorical_observation_labels(labels).unwrap(),
            rows.map(|key| Some(key.to_string())),
            "{field}"
        );
    }
    for (field, rows, sums) in [
        ("dayname", ["Sunday"; 6], [68.; 6]),
        (
            "monthname",
            [
                "March", "March", "November", "November", "November", "November",
            ],
            [23., 23., 45., 45., 45., 45.],
        ),
    ] {
        let _count = crate::output_count::push_output_count(Some(2)).unwrap();
        let output = transform(
            values.clone(),
            dates.clone(),
            vec![Value::string(field), method.clone()],
        )
        .unwrap();
        let Value::OutputList(results) = output.value() else {
            panic!("expected zoned calendar name groups");
        };
        assert_eq!(numeric(&results[0]), sums, "{field}");
        let Value::Object(labels) = &results[1] else {
            panic!("expected categorical calendar names");
        };
        assert_eq!(
            crate::builtins::table::categorical_observation_labels(labels).unwrap(),
            rows.map(|name| Some(name.to_owned())),
            "{field}"
        );
    }
}
