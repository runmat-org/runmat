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
        values.clone(),
        dates.value().clone(),
        vec![repeated.value().clone(), method.clone()],
    ) else {
        panic!("repeated datetime edges must be rejected");
    };
    assert!(error.message().contains("strictly increasing"));
    check_absolute_edges(values, method, dates.value());
}

fn check_absolute_edges(values: Value, method: Value, civil: &Value) {
    let source = zoned(&[0, 1, 1, 2, 3, 4], "UTC");
    let edges = zoned(&[0, 1, 2, 4], "+01:00");
    let unbinned = transform(values.clone(), source.clone(), vec![method.clone()]).unwrap();
    assert_eq!(numeric(unbinned.value()), [3., 27., 27., 14., 11., 13.]);
    for (edge, sums, last) in [
        ("left", [3., 27., 27., 38., 38., 38.], '['),
        ("right", [30., 30., 30., 14., 24., 24.], '('),
    ] {
        let _count = crate::output_count::push_output_count(Some(2)).unwrap();
        let output = transform(
            values.clone(),
            source.clone(),
            vec![
                edges.clone(),
                method.clone(),
                Value::string("IncludedEdge"),
                Value::string(edge),
            ],
        )
        .unwrap();
        let Value::OutputList(results) = output.value() else {
            panic!("expected data and absolute datetime bins");
        };
        assert_eq!(numeric(&results[0]), sums);
        let Value::Object(labels) = &results[1] else {
            panic!("expected ordinal categorical interval labels");
        };
        let names = categorical_categories(labels).unwrap();
        assert_eq!(names.len(), 3);
        assert_eq!(
            names[2],
            format!("{last}2020-01-01T00:00:00.000000002Z, 2020-01-01T00:00:00.000000004Z]")
        );
    }
    let Err(error) = transform(values, civil.clone(), vec![edges, method]) else {
        panic!("civil and zoned timestamps have no common ordering");
    };
    assert!(error
        .message()
        .contains("both have a time zone or both be unzoned"));
}

fn zoned(nanos: &[u32], zone: &str) -> Value {
    use runmat_value::zoned_datetime::PosixInstant;
    let instants = nanos
        .iter()
        .map(|&ns| PosixInstant::new(1_577_836_800, ns).unwrap())
        .collect::<Vec<_>>();
    zoned_instants(&instants, zone)
}

pub(super) fn zoned_instants(
    instants: &[runmat_value::zoned_datetime::PosixInstant],
    zone: &str,
) -> Value {
    use runmat_value::zoned_datetime::ZonedArrayAllocation;
    let mut fields = ZonedArrayAllocation::new(instants.len());
    for (index, &instant) in instants.iter().enumerate() {
        fields.set(index, Some(instant));
    }
    let mut object = runmat_value::UnboundedObjectBuilder::with_property_capacity(
        runmat_types::standard::DATETIME,
        4,
    );
    for (name, value) in fields.finish(&[instants.len(), 1]).unwrap() {
        object.insert(name.into(), value);
    }
    object.insert("TimeZone".into(), Value::string(zone));
    object.insert("Format".into(), Value::string("dd-MMM-yyyy HH:mm:ss"));
    Value::Object(object.finish())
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
