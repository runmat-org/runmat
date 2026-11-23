use super::{edges::zoned_instants, *};
use runmat_value::zoned_datetime::PosixInstant;

pub(super) fn check(method: Value) {
    // The first Sunday in November opens at 01:00 local when midnight is skipped.
    let gap = instant(2018, 11, 4, 3, 0);
    let gap_rows = [shift(gap, -1), gap, shift(gap, 1)];
    for unit in ["day", "week"] {
        check_sums(
            &gap_rows,
            "America/Sao_Paulo",
            unit,
            &method,
            "left",
            [1., 6., 6.],
        );
        check_sums(
            &gap_rows,
            "America/Sao_Paulo",
            unit,
            &method,
            "right",
            [3., 3., 4.],
        );
    }

    // The first occurrence of midnight starts the day; the repeated midnight
    // an hour later is inside that same day.
    let fold = instant(2020, 11, 1, 4, 0);
    let fold_rows = [shift(fold, -1), fold, instant(2020, 11, 1, 5, 0)];
    for unit in ["day", "week", "month"] {
        check_sums(
            &fold_rows,
            "America/Havana",
            unit,
            &method,
            "right",
            [3., 3., 4.],
        );
    }

    // Samoa skipped an entire date. An exact right edge goes into the prior
    // nonempty interval, not the zero-width interval for December 30.
    let leap = instant(2011, 12, 30, 10, 0);
    check_sums(
        &[shift(leap, -1), leap, shift(leap, 1)],
        "Pacific/Apia",
        "day",
        &method,
        "right",
        [3., 3., 4.],
    );

    let new_year = instant(1999, 12, 31, 18, 30);
    let january = [shift(new_year, -1), new_year, shift(new_year, 1)];
    for unit in ["month", "quarter", "year", "decade", "century"] {
        check_sums(&january, "+05:30", unit, &method, "right", [3., 3., 4.]);
    }

    // Local midnight at +05:45 is 18:15 UTC, not a UTC hour boundary.
    let local_hour = instant(1969, 12, 31, 18, 15);
    let clock = [shift(local_hour, -1), local_hour, shift(local_hour, 1)];
    for unit in ["second", "minute", "hour"] {
        check_sums(&clock, "+05:45", unit, &method, "left", [1., 6., 6.]);
        check_sums(&clock, "+05:45", unit, &method, "right", [3., 3., 4.]);
    }

    for (zone, boundary) in [
        ("Asia/Kathmandu", instant(2024, 1, 2, 18, 15)),
        ("America/New_York", instant(2024, 1, 2, 5, 0)),
        ("America/New_York", instant(2024, 7, 2, 4, 0)),
    ] {
        let near = [shift(boundary, -1), boundary, shift(boundary, 1)];
        for unit in ["second", "minute", "hour"] {
            check_sums(&near, zone, unit, &method, "left", [1., 6., 6.]);
            check_sums(&near, zone, unit, &method, "right", [3., 3., 4.]);
        }
    }

    let ny = "America/New_York";
    for (instants, unit) in [
        // A spring gap between two observations changes the observed offset.
        (
            [instant(2024, 3, 10, 6, 30), instant(2024, 3, 10, 7, 30)],
            "hour",
        ),
        // A sample in the later fold cannot imply which earlier boundary is intended.
        (
            [instant(2024, 11, 3, 6, 15), instant(2024, 11, 3, 6, 17)],
            "minute",
        ),
        // An exact opening transition is also unsupported.
        (
            [instant(2024, 3, 10, 7, 0), instant(2024, 3, 10, 7, 10)],
            "hour",
        ),
        // Two transitions can lie in the span even when both observations
        // have the same offset and lie at unambiguous civil times.
        (
            [instant(2024, 1, 2, 5, 0), instant(2024, 12, 2, 5, 0)],
            "hour",
        ),
    ] {
        let result = transform(
            tensor(&[1., 2.], 2, 1),
            zoned_instants(&instants, ny),
            vec![Value::string(unit), method.clone()],
        );
        let Err(error) = result else {
            panic!("{ny} {unit}: expected named-zone transition refusal");
        };
        assert!(error.to_string().contains("use explicit datetime edges"));
    }
}

fn check_sums(
    instants: &[PosixInstant; 3],
    zone: &str,
    unit: &str,
    method: &Value,
    edge: &str,
    sums: [f64; 3],
) {
    let grouped = transform(
        tensor(&[1., 2., 4.], 3, 1),
        zoned_instants(instants, zone),
        vec![
            Value::string(unit),
            method.clone(),
            Value::string("IncludedEdge"),
            Value::string(edge),
        ],
    )
    .unwrap();
    assert_eq!(numeric(grouped.value()), sums, "{zone} {unit} {edge}");
}

fn instant(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> PosixInstant {
    let time = chrono::NaiveDate::from_ymd_opt(year, month, day)
        .unwrap()
        .and_hms_opt(hour, minute, 0)
        .unwrap()
        .and_utc();
    PosixInstant::new(time.timestamp(), 0).unwrap()
}

fn shift(instant: PosixInstant, nanos: i64) -> PosixInstant {
    let (seconds, fraction) = instant.parts();
    let fraction = i64::from(fraction) + nanos;
    PosixInstant::new(
        seconds + fraction.div_euclid(1_000_000_000),
        fraction.rem_euclid(1_000_000_000) as u32,
    )
    .unwrap()
}
