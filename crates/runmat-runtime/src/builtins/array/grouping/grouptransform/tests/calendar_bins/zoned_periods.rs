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

    // Second, minute and hour bins in a named zone are elapsed-time bins
    // (grouptransform.html "groupbins"). Rows in different bins keep their own
    // values under "sum"; rows in one bin share the group total.
    let ny = "America/New_York";
    for (instants, unit, sums) in [
        // The skipped spring hour forms no bin: 01:30 EST and 03:30 EDT are
        // one elapsed hour apart and fall in adjacent bins.
        (
            [instant(2024, 3, 10, 6, 30), instant(2024, 3, 10, 7, 30)],
            "hour",
            [1., 2.],
        ),
        // The repeated fall hour forms two bins: 01:30 EDT and 01:30 EST.
        (
            [instant(2024, 11, 3, 5, 30), instant(2024, 11, 3, 6, 30)],
            "hour",
            [1., 2.],
        ),
        // Two samples in the second 01:15 minute share one minute bin.
        (
            [
                instant(2024, 11, 3, 6, 15),
                shift(instant(2024, 11, 3, 6, 15), 30_000_000_000),
            ],
            "minute",
            [3., 3.],
        ),
        // The hour that opens at the transition (03:00 EDT) holds both rows.
        (
            [instant(2024, 3, 10, 7, 0), instant(2024, 3, 10, 7, 10)],
            "hour",
            [3., 3.],
        ),
        // Two transitions between the rows: the bins stay one hour long.
        (
            [instant(2024, 1, 2, 5, 0), instant(2024, 12, 2, 5, 0)],
            "hour",
            [1., 2.],
        ),
    ] {
        let grouped = transform(
            tensor(&[1., 2.], 2, 1),
            zoned_instants(&instants, ny),
            vec![Value::string(unit), method.clone()],
        )
        .unwrap();
        assert_eq!(numeric(grouped.value()), sums, "{ny} {unit} {instants:?}");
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
