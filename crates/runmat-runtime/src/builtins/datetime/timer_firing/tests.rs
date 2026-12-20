use super::*;

fn reference() -> NaiveDateTime {
    NaiveDate::from_ymd_opt(2026, 10, 5)
        .unwrap()
        .and_hms_opt(12, 0, 0)
        .unwrap()
}

#[test]
fn calendar_components_and_datevec_share_normalized_calendar_authority() {
    let components = timer_firing_serials(
        vec![Value::Num(2023.0), Value::Num(13.0), Value::Num(1.0)],
        reference(),
    )
    .expect("component rollover");
    let datevec = timer_firing_serials(
        vec![Value::Tensor(
            Tensor::new(vec![2023.0, 13.0, 1.0], vec![1, 3]).unwrap(),
        )],
        reference(),
    )
    .expect("datevec rollover");
    assert_eq!(components.materialize_f64(), datevec.materialize_f64());
    let expected = chrono::NaiveDate::from_ymd_opt(2024, 1, 1)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap();
    assert_eq!(
        components.materialize_f64(),
        vec![datenum_from_naive(expected)]
    );
    let clamped = timer_firing_serials(
        vec![Value::Num(2024.0), Value::Num(0.0), Value::Num(5.0)],
        reference(),
    )
    .expect("startat clamps month below one");
    let january = NaiveDate::from_ymd_opt(2024, 1, 5)
        .unwrap()
        .and_hms_opt(0, 0, 0)
        .unwrap();
    assert_eq!(clamped.materialize_f64(), vec![datenum_from_naive(january)]);
}

#[test]
fn relative_words_and_explicit_timezone_are_not_reinterpreted_as_local_naive() {
    for text in ["now", "tomorrow", "2024-01-01T00:00:00+02:00"] {
        assert!(timer_firing_serials(vec![Value::String(text.into())], reference()).is_err());
    }
}

#[test]
fn text_forms_use_injected_local_date_and_fifty_year_pivot() {
    let current = reference();
    let strings = [
        ("05-Oct-2026 14:30:05", (2026, 10, 5, 14, 30, 5)),
        ("05-Oct-2026", (2026, 10, 5, 0, 0, 0)),
        ("10/06", (2026, 10, 6, 0, 0, 0)),
        ("10/06/75", (2075, 10, 6, 0, 0, 0)),
        ("10/06/76", (1976, 10, 6, 0, 0, 0)),
        ("10/06/0075", (75, 10, 6, 0, 0, 0)),
        ("10/06/2075", (2075, 10, 6, 0, 0, 0)),
        ("10/06/2026", (2026, 10, 6, 0, 0, 0)),
        ("14:30:05", (2026, 10, 5, 14, 30, 5)),
        ("02:30:05 PM", (2026, 10, 5, 14, 30, 5)),
        ("14:30", (2026, 10, 5, 14, 30, 0)),
        ("02:30 PM", (2026, 10, 5, 14, 30, 0)),
    ];
    for (text, (year, month, day, hour, minute, second)) in strings {
        let parsed = timer_firing_serials(vec![Value::String(text.into())], current)
            .unwrap_or_else(|error| panic!("{text}: {error}"));
        let expected = NaiveDate::from_ymd_opt(year, month, day)
            .unwrap()
            .and_hms_opt(hour, minute, second)
            .unwrap();
        assert_eq!(parsed.materialize_f64(), vec![datenum_from_naive(expected)]);
    }
    for invalid in ["10/06/7", "10/06/123", "10/06/20760", "10/32/26"] {
        assert!(timer_firing_serials(vec![Value::String(invalid.into())], current).is_err());
    }
}
