use super::*;

#[test]
fn calendar_identity_does_not_normalize_signed_or_leap_instants_into_durations() {
    assert!(RuntimeCalendarInstant::from_unix_timestamp(-1, 0)
        .unwrap()
        .to_epoch_duration()
        .is_none());
    let leap = RuntimeCalendarInstant::from_unix_timestamp(1_483_228_799, 1_500_000_000).unwrap();
    assert_eq!(leap.nanosecond(), 1_500_000_000);
    assert!(leap.to_epoch_duration().is_none());
    assert!(RuntimeCalendarInstant::from_unix_timestamp(0, 1_500_000_000).is_none());
    use runmat_value::zoned_datetime::PosixInstant;
    for bound in [NaiveDateTime::MIN, NaiveDateTime::MAX] {
        let bound = bound.and_utc();
        let instant = PosixInstant::new(bound.timestamp(), bound.timestamp_subsec_nanos()).unwrap();
        assert!(RuntimeCalendarInstant::from_unix_timestamp(
            bound.timestamp(),
            bound.timestamp_subsec_nanos()
        )
        .is_some());
        assert!(RuntimeCalendarInstant::from_posix_instant(instant).is_none());
    }
    assert!(RuntimeCalendarInstant::from_posix_instant(PosixInstant::new(0, 0).unwrap()).is_some());
}
