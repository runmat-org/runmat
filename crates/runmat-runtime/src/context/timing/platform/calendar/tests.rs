use super::*;
use std::cell::RefCell;

fn named(name: &str) -> CapturedCalendar {
    CapturedCalendar {
        zone: runmat_time::IanaTimeZone::find(name)
            .expect("test time zone")
            .rules()
            .clone(),
    }
}

fn local(year: i32, month: u32, day: u32, hour: u32, minute: u32) -> NaiveDateTime {
    NaiveDate::from_ymd_opt(year, month, day)
        .expect("test date")
        .and_hms_opt(hour, minute, 0)
        .expect("test time")
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn capture_keeps_the_selected_rules_after_the_selector_changes() {
    let selection = RefCell::new("America/New_York");
    let calendar = named(*selection.borrow());
    *selection.borrow_mut() = "America/Los_Angeles";

    assert_eq!(
        calendar
            .local_at_instant(RuntimeCalendarInstant::from_epoch_duration(Duration::ZERO).unwrap()),
        Some(local(1969, 12, 31, 19, 0))
    );
    assert_eq!(
        named(*selection.borrow())
            .zone
            .to_datetime(Timestamp::UNIX_EPOCH)
            .hour(),
        16
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn epoch_conversion_follows_rules_across_a_dst_transition() {
    let calendar = named("America/New_York");
    assert_eq!(
        calendar.local_at_instant(
            RuntimeCalendarInstant::from_unix_timestamp(1_710_053_940, 0).unwrap()
        ),
        Some(local(2024, 3, 10, 1, 59))
    );
    assert_eq!(
        calendar.local_at_instant(
            RuntimeCalendarInstant::from_unix_timestamp(1_710_054_000, 0).unwrap()
        ),
        Some(local(2024, 3, 10, 3, 0))
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn local_conversion_rejects_dst_gaps_and_folds() {
    let calendar = named("America/New_York");
    assert_eq!(calendar.local_to_instant(local(2024, 3, 10, 2, 30)), None);
    assert_eq!(calendar.local_to_instant(local(2024, 11, 3, 1, 30)), None);
    assert_eq!(
        calendar.local_to_instant(local(2024, 3, 10, 3, 0)),
        Some(RuntimeCalendarInstant::from_unix_timestamp(1_710_054_000, 0).unwrap())
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn conversion_preserves_signed_instants_and_rejects_out_of_range_values() {
    let calendar = named("UTC");
    let before = RuntimeCalendarInstant::from_unix_timestamp(-60, 0).unwrap();
    assert_eq!(
        calendar.local_to_instant(local(1969, 12, 31, 23, 59)),
        Some(before)
    );
    assert_eq!(
        calendar.local_at_instant(before),
        Some(local(1969, 12, 31, 23, 59))
    );
    assert!(RuntimeCalendarInstant::from_epoch_duration(Duration::from_secs(u64::MAX)).is_none());
    assert_eq!(calendar.local_to_instant(local(10_000, 1, 1, 0, 0)), None);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn checked_boundary_preserves_subsecond_precision() {
    let calendar = named("UTC");
    let local = NaiveDate::from_ymd_opt(2024, 1, 1)
        .expect("test date")
        .and_hms_nano_opt(0, 0, 0, 987_654_321)
        .expect("test time");
    let epoch = calendar
        .local_to_instant(local)
        .expect("representable epoch");
    assert_eq!(
        epoch,
        RuntimeCalendarInstant::from_unix_timestamp(1_704_067_200, 987_654_321).unwrap()
    );
    assert_eq!(calendar.local_at_instant(epoch), Some(local));
}

#[test]
fn captured_rules_preserve_negative_epochs_and_valid_leap_representation() {
    for zone in ["UTC", "America/New_York"] {
        let calendar = named(zone);
        for instant in [
            RuntimeCalendarInstant::from_unix_timestamp(-60, 123).unwrap(),
            RuntimeCalendarInstant::from_unix_timestamp(1_483_228_799, 1_500_000_000).unwrap(),
        ] {
            let local = calendar.local_at_instant(instant).unwrap();
            assert_eq!(local.nanosecond(), instant.nanosecond());
            assert_eq!(calendar.local_to_instant(local), Some(instant));
        }
    }
}
