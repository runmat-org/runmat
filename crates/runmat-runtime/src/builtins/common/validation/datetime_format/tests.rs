use super::*;

fn shown(format: &str) -> String {
    let at = NaiveDate::from_ymd_opt(2026, 3, 7)
        .unwrap()
        .and_hms_milli_opt(14, 5, 9, 250)
        .unwrap();
    at.format(&datetime_format_to_strftime(format)).to_string()
}

/// Format tokens from the datetime page's "Format" property table
/// (www.mathworks.com/help/matlab/ref/datetime.html).
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn single_and_repeated_letters_are_fields() {
    assert_eq!(shown("dd-MMM-yyyy HH:mm:ss"), "07-Mar-2026 14:05:09");
    assert_eq!(shown("d/M/yy"), "7/3/26");
    assert_eq!(shown("M/d/yyyy h:mm a"), "3/7/2026 2:05 PM");
    assert_eq!(shown("hh:mm:ss.SSS"), "02:05:09.250");
    assert_eq!(shown("H:m:s"), "14:5:9");
    assert_eq!(shown("EEEE, MMMM d, y"), "Saturday, March 7, 2026");
    assert_eq!(shown("EEE"), "Sat");
    assert_eq!(shown("DDD"), "066");
    assert_eq!(shown("yyyy-MM-dd'T'HH:mm"), "2026-03-07T14:05");
    assert_eq!(shown("'Day' d 'of' MMMM"), "Day 7 of March");
    assert_eq!(shown("h 'o''clock'"), "2 o'clock");
    assert_eq!(shown("d%"), "7%");
}
