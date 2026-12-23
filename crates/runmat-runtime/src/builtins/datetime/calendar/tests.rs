use super::*;
use crate::builtins::datetime::parse_datenum_text_borrowed;

#[test]
fn leap_and_six_week_grids_have_sunday_first_and_column_major_storage() {
    let leap = month_grid(2024, 2).unwrap();
    assert_eq!(&leap[..WEEKS], &[0.0, 4.0, 11.0, 18.0, 25.0, 0.0]);
    assert_eq!(
        &leap[4 * WEEKS..5 * WEEKS],
        &[1.0, 8.0, 15.0, 22.0, 29.0, 0.0]
    );
    let grid = month_grid(2021, 5).unwrap();
    assert_eq!(&grid[0..WEEKS], &[0.0, 2.0, 9.0, 16.0, 23.0, 30.0]);
    assert_eq!(grid[WEEKS + 5], 31.0);
    assert!(month_grid(i32::MAX, 12).is_err());
}

#[test]
fn timestamp_forms_agree_and_display_formats_the_same_grid() {
    let text = Value::CharArray(runmat_value::CharArray::new_row("2024-02-29"));
    let serial = parse_datenum_text_borrowed("2024-02-29", None).unwrap();
    let (year, month) = timestamp_month(&text, None).unwrap();
    assert_eq!((year, month), (2024, 2));
    let before_midnight = Value::CharArray(runmat_value::CharArray::new_row(
        "2024/02/29 23:59:59.999999",
    ));
    assert_eq!(timestamp_month(&before_midnight, None).unwrap(), (2024, 2));
    assert_eq!(
        (year, month),
        timestamp_month(&Value::Num(serial), None).unwrap()
    );
    let grid = month_grid(year, month).unwrap();
    let mut buffer = [0; 512];
    let rendered = write_month(&mut buffer, year, month, &grid).unwrap();
    assert_eq!(rendered.lines().count(), 8);
    assert_eq!(rendered.lines().next().unwrap().trim(), "Feb 2024");
    assert!(rendered.contains("     0     0     0     0     1     2     3\n"));
    assert!(month_number(&Value::Num(1.5)).is_err());
}
