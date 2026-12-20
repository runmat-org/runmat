use super::{destination, Destination};
use std::ffi::OsString;

#[test]
fn parses_closed_destination_contract() {
    assert!(matches!(destination(vec![]).unwrap(), Destination::Stdout));
    assert!(matches!(
        destination(vec![OsString::from("--help")]).unwrap(),
        Destination::Help
    ));
    assert!(matches!(
        destination(vec![
            OsString::from("--output"),
            OsString::from("inventory.json")
        ])
        .unwrap(),
        Destination::File(_)
    ));
    assert!(destination(vec![OsString::from("--unknown")]).is_err());
    assert!(destination(vec![OsString::from("--output")]).is_err());
}
