use super::*;
use std::io::Cursor;

#[test]
fn clean_end_of_elements_is_distinct_from_a_truncated_tag() {
    assert!(read_tagged(&mut Cursor::new([]), true, Endian::Little)
        .expect("clean end")
        .is_none());
    for length in 1..4 {
        let mut reader = Cursor::new(vec![1u8; length]);
        let error = read_tagged(&mut reader, true, Endian::Little)
            .err()
            .expect("partial tag is malformed");
        assert_eq!(error.identifier(), Some("RunMat:load:Io"));
    }
}

#[test]
fn oversized_compact_length_is_rejected_instead_of_truncated() {
    let mut reader = Cursor::new([1u8, 0, 5, 0, 9, 8, 7, 6]);
    assert!(read_tagged(&mut reader, false, Endian::Little).is_err());
}
