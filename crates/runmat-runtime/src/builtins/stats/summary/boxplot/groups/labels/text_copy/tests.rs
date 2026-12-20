use super::*;

#[test]
fn incremental_missing_classification_matches_public_text_policy() {
    for (text, present) in [
        ("", false),
        ("  ", true),
        ("<missing>", true),
        ("<undefined>", true),
        (" MiSsInG  ", true),
        ("missing text", true),
        ("å missing", true),
        ("A", true),
    ] {
        let mut copy = TextCopy::utf8(text);
        let copied = loop {
            match copy.step().unwrap() {
                TextCopyProgress::Work(_) => {}
                TextCopyProgress::Complete(value) => break value,
            }
        };
        assert_eq!(copied.is_some(), present, "{text:?}");
    }
}

#[test]
fn long_unicode_and_character_rows_copy_in_bounded_steps_without_changing_text() {
    let original = "💠é".repeat(400);
    let mut copy = TextCopy::utf8(&original);
    let mut turns = 0;
    let result = loop {
        match copy.step().unwrap() {
            TextCopyProgress::Work(units) => {
                assert!(units <= (COPY_QUANTUM_BYTES + 3) as u64);
                turns += 1;
            }
            TextCopyProgress::Complete(value) => break value.unwrap(),
        }
    };
    assert_eq!(result, original);
    assert!(turns > 1);

    let characters =
        CharArray::from_unicode_scalars(vec!['A', '1', ' ', 'B', '2', ' '], 2, 3).unwrap();
    for (row, expected) in [(0, "A1"), (1, "B2")] {
        let mut copy = TextCopy::character_row(&characters, row);
        let result = loop {
            match copy.step().unwrap() {
                TextCopyProgress::Work(_) => {}
                TextCopyProgress::Complete(value) => break value.unwrap(),
            }
        };
        assert_eq!(result, expected);
    }
}

#[test]
fn character_rows_decode_pairs_and_preserve_malformed_utf16_causes() {
    let characters = CharArray::from_code_units_with_shape(
        vec![
            runmat_value::Utf16CodeUnit::from_raw(0xD83D),
            runmat_value::Utf16CodeUnit::from_raw(0xDCA0),
            runmat_value::Utf16CodeUnit::from_raw(0xD800),
        ],
        vec![1, 3],
    )
    .unwrap();
    let mut copy = TextCopy::character_row(&characters, 0);
    let error = loop {
        match copy.step() {
            Ok(TextCopyProgress::Work(_)) => {}
            Ok(TextCopyProgress::Complete(_)) => panic!("malformed row unexpectedly decoded"),
            Err(error) => break error,
        }
    };
    let source = error
        .source
        .as_deref()
        .and_then(|source| source.downcast_ref::<Utf16DecodeError>())
        .expect("typed UTF-16 source");
    assert_eq!(source.index, 2);
    assert_eq!(source.unpaired_surrogate, 0xD800);
}
