use super::*;
use futures::executor::block_on;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn mpeg_header_crossing_input_chunk_is_classified_without_whole_file_buffer() {
    let mut bytes = vec![0u8; AUDIO_WORK_CHUNK - 2];
    bytes.extend_from_slice(&[0xff, 0xfb, 0x90, 0x64]);
    let mut cursor = std::io::Cursor::new(bytes.as_slice());
    let mut cooperation = AudioCooperation::new(None, AUDIOREAD_BUILTIN_NAME);
    let result = block_on(non_wave(
        &mut cursor,
        Path::new("x.mp3"),
        bytes.len() as u64,
        [0, 0, 0, 0],
        &mut cooperation,
    ))
    .expect("classification");
    assert_eq!(result, COMPRESSED_AUDIO_ERROR);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn id3_skip_and_unknown_payload_match_legacy_classifier() {
    let mut tagged = b"ID3\x03\x00\x00\x00\x00\x00\x04skip".to_vec();
    tagged.extend_from_slice(&[0xff, 0xfb, 0x90, 0x64]);
    let mut cursor = std::io::Cursor::new(tagged.as_slice());
    let mut cooperation = AudioCooperation::new(None, AUDIOREAD_BUILTIN_NAME);
    let result = block_on(non_wave(
        &mut cursor,
        Path::new("x.mp3"),
        tagged.len() as u64,
        *b"ID3\x03",
        &mut cooperation,
    ))
    .expect("classification");
    assert_eq!(result, COMPRESSED_AUDIO_ERROR);
    let mut unknown = std::io::Cursor::new(&b"not audio"[..]);
    assert_eq!(
        block_on(non_wave(
            &mut unknown,
            Path::new("x.bin"),
            9,
            *b"not ",
            &mut cooperation
        ))
        .unwrap(),
        UNSUPPORTED_AUDIO_ERROR
    );
}
