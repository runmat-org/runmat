use super::*;

#[test]
fn chunk_boundaries_preserve_streaming_lossy_utf8_semantics() {
    for bytes in [
        b"before\xe2\x82\xac\xf0\x9f\x98\x80after".as_slice(),
        b"bad\xff\xe2\x82",
        b"\xe2\x82\xf0\x9f\x98\x80\xc2a\xffend",
    ] {
        for chunk_size in 1..=bytes.len() {
            let mut decoder = ProcessConsoleDecoder::default();
            let mut text = String::new();
            for chunk in bytes.chunks(chunk_size) {
                decoder
                    .decode(chunk, false, |part| {
                        text.push_str(part);
                        Ok::<_, ()>(())
                    })
                    .unwrap();
            }
            decoder
                .decode(&[], true, |part| {
                    text.push_str(part);
                    Ok::<_, ()>(())
                })
                .unwrap();
            assert_eq!(text, String::from_utf8_lossy(bytes), "chunk={chunk_size}");
            assert_eq!(decoder.tail_len, 0);
        }
    }
}
