use super::*;

#[test]
fn model_file_extent_detects_short_and_long_inputs_without_resizing() {
    let mut output = [0; 2];
    assert_eq!(
        read_exact_extent(&b"a"[..], &mut output, "model", || Ok(()))
            .unwrap_err()
            .kind(),
        io::ErrorKind::UnexpectedEof,
    );
    assert_eq!(
        read_exact_extent(&b"abc"[..], &mut output, "model", || Ok(()))
            .unwrap_err()
            .kind(),
        io::ErrorKind::InvalidData,
    );
    read_exact_extent(&b"ab"[..], &mut output, "model", || Ok(())).unwrap();
    assert_eq!(&output, b"ab");
}

#[test]
fn model_file_extent_rechecks_authority_before_the_next_window() {
    let source = [1; READ_CHUNK_BYTES + 1];
    let mut output = [0; READ_CHUNK_BYTES + 1];
    let mut checks = 0;
    let error = read_exact_extent(&source[..], &mut output, "model", || {
        checks += 1;
        if checks > 1 {
            Err(io::Error::from(io::ErrorKind::PermissionDenied))
        } else {
            Ok(())
        }
    })
    .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    assert_eq!(output[READ_CHUNK_BYTES], 0);
}
