//! `save -v7.3` writes an HDF5-based MAT-file through the HDF5 owner, and
//! `load` reads it back on a native host.

use crate::{execute_text_request_for_testing, RunMatSession};
use runmat_filesystem::{self as fs, FsProvider};
use std::sync::Arc;

#[test]
fn save_v73_writes_hdf5_mat_layout_and_load_reads_every_supported_class() {
    let _serial = fs::provider_override_lock();
    let _native = fs::replace_provider(Arc::new(fs::NativeFsProvider) as Arc<dyn FsProvider>);
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("values.mat");
    let path_text = path.to_string_lossy().replace('\'', "''");
    runmat_gc::gc_test_context(|| {
        let mut session = RunMatSession::with_options(false, false).expect("Core session");
        let program = format!(
            r#"
            a = [1 2 3; 4 5 6];
            z = [1+2i, 3-4i];
            f = single([1.5; -2.5]);
            n = int16([-7 8]);
            u = uint64(18446744073709551615);
            t = [true false; false true];
            c = 'hello';
            e = zeros(0, 3);
            ec = '';
            k = {{1, 'two'; [3 4], {{5}}}};
            s.alpha = 1;
            s.beta = 'text';
            s.metadata = struct();
            s.gamma = {{2, 3}};
            sa = struct('x', {{1, 'b', [5 6]}});
            sp = sparse([1 3], [2 2], [4 5], 3, 2);
            big = repmat((1:512)', 1, 600);
            fname = '{path_text}';
            save(fname, '-v7.3');
            originals = {{a, z, f, n, u, t, c, e, ec, k, s, sa, sp, big}};
            clear a z f n u t c e ec k s sa sp big
            load(fname);
            restored = {{a, z, f, n, u, t, c, e, ec, k, s, sa, sp, big}};
            for i = 1:numel(originals)
                assert(isequal(class(originals{{i}}), class(restored{{i}})), sprintf('class %d', i));
                assert(isequal(size(originals{{i}}), size(restored{{i}})), sprintf('size %d', i));
                assert(isequal(originals{{i}}, restored{{i}}), sprintf('value %d', i));
            end
            assert(issparse(sp) && isreal(f) && ~isreal(z));
            part = load(fname, 'k', 's');
            assert(numel(fieldnames(part)) == 2 && isfield(part, 'k') && isfield(part, 's'));
            extra = 42;
            save(fname, 'extra', '-append');
            again = load(fname);
            assert(again.extra == 42 && isequal(again.a, [1 2 3; 4 5 6]));
            "#
        );
        let result = execute_text_request_for_testing(&mut session, &program).expect("evaluation");
        assert!(result.error.is_none(), "{:?}", result.error);
    });
    let bytes = std::fs::read(&path).unwrap();
    assert!(bytes.starts_with(b"MATLAB 7.3 MAT-file, Platform: "));
    assert!(String::from_utf8_lossy(&bytes[..116]).contains("HDF5 schema 1.00 ."));
    assert_eq!(&bytes[124..128], &[0x00, 0x02, b'I', b'M']);
    assert_eq!(&bytes[512..520], b"\x89HDF\r\n\x1a\n");
    // `big` is 512x600 doubles (2.4 MB); deflate keeps the file far smaller.
    assert!(bytes.len() < 400_000, "file is {} bytes", bytes.len());
    let text = String::from_utf8_lossy(&bytes);
    for marker in [
        "MATLAB_class",
        "#refs#",
        "MATLAB_fields",
        "MATLAB_sparse",
        "MATLAB_empty",
    ] {
        assert!(text.contains(marker), "missing {marker}");
    }
}
