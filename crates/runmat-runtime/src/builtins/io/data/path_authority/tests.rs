use super::*;
use runmat_value::{CharArray, StringArray, Value};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn dataset_path_text_uses_canonical_scalar_decoder() {
    let singleton =
        Value::StringArray(StringArray::new(vec!["one.data".into()], vec![1, 1]).unwrap());
    assert_eq!(
        crate::data::parse_string(&singleton, "data.open path").unwrap(),
        "one.data"
    );

    let multiple = Value::StringArray(
        StringArray::new(vec!["one.data".into(), "two.data".into()], vec![1, 2]).unwrap(),
    );
    assert!(crate::data::parse_string(&multiple, "data.open path").is_err());

    let paged = Value::CharArray(
        CharArray::from_unicode_scalars_with_shape(vec!['a', 'b'], vec![1, 1, 2]).unwrap(),
    );
    let error = crate::data::parse_string(&paged, "data.open path").unwrap_err();
    assert!(error.to_string().contains("expected character row vector"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn absolute_path_does_not_require_working_directory() {
    fn verify(provider: Arc<dyn FsProvider>, source: &Path, target: &Path) {
        assert!(provider.path_namespace().is_absolute(source));
        assert!(provider.path_namespace().is_absolute(target));
        let source_text = source.to_str().expect("fixture path is Unicode");
        let target_text = target.to_str().expect("fixture path is Unicode");
        let authority = DataPathAuthority::capture_with(
            &[source_text, target_text],
            || provider,
            || Err(std::io::Error::other("cwd unavailable")),
        )
        .expect("absolute-only authority");
        assert_eq!(authority.resolve(source_text).unwrap(), source);
        assert_eq!(authority.resolve(target_text).unwrap(), target);
        let bytes = futures::executor::block_on(authority.provider().read(source))
            .expect("read through captured provider without cwd");
        assert_eq!(bytes, b"captured");
        assert!(authority.resolve("relative.data").is_err());
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let fixture = tempfile::tempdir().expect("temporary native root");
        let source = fixture.path().join("source.data");
        let target = fixture.path().join("target.data");
        std::fs::write(&source, b"captured").expect("fixture source");
        verify(Arc::new(fs::NativeFsProvider), &source, &target);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let provider = Arc::new(fs::MemoryFsProvider::new());
        provider
            .write_project_path("/data/source.data", b"captured")
            .expect("browser fixture source");
        verify(
            provider,
            Path::new("/data/source.data"),
            Path::new("/data/target.data"),
        );
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let provider = Arc::new(fs::MemoryFsProvider::new());
        provider
            .write_project_path("/data/source.data", b"captured")
            .expect("virtual fixture source");
        verify(
            provider,
            Path::new("/data/source.data"),
            Path::new("/data/target.data"),
        );
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn relative_path_requires_captured_directory_and_retains_source() {
    const ABSOLUTE: &str = "/data/source.data";
    let provider: Arc<dyn FsProvider> = Arc::new(fs::MemoryFsProvider::new());
    assert!(provider.path_namespace().is_absolute(Path::new(ABSOLUTE)));
    for paths in [[ABSOLUTE, "target.data"], ["source.data", "target.data"]] {
        let error = DataPathAuthority::capture_with(
            &paths,
            || provider.clone(),
            || Err(std::io::Error::other("cwd unavailable")),
        )
        .err()
        .expect("relative path must fail before effects");
        assert!(error.to_string().contains("cwd unavailable"));
        assert!(std::error::Error::source(&error).is_some());
    }
}
