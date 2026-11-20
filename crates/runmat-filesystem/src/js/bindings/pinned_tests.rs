use crate::{
    js::JsFsProvider,
    pinned::{PinnedFsProvider, RunInputSelection},
    FsProvider,
};
use js_sys::{Function, Reflect};
use std::{io::ErrorKind, path::Path, sync::Arc};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

const SNAPSHOT: &str = "snap_0123456789abcdef0123456789abcdef";

#[wasm_bindgen_test]
async fn pinned_inputs_use_the_original_wasm_provider_and_exact_versions() {
    let host = Function::new_no_args(
        r#"
        return {
            owner: true,
            rangeCalls: 0,
            readFile() { throw new Error('pinned reads must never ask for the live file'); },
            lookupPinnedInput(snapshotId, path) {
                if (!this.owner || snapshotId !== 'snap_0123456789abcdef0123456789abcdef')
                    throw new Error('wrong provider or snapshot');
                const content = path === '/' ? {kind: 'directory'} :
                    path === '/main.m' ? {kind: 'file', versionId: 'old', size: 3} : null;
                return Promise.resolve({snapshotId, entry: content ? {path, content} : null});
            },
            readPinnedInputDirectoryPage(snapshotId, parent, after) {
                if (!this.owner || parent !== '/' || after !== null)
                    throw new Error('wrong provider or cursor');
                return Promise.resolve({snapshotId, next: null, entries: [
                    {path: '/main.m', content: {kind: 'file', versionId: 'old', size: 3}}
                ]});
            },
            readVersion(path, version, size, snapshotId) {
                if (!this.owner || path !== '/main.m' || version !== 'old' || size !== 3
                    || snapshotId !== 'snap_0123456789abcdef0123456789abcdef')
                    throw new Error('wrong immutable version');
                return Promise.resolve(new Uint8Array([1, 2, 3]));
            },
            readVersionRange(path, version, size, snapshotId, offset, length) {
                this.rangeCalls++;
                if (!this.owner || path !== '/main.m' || version !== 'old'
                    || snapshotId !== 'snap_0123456789abcdef0123456789abcdef')
                    throw new Error('wrong immutable range authority');
                if (size === Number.MAX_SAFE_INTEGER && offset === size && length === 0)
                    return new ArrayBuffer(0);
                if (size !== 3) throw new Error('wrong pinned size');
                if (offset === 0 && length === 2)
                    return new Uint8Array([99, 1, 2, 99]).subarray(1, 3);
                if (offset === 1 && length === 2)
                    return Promise.resolve(new Uint8Array([2, 3]).buffer);
                if (offset === 2 && length === 1)
                    return Object.defineProperty(new Uint8Array([3, 4]), "byteLength", {value: 1});
                if (offset === 3 && length === 0)
                    return Promise.resolve(new Uint8Array(0));
                throw new Error('unexpected range');
            }
        };
        "#,
    )
    .call0(&JsValue::UNDEFINED)
    .unwrap();
    let provider = Arc::new(JsFsProvider::new(&host).unwrap());
    assert!(!provider.supports_sync_version_ranges());
    let path = Path::new("/main.m");
    Reflect::set(
        &host,
        &JsValue::from_str("readVersionRange"),
        &Function::new_no_args("throw new Error('replacement callback was used')"),
    )
    .unwrap();
    for (offset, length, expected) in [(0, 2, &[1, 2][..]), (1, 2, &[2, 3]), (3, 0, &[])] {
        assert_eq!(
            provider
                .read_version_range(path, "old", 3, SNAPSHOT, offset, length)
                .await
                .unwrap(),
            expected,
        );
    }
    assert!(provider
        .read_version_range(path, "old", (1 << 53) - 1, SNAPSHOT, (1 << 53) - 1, 0)
        .await
        .unwrap()
        .is_empty());
    assert_eq!(
        provider
            .read_version_range(path, "old", 3, SNAPSHOT, 2, 1)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidData,
    );
    for (size, offset, length) in [
        (3, 2, 2),
        (3, 4, 0),
        (1 << 53, 0, 0),
        (512 * 1024, 0, 256 * 1024 + 1),
    ] {
        assert_eq!(
            provider
                .read_version_range(path, "old", size, SNAPSHOT, offset, length)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput,
        );
    }
    assert_eq!(
        Reflect::get(&host, &JsValue::from_str("rangeCalls"))
            .unwrap()
            .as_f64(),
        Some(5.0),
    );
    Reflect::set(
        &host,
        &JsValue::from_str("readVersionRange"),
        &JsValue::UNDEFINED,
    )
    .unwrap();
    let legacy = JsFsProvider::new(&host).unwrap();
    assert_eq!(
        legacy
            .read_version_range(path, "old", 3, SNAPSHOT, 0, 1)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported,
    );
    assert_eq!(
        legacy.read_version(path, "old", 3, SNAPSHOT).await.unwrap(),
        [1, 2, 3]
    );
    let decode = |json| -> Result<RunInputSelection, _> {
        serde_wasm_bindgen::from_value(js_sys::JSON::parse(json).unwrap())
    };
    let selection = decode(r#"{"snapshotId":"snap_0123456789abcdef0123456789abcdef"}"#).unwrap();
    assert!(matches!(selection, RunInputSelection::Snapshot(_)));
    assert!(matches!(
        decode(
            r#"{"snapshotId":"snap_0123456789abcdef0123456789abcdef","entries":[
          {"path":"/main.m","content":{"kind":"file","versionId":"old","size":3}}
        ]}"#
        )
        .unwrap(),
        RunInputSelection::Inline(_)
    ));
    assert!(
        decode(r#"{"snapshotId":"snap_0123456789abcdef0123456789abcdef","entries":null}"#).is_err()
    );
    let pinned = PinnedFsProvider::from_selection(provider, selection).unwrap();
    assert_eq!(pinned.read_dir(Path::new("/")).await.unwrap().len(), 1);
    assert_eq!(pinned.read(Path::new("/main.m")).await.unwrap(), [1, 2, 3]);
    assert_eq!(
        pinned
            .read(Path::new("/live-only.m"))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::NotFound
    );
}
