use crate::{
    js::JsFsProvider,
    pinned::{InputSnapshotReference, PinnedFsProvider},
    FsProvider,
};
use js_sys::Function;
use std::{io::ErrorKind, path::Path, sync::Arc};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

#[wasm_bindgen_test]
async fn pinned_inputs_use_the_original_wasm_provider_and_exact_versions() {
    let host = Function::new_no_args(
        r#"
        return {
            owner: true,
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
            }
        };
        "#,
    )
    .call0(&JsValue::UNDEFINED)
    .unwrap();
    let provider = Arc::new(JsFsProvider::new(&host).unwrap());
    let pinned = PinnedFsProvider::from_snapshot(
        provider,
        InputSnapshotReference {
            snapshot_id: "snap_0123456789abcdef0123456789abcdef".into(),
        },
    )
    .unwrap();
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
