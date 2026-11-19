use js_sys::{Function, Reflect, JSON};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

use super::{init_options, shared};

#[wasm_bindgen_test(async)]
async fn saved_file_execution_reads_the_pinned_source_and_companion() {
    let runtime = runmat_wasm::init_runmat(init_options(false)).await.unwrap();
    let provider = Function::new_with_args(
        "base",
        r#"
        const snapshotId = 'snap_0123456789abcdef0123456789abcdef';
        const encoder = new TextEncoder();
        const pinned = new Map([
            ['/pinnedMain.m', ['main-captured', encoder.encode(
                "assert(pinnedHelper() == 42);\ndisp('pinned companion ran');\n")]],
            ['/pinnedHelper.m', ['helper-captured', encoder.encode(
                'function value = pinnedHelper()\nvalue = 42;\nend\n')]],
        ]);
        const liveOnly = '/liveOnly.m';
        const readFile = base.readFile;
        const entry = (path) => {
            if (path === '/') return {path, content: {kind: 'directory'}};
            const file = pinned.get(path);
            return file ? {path, content: {kind: 'file', versionId: file[0], size: file[1].length}} : null;
        };
        function verifyOwner(owner, id) {
            if (owner !== base || id !== snapshotId) throw new Error('wrong provider or snapshot');
        }
        return Object.assign(base, {
            versionReads: [],
            liveReads: 0,
            async readFile(path) {
                if (!pinned.has(path) && path !== liveOnly) return readFile(path);
                this.liveReads++;
                return encoder.encode("error('read the live version');\n");
            },
            async lookupPinnedInput(id, path) {
                verifyOwner(this, id);
                return {snapshotId, entry: entry(path)};
            },
            async readPinnedInputDirectoryPage(id, parent, after) {
                verifyOwner(this, id);
                if (parent !== '/' || after !== null) throw new Error('wrong directory or cursor');
                const paths = Array.from(pinned.keys()).sort();
                return {snapshotId, next: null, entries: paths.map(entry)};
            },
            async readVersion(path, id, size, snapshot) {
                verifyOwner(this, snapshot);
                const file = pinned.get(path);
                if (!file || id !== file[0] || size !== file[1].length)
                    throw new Error('wrong immutable file version');
                this.versionReads.push(path);
                return file[1].slice();
            },
        });
        "#,
    )
    .call1(&JsValue::UNDEFINED, &shared::test_fs_provider())
    .unwrap();
    runtime.set_fs_provider(provider.clone()).unwrap();

    let request = |path| {
        JSON::parse(
            &serde_json::json!({
                "source": {"kind": "path", "path": path},
                "inputManifest": {"snapshotId": "snap_0123456789abcdef0123456789abcdef"}
            })
            .to_string(),
        )
        .unwrap()
    };
    let outcome: shared::ExecPayload = serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(request("/pinnedMain.m"))
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(outcome.error.is_none(), "{:?}", outcome.error);
    assert!(shared::stdout_text(&outcome).contains("pinned companion ran"));

    let missing: shared::ExecPayload = serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(request("/liveOnly.m"))
            .await
            .unwrap(),
    )
    .unwrap();
    assert!(
        missing.error.is_some(),
        "a live-only entry ran from the snapshot"
    );
    let version_reads: Vec<String> =
        serde_wasm_bindgen::from_value(Reflect::get(&provider, &"versionReads".into()).unwrap())
            .unwrap();
    assert!(version_reads.iter().any(|path| path == "/pinnedMain.m"));
    assert!(version_reads.iter().any(|path| path == "/pinnedHelper.m"));
    assert_eq!(
        Reflect::get(&provider, &"liveReads".into())
            .unwrap()
            .as_f64(),
        Some(0.0)
    );
    runtime.dispose();
}
