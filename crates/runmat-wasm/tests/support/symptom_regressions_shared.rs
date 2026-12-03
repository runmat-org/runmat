#![cfg(target_arch = "wasm32")]

use runmat_wasm::{init_runmat, RunMatWasm};
use serde::Deserialize;
use wasm_bindgen::JsValue;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ExecPayload {
    pub(crate) error: Option<ExecError>,
    pub(crate) stdout: Vec<ExecStream>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ExecError {
    pub(crate) message: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ExecStream {
    pub(crate) stream: String,
    pub(crate) text: String,
}

fn init_options(enable_gpu: bool) -> JsValue {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(
        &options,
        &JsValue::from_str("enableGpu"),
        &JsValue::from_bool(enable_gpu),
    )
    .expect("set enableGpu");
    js_sys::Reflect::set(
        &options,
        &JsValue::from_str("fsProvider"),
        &test_fs_provider(),
    )
    .expect("set fsProvider");
    options.into()
}

pub(crate) fn test_fs_provider() -> JsValue {
    fs_provider(false)
}

/// The test provider with the coherent workspace contract the SDK's
/// in-memory and IndexedDB providers declare (`localWorkspaceTransactions`):
/// `captureWorkspace`, `publishWorkspace` and `lookupWorkspacePublication`
/// with the semantics of `bindings/ts/src/fs/browser-workspace.ts` and
/// `workspace-memory.ts` (revision over the captured scope, compare and
/// publish against the expected revision, idempotent receipts, `id_reused`
/// for a reused identity with other contents).
#[allow(dead_code)]
pub(crate) fn test_workspace_fs_provider() -> JsValue {
    fs_provider(true)
}

fn fs_provider(workspace: bool) -> JsValue {
    use wasm_bindgen::JsCast;
    let factory: js_sys::Function = js_sys::eval(FS_PROVIDER_SOURCE)
        .expect("compile wasm test filesystem provider")
        .dyn_into()
        .expect("provider factory is a function");
    factory
        .call1(&JsValue::NULL, &JsValue::from_bool(workspace))
        .expect("create wasm test filesystem provider")
}

const FS_PROVIDER_SOURCE: &str = r#"
(function (workspace) {
  const files = new Map();
  const dirs = new Set(["/"]);
  let generation = 0;
  const now = () => Date.now();
  const modified = new Map([["/", now()]]);
  const normalize = (path) => {
    let text = String(path || "/").replace(/\\/g, "/");
    if (!text.startsWith("/")) text = "/" + text;
    const parts = [];
    for (const part of text.split("/")) {
      if (!part || part === ".") continue;
      if (part === "..") parts.pop();
      else parts.push(part);
    }
    return "/" + parts.join("/");
  };
  const parentOf = (path) => {
    const normalized = normalize(path);
    const index = normalized.lastIndexOf("/");
    return index <= 0 ? "/" : normalized.slice(0, index);
  };
  const baseName = (path) => normalize(path).split("/").pop() || "";
  const notFound = (path) => {
    const err = new Error(`NotFound: ${normalize(path)}`);
    err.name = "NotFoundError";
    err.code = "NotFound";
    return err;
  };
  const ensureDir = (path) => {
    const normalized = normalize(path);
    if (!dirs.has(normalized)) throw notFound(normalized);
  };
  const createDirAll = (path) => {
    const normalized = normalize(path);
    let current = "";
    for (const part of normalized.split("/").filter(Boolean)) {
      current = `${current}/${part}`;
      dirs.add(current);
      modified.set(current, now());
    }
    generation += 1;
  };
  const bytesOf = (data) => {
    if (data instanceof Uint8Array) return data.slice();
    if (ArrayBuffer.isView(data)) {
      return new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
    }
    return new Uint8Array(data).slice();
  };
  const writeFile = async (path, data) => {
    await Promise.resolve();
    const normalized = normalize(path);
    createDirAll(parentOf(normalized));
    files.set(normalized, bytesOf(data));
    modified.set(normalized, now());
    generation += 1;
  };
  const readFile = async (path) => {
    await Promise.resolve();
    const normalized = normalize(path);
    const data = files.get(normalized);
    if (!data) throw notFound(normalized);
    return data.slice();
  };
  const atomicCreateNew = (path, data) => {
    const normalized = normalize(path);
    ensureDir(parentOf(normalized));
    if (dirs.has(normalized)) throw new Error("Path is a directory");
    const existing = files.get(normalized);
    if (existing) return {kind: "existing", result: Array.from(existing)};
    files.set(normalized, bytesOf(data));
    modified.set(normalized, now());
    generation += 1;
    return {kind: "published", result: {durability: "atomic_visibility"}};
  };
  const removeFile = (path) => {
    const normalized = normalize(path);
    if (!files.delete(normalized)) throw notFound(normalized);
    modified.delete(normalized);
    generation += 1;
  };
  const metadata = (path) => {
    const normalized = normalize(path);
    if (dirs.has(normalized)) {
      return { fileType: "directory", len: 0, modified: modified.get(normalized) || now(), readonly: false };
    }
    const data = files.get(normalized);
    if (!data) throw notFound(normalized);
    return { fileType: "file", len: data.length, modified: modified.get(normalized) || now(), readonly: false };
  };
  const readDir = (path) => {
    const normalized = normalize(path);
    ensureDir(normalized);
    const prefix = normalized === "/" ? "/" : `${normalized}/`;
    const names = new Set();
    for (const dir of dirs) {
      if (dir !== normalized && dir.startsWith(prefix)) {
        const rest = dir.slice(prefix.length);
        if (rest && !rest.includes("/")) names.add(rest);
      }
    }
    for (const file of files.keys()) {
      if (file.startsWith(prefix)) {
        const rest = file.slice(prefix.length);
        if (rest && !rest.includes("/")) names.add(rest);
      }
    }
    return Array.from(names).sort().map((name) => {
      const child = normalized === "/" ? `/${name}` : `${normalized}/${name}`;
      return { path: child, fileName: name, fileType: dirs.has(child) ? "directory" : "file" };
    });
  };
  const createDir = (path) => {
    const normalized = normalize(path);
    ensureDir(parentOf(normalized));
    dirs.add(normalized);
    modified.set(normalized, now());
    generation += 1;
  };
  const removeDir = (path) => {
    const normalized = normalize(path);
    if (normalized === "/" || !dirs.has(normalized)) throw notFound(normalized);
    if (readDir(normalized).length > 0) throw new Error(`DirectoryNotEmpty: ${normalized}`);
    dirs.delete(normalized);
    modified.delete(normalized);
    generation += 1;
  };
  const removeDirAll = (path) => {
    const normalized = normalize(path);
    if (normalized === "/") throw new Error("Cannot remove root");
    for (const dir of Array.from(dirs)) {
      if (dir === normalized || dir.startsWith(`${normalized}/`)) {
        dirs.delete(dir);
        modified.delete(dir);
      }
    }
    for (const file of Array.from(files.keys())) {
      if (file === normalized || file.startsWith(`${normalized}/`)) {
        files.delete(file);
        modified.delete(file);
      }
    }
    generation += 1;
  };
  // rename moves entries before it returns; the asynchronous writeFile
  // would publish the destination only after a later microtask.
  const moveFile = (src, dst) => {
    createDirAll(parentOf(dst));
    files.set(dst, files.get(src));
    modified.set(dst, now());
    files.delete(src);
    modified.delete(src);
  };
  const rename = (from, to) => {
    const src = normalize(from);
    const dst = normalize(to);
    if (files.has(src)) {
      moveFile(src, dst);
      return;
    }
    if (!dirs.has(src)) throw notFound(src);
    createDirAll(dst);
    for (const file of Array.from(files.keys())) {
      if (file.startsWith(`${src}/`)) {
        moveFile(file, `${dst}${file.slice(src.length)}`);
      }
    }
    removeDirAll(src);
  };
  // Coherent workspace contract (port of browser-workspace.ts).
  const receipts = new Map();
  const invalid = (message) => {
    const err = new Error(message);
    err.name = "InvalidInput";
    err.code = "InvalidInput";
    return err;
  };
  const within = (path, root) => root === "/" ? path !== "/" : path.startsWith(`${root}/`);
  const join = (root, rel) => {
    const text = String(rel);
    if (!text || text.startsWith("/")) throw invalid("Workspace paths must be relative project files");
    const path = normalize(`${root}/${text}`);
    if (!within(path, root)) throw invalid("Workspace path leaves its root");
    return path;
  };
  const scope = (request) => {
    const root = normalize(request.root);
    if (!dirs.has(root)) throw notFound(root);
    const excluded = [...new Set((request.excluded_subtrees || []).map((value) => join(root, value)))].sort();
    const included = (path) => within(path, root)
      && !excluded.some((value) => path === value || path.startsWith(`${value}/`));
    return { root, excluded, included };
  };
  const wire = (value) => JSON.stringify(value, (_key, item) =>
    item instanceof Uint8Array ? Array.from(item) : item);
  const sha256 = async (value) => {
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(wire(value)));
    return Array.from(new Uint8Array(digest));
  };
  const sameRevision = (left, right) => left.length === right.length
    && left.every((value, index) => value === right[index]);
  const selected = (request) => {
    const { root, excluded, included } = scope(request);
    const fileEntries = [...files].filter(([path]) => included(path)).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
    const dirEntries = [...dirs].filter(included).sort();
    return { root, excluded, fileEntries, dirEntries };
  };
  const captureWorkspace = async (request) => {
    if (!Number.isSafeInteger(Number(request.max_files)) || Number(request.max_files) < 1
      || !Number.isSafeInteger(Number(request.max_bytes)) || Number(request.max_bytes) < 1) {
      throw invalid("Invalid workspace capture budget");
    }
    const { root, excluded, fileEntries, dirEntries } = selected(request);
    let bytes = 0;
    for (const [, data] of fileEntries) bytes += data.length;
    if (fileEntries.length > Number(request.max_files) || bytes > Number(request.max_bytes)) {
      throw invalid("Workspace capture exceeds its budget");
    }
    const contents = fileEntries.map(([path, data]) => [path, data.slice()]);
    const revision = await sha256(["runmat-test-workspace-v1", root, excluded, dirEntries, contents]);
    const version = revision.map((value) => value.toString(16).padStart(2, "0")).join("");
    const offset = root === "/" ? 1 : root.length + 1;
    return {
      root: request.root,
      excluded_subtrees: [...(request.excluded_subtrees || [])],
      revision,
      files: contents.map(([path, data]) => ({ path: path.slice(offset), version, bytes: data, readonly: false })),
    };
  };
  const publicationKey = (request) => {
    const id = Array.from(request.id || []);
    if (id.length !== 16 || id.some((value) => !Number.isInteger(value) || value < 0 || value > 255)) {
      throw invalid("Invalid publication identity");
    }
    return id.map((value) => value.toString(16).padStart(2, "0")).join("");
  };
  const reconcile = (receipt, digest) => receipt
    ? sameRevision(receipt.digest, digest) ? structuredClone(receipt.outcome) : { type: "id_reused" }
    : null;
  const lookupWorkspacePublication = async (request) =>
    reconcile(receipts.get(publicationKey(request)), await sha256(request));
  const publishWorkspace = async (request, budget) => {
    const maxBytes = Number(budget && budget.max_bytes);
    const maxEntries = Number(budget && budget.max_entries);
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 1 || !Number.isSafeInteger(maxEntries) || maxEntries < 1) {
      throw invalid("Invalid workspace budget");
    }
    const key = publicationKey(request);
    const digest = await sha256(request);
    const prior = reconcile(receipts.get(key), digest);
    if (prior) return prior;
    const edits = request.edits || [];
    if (!edits.length) throw invalid("Invalid publication edit count");
    if (edits.length > maxEntries) throw invalid("Publication exceeds the run's workspace entry budget");
    const capture = { root: request.root, excluded_subtrees: request.excluded_subtrees, max_files: maxEntries, max_bytes: maxBytes };
    const started = generation;
    const current = await captureWorkspace(capture);
    if (!sameRevision(current.revision, Array.from(request.expected_revision))) {
      return { type: "conflict", current: current.revision };
    }
    if (generation !== started) {
      return { type: "conflict", current: (await captureWorkspace(capture)).revision };
    }
    // Validate every edit on copies, then commit with no await in between.
    const { root, included } = scope(request);
    const nextFiles = new Map(files);
    const nextDirs = new Set(dirs);
    const target = (rel) => {
      const path = join(root, rel);
      if (!included(path)) throw invalid("Workspace edit targets an excluded subtree");
      return path;
    };
    const parents = (path) => {
      let current = "";
      const parts = path.split("/").filter(Boolean);
      for (const part of parts.slice(0, -1)) {
        current = `${current}/${part}`;
        if (nextFiles.has(current)) throw invalid("Workspace parent is a file");
        nextDirs.add(current);
      }
    };
    let written = 0;
    for (const edit of edits) {
      if (edit.type === "write") {
        const path = target(edit.path);
        if (nextDirs.has(path)) throw invalid("Workspace source edit targets a directory");
        written += edit.bytes.length;
        if (written > maxBytes) throw invalid("Publication exceeds the run's workspace byte budget");
        parents(path);
        nextFiles.set(path, bytesOf(edit.bytes));
      } else if (edit.type === "remove") {
        const path = target(edit.path);
        if (!nextFiles.delete(path)) throw notFound(path);
      } else if (edit.type === "rename") {
        const from = target(edit.from);
        const to = target(edit.to);
        const data = nextFiles.get(from);
        if (!data) throw notFound(from);
        if (nextFiles.has(to) || nextDirs.has(to)) throw invalid("Workspace rename destination exists");
        parents(to);
        nextFiles.delete(from);
        nextFiles.set(to, data);
      } else {
        throw invalid("Unknown workspace edit");
      }
    }
    const committed = Date.now();
    files.clear();
    for (const [path, data] of nextFiles) files.set(path, data);
    for (const dir of nextDirs) if (!dirs.has(dir)) { dirs.add(dir); modified.set(dir, committed); }
    for (const edit of edits) {
      for (const rel of edit.type === "rename" ? [edit.from, edit.to] : [edit.path]) {
        const path = join(root, rel);
        if (files.has(path)) modified.set(path, committed); else modified.delete(path);
      }
    }
    generation += 1;
    const after = await captureWorkspace(capture);
    const outcome = { type: "published", receipt: { id: Array.from(request.id), revision: after.revision } };
    receipts.set(key, { digest, outcome });
    return structuredClone(outcome);
  };
  const workspaceContract = workspace ? {
    localWorkspaceTransactions: true,
    captureWorkspace,
    lookupWorkspacePublication,
    publishWorkspace,
  } : {};
  return {
    ...workspaceContract,
    readFile,
    writeFile,
    atomicCreateNew,
    removeFile,
    metadata,
    symlinkMetadata: metadata,
    readDir,
    canonicalize: normalize,
    createDir,
    createDirAll,
    removeDir,
    removeDirAll,
    rename,
    setReadonly: function () {}
  };
})
"#;

pub(crate) async fn execute_script_with_runtime(runtime: &RunMatWasm, script: &str) -> ExecPayload {
    execute_script_payload(runtime, script).await
}

pub(crate) async fn execute_script_payload<T: serde::de::DeserializeOwned>(
    runtime: &RunMatWasm,
    script: &str,
) -> T {
    let request = text_execute_request("symptom_regression.m", script);
    serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(request)
            .await
            .expect("execute script"),
    )
    .expect("deserialize execution payload")
}

async fn execute_script(script: &str) -> ExecPayload {
    let runtime = init_runmat(init_options(false))
        .await
        .expect("initialize wasm runtime");
    execute_script_with_runtime(&runtime, script).await
}

fn text_execute_request(name: &str, script: &str) -> JsValue {
    let source = js_sys::Object::new();
    js_sys::Reflect::set(
        &source,
        &JsValue::from_str("kind"),
        &JsValue::from_str("text"),
    )
    .expect("set source kind");
    js_sys::Reflect::set(
        &source,
        &JsValue::from_str("name"),
        &JsValue::from_str(name),
    )
    .expect("set source name");
    js_sys::Reflect::set(
        &source,
        &JsValue::from_str("text"),
        &JsValue::from_str(script),
    )
    .expect("set source text");

    let request = js_sys::Object::new();
    js_sys::Reflect::set(&request, &JsValue::from_str("source"), source.as_ref())
        .expect("set request source");
    request.into()
}

pub(crate) fn stdout_text(payload: &ExecPayload) -> String {
    payload
        .stdout
        .iter()
        .filter(|entry| entry.stream == "stdout")
        .map(|entry| entry.text.as_str())
        .collect::<String>()
}

fn finite_stdout_numbers(stdout_text: &str) -> Vec<f64> {
    stdout_text
        .split(|ch: char| ch.is_whitespace() || matches!(ch, '[' | ']' | ',' | ';'))
        .filter_map(|part| {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                None
            } else {
                trimmed.parse::<f64>().ok()
            }
        })
        .filter(|value| value.is_finite())
        .collect()
}

pub(crate) async fn assert_signal_compatibility_harness_executes_without_runtime_error() {
    let script =
        include_str!("../../../runmat-runtime/tests/fixtures/signal_compatibility_harness.m");

    let payload = execute_script(script).await;
    if let Some(err) = payload.error {
        panic!(
            "signal compatibility harness wasm execution failed: {}",
            err.message
        );
    }
    let stdout_text = stdout_text(&payload);
    assert!(
        stdout_text.contains("RESULT_signal_compat csv=4 fft=2.0 conv=-1.0 mat=1.0"),
        "signal compatibility harness produced unexpected stdout: {stdout_text:?}"
    );
}

pub(crate) async fn assert_impedance_loop_executes_without_runtime_error() {
    let script = r#"
% Given values
f = 50;
I = 0.4;
V_target = 500e3;

% Reactance
Xc = V_target / I;

% Resistance
R = 25e3;

L = 3000:200:5000;

Vc = zeros(size(L));
Vin = zeros(size(L));

for k = 1:length(L)
    XL = 2*3.141592653589793*f*L(k);

    % Total impedance
    Z = sqrt(R^2 + (XL - Xc)^2);

    % Input voltage
    Vin(k) = I * Z;

    % Cable voltage
    Vc(k) = I * Xc;
end

disp(Vin);
disp(Vc);
"#;

    let payload = execute_script(script).await;
    if let Some(err) = payload.error {
        panic!("impedance loop wasm execution failed: {}", err.message);
    }
    let stdout_text = stdout_text(&payload);
    assert!(
        stdout_text.contains("500000"),
        "unexpected impedance loop stdout: {stdout_text:?}"
    );
}

pub(crate) async fn assert_slice_end_arithmetic_executes_without_runtime_error() {
    let script = r#"
Z = reshape(1:625, 25, 25);

hx = 1;
hy = 1;

[rows, cols] = size(Z);
DX = zeros(rows, cols);
DY = zeros(rows, cols);

% Central differences for interior
DX(:, 2:end-1) = (Z(:, 3:end) - Z(:, 1:end-2)) / (2*hx);
DY(2:end-1, :) = (Z(3:end, :) - Z(1:end-2, :)) / (2*hy);

% Forward/backward differences for edges
DX(:, 1) = (Z(:, 2) - Z(:, 1)) / hx;
DX(:, end) = (Z(:, end) - Z(:, end-1)) / hx;
DY(1, :) = (Z(2, :) - Z(1, :)) / hy;
DY(end, :) = (Z(end, :) - Z(end-1, :)) / hy;

probe = DX(13, 13) + DY(13, 13);
disp(probe);
"#;

    let payload = execute_script(script).await;
    if let Some(err) = payload.error {
        panic!("slice arithmetic wasm execution failed: {}", err.message);
    }
    let stdout_text = stdout_text(&payload);
    assert!(
        !stdout_text.trim().is_empty(),
        "slice arithmetic produced empty stdout unexpectedly"
    );
}

pub(crate) async fn assert_tic_toc_loop_executes_without_runtime_error() {
    let script = r#"
tic();
for k = 1:1e5
    sqrt(k);
end
elapsedStack = toc();

tic
for k = 1:1e5
    sqrt(k);
end
elapsedBare = toc;

timerVal = tic();
for k = 1:1e5
    sqrt(k);
end
elapsedHandle = toc(timerVal);

disp(elapsedStack);
disp(elapsedBare);
disp(elapsedHandle);
"#;

    let payload = execute_script(script).await;
    if let Some(err) = payload.error {
        panic!("tic/toc loop wasm execution failed: {}", err.message);
    }
    let stdout_text = stdout_text(&payload);
    let elapsed_values = finite_stdout_numbers(&stdout_text);
    assert!(
        elapsed_values.len() >= 3,
        "tic/toc loop produced unexpected stdout: {stdout_text:?}"
    );
    assert!(
        elapsed_values.iter().take(3).all(|value| *value >= 0.0),
        "tic/toc loop produced negative elapsed values: {elapsed_values:?}"
    );
}

pub(crate) async fn assert_symbolic_limit_workflow_executes_without_runtime_error() {
    let script = r#"
syms x h
f1 = limit(sin(x)/x, x, 0);
f2 = limit((cos(x+h) - cos(x))/h, h, 0);

disp(f1);
disp(f2);
"#;

    let payload = execute_script(script).await;
    if let Some(err) = payload.error {
        panic!("symbolic limit wasm execution failed: {}", err.message);
    }
    let stdout_text = stdout_text(&payload);
    assert!(
        stdout_text.split_whitespace().any(|token| token == "1"),
        "symbolic limit workflow did not print sinc limit: {stdout_text:?}"
    );
    assert!(
        stdout_text.contains("-sin(x)"),
        "symbolic limit workflow did not print derivative limit: {stdout_text:?}"
    );
}
