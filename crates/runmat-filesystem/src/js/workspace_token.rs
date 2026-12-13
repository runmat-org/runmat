//! Workspace identity of a JavaScript provider object.
//!
//! The host names its workspace with `workspaceIdentity`, an object that every
//! provider over that workspace carries (a package-mount view forwards its
//! workspace's identity). A provider without one is its own workspace. The same
//! identity object always maps to the same token, so installing a new provider
//! object over one workspace keeps products keyed by that workspace.
use crate::WorkspaceToken;
use js_sys::{Object, Reflect, WeakMap};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;

thread_local! {
    // Weak keys: a retired workspace object can still be collected. Tokens stay
    // far below 2^53, so the JavaScript number holds one exactly.
    static TOKENS: WeakMap = WeakMap::new();
}

pub(super) fn workspace_token(bindings: &JsValue) -> Result<WorkspaceToken, JsValue> {
    let declared = Reflect::get(bindings, &"workspaceIdentity".into())?;
    let identity = if declared.is_undefined() || declared.is_null() {
        bindings.clone()
    } else if declared.is_object() || declared.is_function() {
        declared
    } else {
        return Err(super::convert::js_error(
            "fsProvider.workspaceIdentity must be an object",
        ));
    };
    let identity: Object = identity.unchecked_into();
    TOKENS.with(|map| {
        if let Some(raw) = map.get(&identity).as_f64() {
            return Ok(WorkspaceToken(raw as u64));
        }
        let token = WorkspaceToken::unique();
        map.set(&identity, &JsValue::from_f64(token.0 as f64));
        Ok(token)
    })
}
