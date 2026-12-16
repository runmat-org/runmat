use super::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn version_and_contract_identity_are_stable() {
    assert_eq!(NATIVE_ABI_VERSION.encoded(), 0x0001_0008);
    assert_eq!(
        native_abi_contract_fingerprint().to_string(),
        "sha256:a4c3b5d36f92f14de55bc5581b800bb517cc08c781bdd90caa74a558a2e7ed20"
    );
    let current = runmat_execution::host::NativeAbiBinding {
        schema_version: NATIVE_ABI_SCHEMA_VERSION,
        encoded_version: NATIVE_ABI_VERSION.encoded(),
        contract_fingerprint: native_abi_contract_fingerprint(),
        layout_fingerprint: native_abi_layout_fingerprint(),
    };
    let old = runmat_execution::host::NativeAbiBinding {
        schema_version: 8,
        encoded_version: 0x0001_0007,
        ..current.clone()
    };
    assert!(
        old.require_exact(&current).is_err(),
        "pre-typed-string target archives must not pair with this host"
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn layouts_are_c_compatible_and_offsets_are_explicit() {
    let layout = native_abi_layout();
    assert_eq!(layout.pointer_width, usize::BITS as u16);
    assert_eq!(
        layout.runtime_builtin_binding,
        NativeTypeLayout::of::<crate::builtin::RuntimeBuiltinBinding>()
    );
    assert_eq!(
        layout.host_status,
        NativeTypeLayout {
            size: 4,
            alignment: 4
        }
    );
    assert_eq!(
        layout.value,
        NativeTypeLayout {
            size: 16,
            alignment: 8
        }
    );
    assert_eq!(
        layout.root,
        NativeTypeLayout {
            size: 24,
            alignment: 8
        }
    );
    assert_eq!(
        layout.source,
        NativeTypeLayout {
            size: 24,
            alignment: 8
        }
    );
    assert_eq!(std::mem::offset_of!(NativeFrame, caller), 16);
    assert_eq!(std::mem::offset_of!(NativeCall, host), 16);
    assert_eq!(std::mem::offset_of!(NativeExit, exception), 16);
    assert_eq!(std::mem::offset_of!(NativeResumeState, phase), 12);
    assert_eq!(std::mem::offset_of!(NativeResumeState, ordinal), 16);
    assert_eq!(std::mem::offset_of!(NativeResumeState, bytecode_pc), 32);
    assert_eq!(
        layout.site_request,
        NativeTypeLayout {
            size: 24,
            alignment: 4
        }
    );
    assert_eq!(
        layout.site_outcome,
        NativeTypeLayout {
            size: 16,
            alignment: 4
        }
    );
    assert!(
        std::mem::offset_of!(NativeHostVTable, execute_site)
            > std::mem::offset_of!(NativeHostVTable, source_lookup)
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn target_layout_fingerprint_is_deterministic() {
    assert_eq!(
        native_abi_layout_fingerprint(),
        native_abi_layout_fingerprint()
    );
    assert_ne!(
        native_abi_layout_fingerprint(),
        native_abi_contract_fingerprint()
    );
}
