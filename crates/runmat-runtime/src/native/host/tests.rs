use super::*;

unsafe extern "C" fn retain(_: *mut c_void, _: NativeValueRef) -> NativeHostStatus {
    NativeHostStatus::OK
}

unsafe extern "C" fn release(_: *mut c_void, _: NativeValueRef) -> NativeHostStatus {
    NativeHostStatus::OK
}

unsafe extern "C" fn safepoint(
    _: *mut c_void,
    _: *const NativeSafepoint,
    _: *mut NativeExit,
) -> NativeHostStatus {
    NativeHostStatus::OK
}

unsafe extern "C" fn source(
    _: *mut c_void,
    _: u32,
    _: *mut NativeSourceMapEntry,
) -> NativeHostStatus {
    NativeHostStatus::OK
}

unsafe extern "C" fn site(
    _: *mut c_void,
    _: *mut NativeCall,
    _: *const crate::native::NativeSiteRequest,
    _: *mut crate::native::NativeSiteOutcome,
    _: *mut NativeExit,
) -> NativeHostStatus {
    NativeHostStatus::OK
}

fn table() -> NativeHostVTable {
    NativeHostVTable {
        abi_version: NATIVE_ABI_VERSION.encoded(),
        struct_size: std::mem::size_of::<NativeHostVTable>() as u32,
        context: std::ptr::null_mut(),
        retain_value: Some(retain),
        release_value: Some(release),
        poll_safepoint: Some(safepoint),
        source_lookup: Some(source),
        execute_site: Some(site),
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn host_table_requires_version_size_and_every_service() {
    assert_eq!(table().validate(), Ok(()));
    assert!(NativeHostStatus::OK.is_known());
    assert!(!NativeHostStatus(u32::MAX).is_known());

    let mut missing = table();
    missing.execute_site = None;
    assert_eq!(
        missing.validate().unwrap_err().field,
        "native.host.callbacks"
    );

    let mut future = table();
    future.abi_version += 1;
    assert_eq!(
        future.validate().unwrap_err().field,
        "native.host.abi_version"
    );
}
