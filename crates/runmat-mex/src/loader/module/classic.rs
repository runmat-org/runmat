//! Classic separate-complex C gateways, restricted to isolated workers.
//! Each adapter has its own link map and C globals. Do not change the
//! driver's search path or expose host symbols to other extensions.
use super::{Library, MexLoadError};
use std::ffi::{c_char, c_int, c_long, c_void, CStr, CString};
use std::os::unix::{ffi::OsStrExt, fs::PermissionsExt};
use std::path::Path;

#[link(name = "dl")]
extern "C" {
    fn dlmopen(namespace: c_long, path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const LM_ID_NEWLM: c_long = -1;
type Open = unsafe extern "C" fn(*const c_char, *const c_char) -> *const c_char;

pub(super) fn load(path: &Path) -> Result<Library, MexLoadError> {
    let fail = |message: String| MexLoadError::BinaryCompatibility {
        path: path.display().to_string(),
        message,
    };
    let cpath = |p: &Path| CString::new(p.as_os_str().as_bytes()).map_err(|e| fail(e.to_string()));
    let target = cpath(&path.canonicalize().map_err(|e| fail(e.to_string()))?)?;
    let name = cpath(Path::new(
        path.file_stem()
            .ok_or_else(|| fail("missing module name".into()))?,
    ))?;
    let dir = tempfile::Builder::new()
        .prefix("runmat-matrix-")
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir()
        .map_err(|e| fail(e.to_string()))?;
    for (name, bytes) in [
        (
            "libmx.so",
            include_bytes!(concat!(env!("OUT_DIR"), "/libmx.so")).as_slice(),
        ),
        (
            "libmex.so",
            include_bytes!(concat!(env!("OUT_DIR"), "/libmex.so")).as_slice(),
        ),
        (
            "libmat.so",
            include_bytes!(concat!(env!("OUT_DIR"), "/libmat.so")).as_slice(),
        ),
    ] {
        std::fs::write(dir.path().join(name), bytes).map_err(|e| fail(e.to_string()))?;
    }
    let adapter = cpath(&dir.path().join("libmat.so"))?;
    // SAFETY: the adapter and its dependencies are compiled into this
    // executable. All strings live through their calls. Library owns the
    // successful loader handle and releases it after the last invocation.
    let library: Library = unsafe {
        let handle = dlmopen(
            LM_ID_NEWLM,
            adapter.as_ptr(),
            libloading::os::unix::RTLD_NOW,
        );
        if handle.is_null() {
            let e = dlerror();
            return Err(fail(if e.is_null() {
                "cannot load Matrix adapter".into()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            }));
        }
        libloading::os::unix::Library::from_raw(handle).into()
    };
    // SAFETY: this entry belongs to the bundled adapter. It copies the
    // name and returns either NULL or a diagnostic valid until dlclose.
    unsafe {
        let open = library
            .get::<Open>(b"runmatOpenMatrixModule\0")
            .map_err(|e| fail(e.to_string()))?;
        let error = open(target.as_ptr(), name.as_ptr());
        if !error.is_null() {
            return Err(fail(CStr::from_ptr(error).to_string_lossy().into_owned()));
        }
    }
    Ok(library)
}
