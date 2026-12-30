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
type Open = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char) -> *const c_char;

pub(super) enum Gateway {
    Matrix,
    DataApi,
    Native,
}

/// Select the isolated adapter before the system loader runs constructors
/// from a discoverable Matrix installation. Only inspect the module's own
/// exports. A dependency can itself export private host entry points.
pub(super) fn gateway(path: &Path) -> Option<Gateway> {
    use object::read::elf::Dyn;
    use object::{Object, ObjectSymbol};
    let cache = object::read::ReadCache::new(std::fs::File::open(path).ok()?);
    let object::File::Elf64(file) = object::File::parse(&cache).ok()? else {
        return None;
    };
    let mut gateway = false;
    let mut adapter = false;
    for symbol in file
        .dynamic_symbols()
        .filter(|symbol| symbol.is_definition())
    {
        match symbol.name_bytes().ok()? {
            b"runmatMexHostAbiVersion" => return Some(Gateway::Native),
            b"mexFunctionAdapter" if symbol.kind() == object::SymbolKind::Text => adapter = true,
            b"mexFunction" if symbol.kind() == object::SymbolKind::Text => gateway = true,
            _ => {}
        }
    }
    // Data API modules export mexFunction as well and can depend on libmex.
    // Their adapter needs a MATLAB engine and a different array interface.
    if adapter {
        return Some(Gateway::DataApi);
    }
    if !gateway {
        return Some(Gateway::Native);
    }
    let endian = file.endian();
    let sections = file.elf_section_table();
    let (dynamic, index) = sections.dynamic(endian, file.data()).ok()??;
    let strings = sections.strings(endian, file.data(), index).ok()?;
    for entry in dynamic {
        if entry.tag32(endian) == Some(object::elf::DT_NEEDED) {
            let name = strings.get(entry.val32(endian)?).ok()?;
            if matches!(name, b"libmx.so" | b"libmex.so" | b"libmat.so") {
                return Some(Gateway::Matrix);
            }
        }
    }
    Some(Gateway::Native)
}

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
            "libeng.so",
            include_bytes!(concat!(env!("OUT_DIR"), "/libeng.so")).as_slice(),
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
        let runtime = std::env::var_os("RUNMAT_MEX_LIBSTDCXX")
            .map(|path| cpath(Path::new(&path)))
            .transpose()?;
        let error = open(
            target.as_ptr(),
            name.as_ptr(),
            runtime.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
        );
        if !error.is_null() {
            let mut message = CStr::from_ptr(error).to_string_lossy().into_owned();
            if message.contains("libstdc++.so.6") && message.contains("GLIBCXX_") {
                message.push_str(
                    ". Set RUNMAT_MEX_LIBSTDCXX to the absolute path of a trusted libstdc++.so.6 providing the required version for isolated classic MEX modules.",
                );
            }
            return Err(fail(message));
        }
    }
    Ok(library)
}
