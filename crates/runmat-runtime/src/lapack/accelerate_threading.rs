//! The macOS 15+ caller-thread BLAS/LAPACK model. The release deployment
//! minimum is older, so optional symbols must not become strong imports.

use std::ffi::{c_int, c_uint, CStr};
use std::sync::OnceLock;

const LIBBLAS: &CStr = c"/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/libBLAS.dylib";
// The SDK's thread_api.h declares the enum with unsigned int ABI.
const MULTI: c_uint = 0;
const SINGLE: c_uint = 1;
type Get = unsafe extern "C" fn() -> c_uint;
type Set = unsafe extern "C" fn(c_uint) -> c_int;

#[derive(Clone, Copy)]
struct Api {
    get: Get,
    set: Set,
}

impl Api {
    fn model(self) -> c_uint {
        // SAFETY: load_api validates the system symbol with the SDK ABI.
        unsafe { (self.get)() }
    }

    fn select(self, model: c_uint) -> bool {
        // SAFETY: only known, SDK-defined model values reach this call.
        unsafe { (self.set)(model) == 0 && (self.get)() == model }
    }
}

fn load_api() -> Option<Api> {
    // SAFETY: this exact system libBLAS is already a dependency of the
    // strongly linked Accelerate framework. NOLOAD neither loads another
    // library nor invokes initialization; FIRST prevents search fallthrough.
    unsafe {
        let image = libc::dlopen(
            LIBBLAS.as_ptr(),
            libc::RTLD_NOLOAD | libc::RTLD_FIRST | libc::RTLD_LOCAL | libc::RTLD_LAZY,
        );
        if image.is_null() {
            return None;
        }
        let get = libc::dlsym(image, c"BLASGetThreading".as_ptr());
        let set = libc::dlsym(image, c"BLASSetThreading".as_ptr());
        let owns = |symbol: *mut libc::c_void| {
            let mut info = std::mem::MaybeUninit::<libc::Dl_info>::uninit();
            if symbol.is_null() || libc::dladdr(symbol, info.as_mut_ptr()) == 0 {
                return false;
            }
            let info = info.assume_init();
            !info.dli_fname.is_null() && CStr::from_ptr(info.dli_fname) == LIBBLAS
        };
        let api = if owns(get) && owns(set) {
            Some(Api {
                get: std::mem::transmute::<*mut libc::c_void, Get>(get),
                set: std::mem::transmute::<*mut libc::c_void, Set>(set),
            })
        } else {
            None
        };
        // Drop just the NOLOAD reference. Accelerate's strong link keeps
        // this dependency and its symbols alive for the process lifetime.
        libc::dlclose(image);
        api
    }
}

fn api() -> Option<Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    *API.get_or_init(load_api)
}

pub(crate) fn available() -> bool {
    api().is_some()
}

pub(crate) fn observed_single_threaded() -> bool {
    api().is_some_and(|api| api.model() == SINGLE)
}

/// Accelerate's default model: BLAS and LAPACK calls use every core.
pub(crate) fn observed_multi_threaded() -> bool {
    api().is_some_and(|api| api.model() == MULTI)
}

#[derive(Debug, thiserror::Error)]
#[error("Accelerate could not apply or restore the selected single-thread mode")]
pub(crate) struct ThreadingError;

struct Restore {
    api: Api,
    model: c_uint,
    armed: bool,
}

impl Restore {
    fn restore(&self) -> bool {
        self.api.model() == self.model || self.api.select(self.model)
    }

    fn finish(mut self) -> Result<(), ThreadingError> {
        self.armed = !self.restore();
        if self.armed {
            Err(ThreadingError)
        } else {
            Ok(())
        }
    }
}

impl Drop for Restore {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.restore();
        }
    }
}

/// Keep the mode change within the synchronous numerical call, including
/// when query and compute run on different owned blocking workers.
pub(crate) fn with_single_thread<T>(run: impl FnOnce() -> T) -> Result<T, ThreadingError> {
    let api = api().ok_or(ThreadingError)?;
    let former = api.model();
    if !matches!(former, SINGLE | MULTI) {
        return Err(ThreadingError);
    }
    let restore = Restore {
        api,
        model: former,
        armed: true,
    };
    if former != SINGLE && !api.select(SINGLE) {
        return Err(ThreadingError);
    }
    let result = run();
    restore.finish()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_thread_scope_observes_and_restores_the_linked_model() {
        let Some(api) = api() else {
            // A missing symbol is expected on older releases. On a
            // supported system this fixture must catch loader mistakes.
            let output = std::process::Command::new("/usr/bin/sw_vers")
                .args(["-productVersion"])
                .output()
                .expect("read macOS test host version");
            assert!(output.status.success());
            let version = std::str::from_utf8(&output.stdout).unwrap();
            let major: u32 = version.trim().split('.').next().unwrap().parse().unwrap();
            assert!(
                major < 15,
                "missing Accelerate thread controls on macOS {version}"
            );
            return;
        };
        let before = api.model();
        let (ready, observe) = std::sync::mpsc::channel();
        let (sample, react) = std::sync::mpsc::channel();
        let other = std::thread::spawn(move || {
            let former = api.model();
            ready.send(()).unwrap();
            react.recv().unwrap();
            assert_eq!(api.model(), former);
            ready.send(()).unwrap();
        });
        observe.recv().unwrap();
        with_single_thread(|| {
            assert_eq!(api.model(), SINGLE);
            sample.send(()).unwrap();
            observe.recv().unwrap();
            with_single_thread(|| assert_eq!(api.model(), SINGLE)).unwrap();
            assert_eq!(api.model(), SINGLE);
            let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
                crate::execution::RuntimeExecutionService::new(),
            ));
            runtime.initialize_computational_thread_policy();
            assert_eq!(runtime.computational_thread_maximum(), Some(1));
            runtime
        })
        .map(|selected| assert_eq!(selected.computational_thread_maximum(), Some(1)))
        .unwrap();
        other.join().unwrap();
        assert_eq!(api.model(), before);
    }
}
