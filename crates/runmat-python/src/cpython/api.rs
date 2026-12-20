use std::ffi::{c_char, c_double, c_int, c_longlong, c_ulong, c_ulonglong, c_void, CStr, CString};
use std::mem::ManuallyDrop;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::Library;

use super::process_owner::{
    resolve_environment_path, ProcessPythonEnvironment, PROCESS_INTERPRETER,
};
use super::support::unicode;
use crate::value::PythonBufferOwner;
use crate::{PythonError, PythonInstallation};

pub(crate) type PyObject = c_void;
pub(crate) type PySsize = isize;
pub(crate) type PyGilState = c_int;
type PyCapsuleDestructor = unsafe extern "C" fn(*mut PyObject);
pub(crate) type PyCapsuleGetPointer =
    unsafe extern "C" fn(*mut PyObject, *const c_char) -> *mut c_void;
pub(crate) type PyMethod = unsafe extern "C" fn(*mut PyObject, *mut PyObject) -> *mut PyObject;

#[derive(Clone, Copy)]
pub(crate) struct PythonInterrupt {
    pub(super) ensure: unsafe extern "C" fn() -> PyGilState,
    pub(super) release: unsafe extern "C" fn(PyGilState),
    pub(super) set_async_exception: unsafe extern "C" fn(c_ulong, *mut PyObject) -> c_int,
    pub(super) thread: c_ulong,
    pub(super) exception: usize,
}

impl PythonInterrupt {
    pub(crate) fn request(self) -> bool {
        // SAFETY: attaching this caller is required by PyThreadState_SetAsyncExc.
        // The exception is an owned builtin reference retained by the interpreter,
        // and the target identity was captured on its execution lane.
        unsafe {
            let state = (self.ensure)();
            let changed = (self.set_async_exception)(self.thread, self.exception as *mut PyObject);
            (self.release)(state);
            changed == 1
        }
    }
}

#[repr(C)]
pub(crate) struct PyMethodDef {
    pub name: *const c_char,
    pub method: PyMethod,
    pub flags: c_int,
    pub documentation: *const c_char,
}

static CAPSULE_GET_POINTER: OnceLock<PyCapsuleGetPointer> = OnceLock::new();

pub(crate) unsafe fn capsule_pointer(capsule: *mut PyObject, name: *const c_char) -> *mut c_void {
    CAPSULE_GET_POINTER
        .get()
        .map_or(std::ptr::null_mut(), |get| unsafe { get(capsule, name) })
}

pub(crate) struct CpythonApi {
    pub py_initialize_ex: unsafe extern "C" fn(c_int),
    pub py_is_initialized: unsafe extern "C" fn() -> c_int,
    pub py_get_version: unsafe extern "C" fn() -> *const c_char,
    pub py_gil_state_ensure: unsafe extern "C" fn() -> PyGilState,
    pub py_gil_state_release: unsafe extern "C" fn(PyGilState),
    pub py_eval_save_thread: unsafe extern "C" fn() -> *mut c_void,
    py_sys_get_object: unsafe extern "C" fn(*const c_char) -> *mut PyObject,
    pub py_import_import_module: unsafe extern "C" fn(*const c_char) -> *mut PyObject,
    pub py_import_get_module_dict: unsafe extern "C" fn() -> *mut PyObject,
    pub py_object_get_attr_string:
        unsafe extern "C" fn(*mut PyObject, *const c_char) -> *mut PyObject,
    pub py_object_type: unsafe extern "C" fn(*mut PyObject) -> *mut PyObject,
    pub py_type_get_flags: unsafe extern "C" fn(*mut PyObject) -> c_ulong,
    pub py_type_get_slot: unsafe extern "C" fn(*mut PyObject, c_int) -> *mut c_void,
    pub py_object_set_attr_string:
        unsafe extern "C" fn(*mut PyObject, *const c_char, *mut PyObject) -> c_int,
    pub py_object_call:
        unsafe extern "C" fn(*mut PyObject, *mut PyObject, *mut PyObject) -> *mut PyObject,
    pub py_object_is_instance: unsafe extern "C" fn(*mut PyObject, *mut PyObject) -> c_int,
    pub py_object_is_true: unsafe extern "C" fn(*mut PyObject) -> c_int,
    pub py_callable_check: unsafe extern "C" fn(*mut PyObject) -> c_int,
    pub py_object_str: unsafe extern "C" fn(*mut PyObject) -> *mut PyObject,
    pub py_object_get_item: unsafe extern "C" fn(*mut PyObject, *mut PyObject) -> *mut PyObject,
    pub py_object_set_item:
        unsafe extern "C" fn(*mut PyObject, *mut PyObject, *mut PyObject) -> c_int,
    pub py_object_get_iter: unsafe extern "C" fn(*mut PyObject) -> *mut PyObject,
    pub py_iter_next: unsafe extern "C" fn(*mut PyObject) -> *mut PyObject,
    pub py_sequence_check: unsafe extern "C" fn(*mut PyObject) -> c_int,
    pub py_mapping_check: unsafe extern "C" fn(*mut PyObject) -> c_int,
    pub py_tuple_new: unsafe extern "C" fn(PySsize) -> *mut PyObject,
    pub py_tuple_set_item: unsafe extern "C" fn(*mut PyObject, PySsize, *mut PyObject) -> c_int,
    pub py_tuple_get_item: unsafe extern "C" fn(*mut PyObject, PySsize) -> *mut PyObject,
    pub py_tuple_size: unsafe extern "C" fn(*mut PyObject) -> PySsize,
    pub py_list_new: unsafe extern "C" fn(PySsize) -> *mut PyObject,
    pub py_list_set_item: unsafe extern "C" fn(*mut PyObject, PySsize, *mut PyObject) -> c_int,
    pub py_list_as_tuple: unsafe extern "C" fn(*mut PyObject) -> *mut PyObject,
    pub py_dict_items: unsafe extern "C" fn(*mut PyObject) -> *mut PyObject,
    pub py_list_get_item: unsafe extern "C" fn(*mut PyObject, PySsize) -> *mut PyObject,
    pub py_list_size: unsafe extern "C" fn(*mut PyObject) -> PySsize,
    pub py_list_set_slice:
        unsafe extern "C" fn(*mut PyObject, PySsize, PySsize, *mut PyObject) -> c_int,
    pub py_dict_new: unsafe extern "C" fn() -> *mut PyObject,
    pub py_dict_next: unsafe extern "C" fn(
        *mut PyObject,
        *mut PySsize,
        *mut *mut PyObject,
        *mut *mut PyObject,
    ) -> c_int,
    pub py_dict_get_item_string:
        unsafe extern "C" fn(*mut PyObject, *const c_char) -> *mut PyObject,
    pub py_dict_del_item_string: unsafe extern "C" fn(*mut PyObject, *const c_char) -> c_int,
    pub py_module_get_dict: unsafe extern "C" fn(*mut PyObject) -> *mut PyObject,
    pub py_dict_set_item:
        unsafe extern "C" fn(*mut PyObject, *mut PyObject, *mut PyObject) -> c_int,
    pub py_dict_set_item_string:
        unsafe extern "C" fn(*mut PyObject, *const c_char, *mut PyObject) -> c_int,
    pub py_float_from_double: unsafe extern "C" fn(c_double) -> *mut PyObject,
    pub py_float_as_double: unsafe extern "C" fn(*mut PyObject) -> c_double,
    pub py_long_from_long_long: unsafe extern "C" fn(c_longlong) -> *mut PyObject,
    pub py_long_from_unsigned_long_long: unsafe extern "C" fn(c_ulonglong) -> *mut PyObject,
    pub py_long_as_long_long_and_overflow:
        unsafe extern "C" fn(*mut PyObject, *mut c_int) -> c_longlong,
    pub py_long_as_unsigned_long_long: unsafe extern "C" fn(*mut PyObject) -> c_ulonglong,
    pub py_bool_from_long: unsafe extern "C" fn(c_int) -> *mut PyObject,
    pub py_complex_from_doubles: unsafe extern "C" fn(c_double, c_double) -> *mut PyObject,
    pub py_complex_real_as_double: unsafe extern "C" fn(*mut PyObject) -> c_double,
    pub py_complex_imag_as_double: unsafe extern "C" fn(*mut PyObject) -> c_double,
    pub py_unicode_from_string_and_size:
        unsafe extern "C" fn(*const c_char, PySsize) -> *mut PyObject,
    pub py_unicode_get_length: unsafe extern "C" fn(*mut PyObject) -> PySsize,
    pub py_unicode_compare_with_ascii_string:
        unsafe extern "C" fn(*mut PyObject, *const c_char) -> c_int,
    pub py_unicode_as_utf8_and_size:
        unsafe extern "C" fn(*mut PyObject, *mut PySsize) -> *const c_char,
    pub py_bytes_from_string_and_size:
        unsafe extern "C" fn(*const c_char, PySsize) -> *mut PyObject,
    pub py_bytes_as_string_and_size:
        unsafe extern "C" fn(*mut PyObject, *mut *mut c_char, *mut PySsize) -> c_int,
    pub py_capsule_new: unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        Option<PyCapsuleDestructor>,
    ) -> *mut PyObject,
    py_capsule_get_pointer: PyCapsuleGetPointer,
    pub py_cfunction_new_ex:
        unsafe extern "C" fn(*mut PyMethodDef, *mut PyObject, *mut PyObject) -> *mut PyObject,
    pub py_run_string_flags: unsafe extern "C" fn(
        *const c_char,
        c_int,
        *mut PyObject,
        *mut PyObject,
        *mut c_void,
    ) -> *mut PyObject,
    pub py_err_occurred: unsafe extern "C" fn() -> *mut PyObject,
    pub py_err_fetch:
        unsafe extern "C" fn(*mut *mut PyObject, *mut *mut PyObject, *mut *mut PyObject),
    pub py_err_normalize_exception:
        unsafe extern "C" fn(*mut *mut PyObject, *mut *mut PyObject, *mut *mut PyObject),
    pub py_err_clear: unsafe extern "C" fn(),
    pub py_err_set_string: unsafe extern "C" fn(*mut PyObject, *const c_char),
    pub py_thread_get_thread_ident: unsafe extern "C" fn() -> c_ulong,
    pub py_thread_state_set_async_exc: unsafe extern "C" fn(c_ulong, *mut PyObject) -> c_int,
    pub py_inc_ref: unsafe extern "C" fn(*mut PyObject),
    pub py_dec_ref: unsafe extern "C" fn(*mut PyObject),
    pub py_decode_locale: unsafe extern "C" fn(*const c_char, *mut usize) -> *mut c_void,
    pub py_set_program_name: unsafe extern "C" fn(*const c_void),
    pub py_set_python_home: unsafe extern "C" fn(*const c_void),
    initialized: bool,
    program_name: *mut c_void,
    python_home: *mut c_void,
    library_path: std::path::PathBuf,
    /// Held, never dropped: see the note above `symbol`.
    _library: ManuallyDrop<Library>,
}

impl std::fmt::Debug for CpythonApi {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CpythonApi")
            .field("initialized", &self.initialized)
            .finish_non_exhaustive()
    }
}

impl CpythonApi {
    pub(crate) fn load(path: &Path) -> Result<Self, PythonError> {
        let library = open_library(path)?;
        // SAFETY: every symbol below is part of the CPython stable embedding
        // ABI. The loaded library remains resident for the lifetime of this
        // table and, after initialization, for the lifetime of the process.
        unsafe {
            Ok(Self {
                py_initialize_ex: symbol(&library, b"Py_InitializeEx\0")?,
                py_is_initialized: symbol(&library, b"Py_IsInitialized\0")?,
                py_get_version: symbol(&library, b"Py_GetVersion\0")?,
                py_gil_state_ensure: symbol(&library, b"PyGILState_Ensure\0")?,
                py_gil_state_release: symbol(&library, b"PyGILState_Release\0")?,
                py_eval_save_thread: symbol(&library, b"PyEval_SaveThread\0")?,
                py_sys_get_object: symbol(&library, b"PySys_GetObject\0")?,
                py_import_import_module: symbol(&library, b"PyImport_ImportModule\0")?,
                py_import_get_module_dict: symbol(&library, b"PyImport_GetModuleDict\0")?,
                py_object_get_attr_string: symbol(&library, b"PyObject_GetAttrString\0")?,
                py_object_type: symbol(&library, b"PyObject_Type\0")?,
                py_type_get_flags: symbol(&library, b"PyType_GetFlags\0")?,
                py_type_get_slot: symbol(&library, b"PyType_GetSlot\0")?,
                py_object_set_attr_string: symbol(&library, b"PyObject_SetAttrString\0")?,
                py_object_call: symbol(&library, b"PyObject_Call\0")?,
                py_object_is_instance: symbol(&library, b"PyObject_IsInstance\0")?,
                py_object_is_true: symbol(&library, b"PyObject_IsTrue\0")?,
                py_callable_check: symbol(&library, b"PyCallable_Check\0")?,
                py_object_str: symbol(&library, b"PyObject_Str\0")?,
                py_object_get_item: symbol(&library, b"PyObject_GetItem\0")?,
                py_object_set_item: symbol(&library, b"PyObject_SetItem\0")?,
                py_object_get_iter: symbol(&library, b"PyObject_GetIter\0")?,
                py_iter_next: symbol(&library, b"PyIter_Next\0")?,
                py_sequence_check: symbol(&library, b"PySequence_Check\0")?,
                py_mapping_check: symbol(&library, b"PyMapping_Check\0")?,
                py_tuple_new: symbol(&library, b"PyTuple_New\0")?,
                py_tuple_set_item: symbol(&library, b"PyTuple_SetItem\0")?,
                py_tuple_get_item: symbol(&library, b"PyTuple_GetItem\0")?,
                py_tuple_size: symbol(&library, b"PyTuple_Size\0")?,
                py_list_new: symbol(&library, b"PyList_New\0")?,
                py_list_set_item: symbol(&library, b"PyList_SetItem\0")?,
                py_list_as_tuple: symbol(&library, b"PyList_AsTuple\0")?,
                py_dict_items: symbol(&library, b"PyDict_Items\0")?,
                py_list_get_item: symbol(&library, b"PyList_GetItem\0")?,
                py_list_size: symbol(&library, b"PyList_Size\0")?,
                py_list_set_slice: symbol(&library, b"PyList_SetSlice\0")?,
                py_dict_new: symbol(&library, b"PyDict_New\0")?,
                py_dict_next: symbol(&library, b"PyDict_Next\0")?,
                py_dict_get_item_string: symbol(&library, b"PyDict_GetItemString\0")?,
                py_dict_del_item_string: symbol(&library, b"PyDict_DelItemString\0")?,
                py_module_get_dict: symbol(&library, b"PyModule_GetDict\0")?,
                py_dict_set_item: symbol(&library, b"PyDict_SetItem\0")?,
                py_dict_set_item_string: symbol(&library, b"PyDict_SetItemString\0")?,
                py_float_from_double: symbol(&library, b"PyFloat_FromDouble\0")?,
                py_float_as_double: symbol(&library, b"PyFloat_AsDouble\0")?,
                py_long_from_long_long: symbol(&library, b"PyLong_FromLongLong\0")?,
                py_long_from_unsigned_long_long: symbol(
                    &library,
                    b"PyLong_FromUnsignedLongLong\0",
                )?,
                py_long_as_long_long_and_overflow: symbol(
                    &library,
                    b"PyLong_AsLongLongAndOverflow\0",
                )?,
                py_long_as_unsigned_long_long: symbol(&library, b"PyLong_AsUnsignedLongLong\0")?,
                py_bool_from_long: symbol(&library, b"PyBool_FromLong\0")?,
                py_complex_from_doubles: symbol(&library, b"PyComplex_FromDoubles\0")?,
                py_complex_real_as_double: symbol(&library, b"PyComplex_RealAsDouble\0")?,
                py_complex_imag_as_double: symbol(&library, b"PyComplex_ImagAsDouble\0")?,
                py_unicode_from_string_and_size: symbol(
                    &library,
                    b"PyUnicode_FromStringAndSize\0",
                )?,
                py_unicode_get_length: symbol(&library, b"PyUnicode_GetLength\0")?,
                py_unicode_compare_with_ascii_string: symbol(
                    &library,
                    b"PyUnicode_CompareWithASCIIString\0",
                )?,
                py_unicode_as_utf8_and_size: symbol(&library, b"PyUnicode_AsUTF8AndSize\0")?,
                py_bytes_from_string_and_size: symbol(&library, b"PyBytes_FromStringAndSize\0")?,
                py_bytes_as_string_and_size: symbol(&library, b"PyBytes_AsStringAndSize\0")?,
                py_capsule_new: symbol(&library, b"PyCapsule_New\0")?,
                py_capsule_get_pointer: symbol(&library, b"PyCapsule_GetPointer\0")?,
                py_cfunction_new_ex: symbol(&library, b"PyCFunction_NewEx\0")?,
                py_run_string_flags: symbol(&library, b"PyRun_StringFlags\0")?,
                py_err_occurred: symbol(&library, b"PyErr_Occurred\0")?,
                py_err_fetch: symbol(&library, b"PyErr_Fetch\0")?,
                py_err_normalize_exception: symbol(&library, b"PyErr_NormalizeException\0")?,
                py_err_clear: symbol(&library, b"PyErr_Clear\0")?,
                py_err_set_string: symbol(&library, b"PyErr_SetString\0")?,
                py_thread_get_thread_ident: symbol(&library, b"PyThread_get_thread_ident\0")?,
                py_thread_state_set_async_exc: symbol(&library, b"PyThreadState_SetAsyncExc\0")?,
                py_inc_ref: symbol(&library, b"Py_IncRef\0")?,
                py_dec_ref: symbol(&library, b"Py_DecRef\0")?,
                py_decode_locale: symbol(&library, b"Py_DecodeLocale\0")?,
                py_set_program_name: symbol(&library, b"Py_SetProgramName\0")?,
                py_set_python_home: symbol(&library, b"Py_SetPythonHome\0")?,
                initialized: false,
                program_name: std::ptr::null_mut(),
                python_home: std::ptr::null_mut(),
                library_path: path.to_path_buf(),
                _library: ManuallyDrop::new(library),
            })
        }
    }

    pub(crate) fn owner_capsule(
        &self,
        owner: std::sync::Arc<dyn PythonBufferOwner>,
    ) -> Result<*mut PyObject, PythonError> {
        let pointer = Box::into_raw(Box::new(owner)).cast::<c_void>();
        // SAFETY: the box remains owned by the capsule until its destructor
        // recovers the same pointer. A null name permits lookup with null.
        let capsule = unsafe {
            (self.py_capsule_new)(pointer, std::ptr::null(), Some(release_owner_capsule))
        };
        if capsule.is_null() {
            // SAFETY: capsule construction failed, so ownership never moved.
            unsafe {
                drop(Box::from_raw(
                    pointer.cast::<std::sync::Arc<dyn PythonBufferOwner>>(),
                ))
            };
            Err(unsafe { capsule_error(self) })
        } else {
            Ok(capsule)
        }
    }

    pub(crate) fn initialize(
        &mut self,
        installation: &PythonInstallation,
    ) -> Result<(), PythonError> {
        let requested = ProcessPythonEnvironment::capture(installation)?;
        if requested.library != resolve_environment_path(&self.library_path)? {
            return Err(PythonError::host(
                "PythonConfigurationError",
                "loaded CPython library differs from the selected environment",
            ));
        }
        let mut process_owner = PROCESS_INTERPRETER.lock().map_err(|_| {
            PythonError::host(
                "PythonInitializationError",
                "the process CPython identity lock was poisoned",
            )
        })?;
        // An already-initialized library must stay resident even if admission
        // fails. Never assign process ownership based on Py_IsInitialized alone.
        let already_initialized = unsafe { (self.py_is_initialized)() != 0 };
        self.initialized = already_initialized;
        if let Some(active) = process_owner.environment.as_ref() {
            if !active.same_installation(&requested) || !already_initialized {
                return Err(PythonError::host(
                    "PythonConfigurationError",
                    format!(
                        "this RunMat process already owns CPython {} at {}; use OutOfProcess mode to select {} at {}",
                        active.library.display(),
                        active.prefix.display(),
                        requested.library.display(),
                        requested.prefix.display()
                    ),
                ));
            }
            let active = active.clone();
            // Operations under the GIL can also retain process-owned wheel
            // bytes. Drop this lock before taking the GIL on a running lane.
            drop(process_owner);
            return self.with_gil(|| unsafe { self.verify_environment(&active) });
        }
        if already_initialized {
            return Err(PythonError::host(
                "PythonConfigurationError",
                "the initialized CPython environment has no verified RunMat owner; use OutOfProcess mode",
            ));
        }
        if requested.is_venv() {
            admit_venv_startup_environment()?;
        }
        // SAFETY: initialization occurs once on the interpreter lane before any
        // Python object exists. The decoded wide strings remain owned by this
        // process-resident table for the interpreter lifetime.
        unsafe {
            self.program_name = self.decode_path(&requested.launcher)?;
            if !requested.is_venv() {
                self.python_home = self.decode_path(&installation.home)?;
            }
            (self.py_set_program_name)(self.program_name);
            if !self.python_home.is_null() {
                (self.py_set_python_home)(self.python_home);
            }
            (self.py_initialize_ex)(0);
            if (self.py_is_initialized)() == 0 {
                return Err(PythonError::host(
                    "PythonInitializationError",
                    "CPython did not enter an initialized state",
                ));
            }
            self.initialized = true;
            let verified = self.verify_environment(&requested);
            // Initialization left this thread attached with the GIL. Relinquish
            // it on both branches before another lane can try to use CPython.
            let _ = (self.py_eval_save_thread)();
            verified?;
            // Publish this global callback entry point only once the process
            // owns its interpreter.
            let _ = CAPSULE_GET_POINTER.set(self.py_capsule_get_pointer);
            process_owner.environment = Some(requested);
        }
        Ok(())
    }

    /// Attach to a verified, initialized CPython process for one operation.
    pub(super) fn with_gil<T>(&self, operation: impl FnOnce() -> T) -> T {
        struct Gil<'a> {
            api: &'a CpythonApi,
            state: PyGilState,
        }
        impl Drop for Gil<'_> {
            fn drop(&mut self) {
                unsafe { (self.api.py_gil_state_release)(self.state) };
            }
        }
        let _gil = Gil {
            api: self,
            state: unsafe { (self.py_gil_state_ensure)() },
        };
        operation()
    }

    /// The caller holds the GIL. Inspect the live sys dictionary without
    /// importing packages, adding paths or creating workspace authority.
    unsafe fn verify_environment(
        &self,
        expected: &ProcessPythonEnvironment,
    ) -> Result<(), PythonError> {
        let path = |name: &CStr| -> Result<PathBuf, PythonError> {
            let value = unsafe { (self.py_sys_get_object)(name.as_ptr()) };
            if value.is_null() {
                return Err(PythonError::host(
                    "PythonConfigurationError",
                    format!(
                        "initialized CPython did not report sys.{}",
                        name.to_string_lossy()
                    ),
                ));
            }
            let observed = PathBuf::from(unsafe { unicode(self, value) }?);
            if !observed.is_absolute() {
                return Err(PythonError::host(
                    "PythonConfigurationError",
                    format!(
                        "initialized CPython sys.{} is not absolute",
                        name.to_string_lossy()
                    ),
                ));
            }
            Ok(observed)
        };
        let launcher = path(c"executable")?;
        let prefix = resolve_environment_path(&path(c"prefix")?)?;
        let base = resolve_environment_path(&path(c"base_prefix")?)?;
        if launcher != expected.launcher
            || prefix != expected.prefix
            || base != expected.base_prefix
        {
            return Err(PythonError::host(
                "PythonConfigurationError",
                format!(
                    "initialized CPython at {} (prefix {}, base {}) does not match the selected launcher {} (prefix {}, base {}); use OutOfProcess mode",
                    launcher.display(),
                    prefix.display(),
                    base.display(),
                    expected.launcher.display(),
                    expected.prefix.display(),
                    expected.base_prefix.display(),
                ),
            ));
        }
        Ok(())
    }

    unsafe fn decode_path(&self, path: &Path) -> Result<*mut c_void, PythonError> {
        let bytes = path.to_string_lossy();
        let c_path = CString::new(bytes.as_bytes()).map_err(|_| {
            PythonError::host(
                "PythonConfigurationError",
                format!("Python path contains a null byte: {}", path.display()),
            )
        })?;
        let mut size = 0usize;
        // SAFETY: c_path is NUL-terminated and Py_DecodeLocale writes only the
        // reported size value before returning an owned wide string.
        let decoded = unsafe { (self.py_decode_locale)(c_path.as_ptr(), &mut size) };
        if decoded.is_null() {
            Err(PythonError::host(
                "PythonConfigurationError",
                format!("could not decode Python path {}", path.display()),
            ))
        } else {
            Ok(decoded)
        }
    }
}

fn admit_venv_startup_environment() -> Result<(), PythonError> {
    // Legacy Stable ABI initialization does not have private configuration
    // storage or an isolated flag. Refuse conflicting process overrides; do
    // not mutate the process environment or claim equivalence to python -I.
    for name in [
        "PYTHONHOME",
        "PYTHONPATH",
        "PYTHONPLATLIBDIR",
        "PYTHONUSERBASE",
        "PYTHONEXECUTABLE",
        "__PYVENV_LAUNCHER__",
    ] {
        if std::env::var_os(name).is_some_and(|value| !value.is_empty()) {
            return Err(PythonError::host(
                "PythonConfigurationError",
                format!(
                    "the selected virtual environment conflicts with {name}; use OutOfProcess mode"
                ),
            ));
        }
    }
    Ok(())
}

unsafe extern "C" fn release_owner_capsule(capsule: *mut PyObject) {
    let Some(get_pointer) = CAPSULE_GET_POINTER.get().copied() else {
        return;
    };
    // SAFETY: this destructor is registered only for unnamed owner capsules.
    let pointer = unsafe { get_pointer(capsule, std::ptr::null()) };
    if !pointer.is_null() {
        // SAFETY: owner_capsule created exactly one box at this address.
        unsafe {
            drop(Box::from_raw(
                pointer.cast::<std::sync::Arc<dyn PythonBufferOwner>>(),
            ))
        };
    }
}

unsafe fn capsule_error(api: &CpythonApi) -> PythonError {
    if unsafe { (api.py_err_occurred)() }.is_null() {
        PythonError::host("PythonCapsuleError", "could not create Python buffer owner")
    } else {
        unsafe { (api.py_err_clear)() };
        PythonError::host(
            "PythonCapsuleError",
            "CPython rejected the RunMat buffer owner capsule",
        )
    }
}

// A loaded CPython library stays resident for the life of the process, even
// when admission refuses it before initialization. Loading runs the library's
// constructors on the loading thread: CPython 3.13's allocator registers a
// thread-specific destructor there. Unloading the library would leave that
// destructor pointing at unmapped code, and the lane thread would crash
// (SIGSEGV) when it exits. `_library` is therefore never dropped.

unsafe fn symbol<T: Copy>(library: &Library, name: &[u8]) -> Result<T, PythonError> {
    // SAFETY: the caller specifies the stable-ABI signature corresponding to
    // this exact symbol name and keeps the library resident.
    unsafe { library.get::<T>(name) }
        .map(|symbol| *symbol)
        .map_err(|error| {
            PythonError::host(
                "PythonLibraryError",
                format!(
                    "CPython library does not export {}: {error}",
                    String::from_utf8_lossy(&name[..name.len().saturating_sub(1)])
                ),
            )
        })
}

fn open_library(path: &Path) -> Result<Library, PythonError> {
    #[cfg(unix)]
    {
        // SAFETY: the path was produced by the selected interpreter. Global
        // visibility is required by native extension modules that resolve the
        // CPython ABI from the embedding process.
        let library = unsafe {
            libloading::os::unix::Library::open(
                Some(path),
                libc_flags::RTLD_NOW | libc_flags::RTLD_GLOBAL,
            )
        }
        .map(Library::from);
        library.map_err(|error| library_error(path, error))
    }
    #[cfg(not(unix))]
    {
        // SAFETY: the selected interpreter reported this exact library path.
        unsafe { Library::new(path) }.map_err(|error| library_error(path, error))
    }
}

fn library_error(path: &Path, error: libloading::Error) -> PythonError {
    PythonError::host(
        "PythonLibraryError",
        format!("could not load {}: {error}", path.display()),
    )
}

#[cfg(unix)]
mod libc_flags {
    pub const RTLD_NOW: i32 = 0x2;
    #[cfg(target_os = "macos")]
    pub const RTLD_GLOBAL: i32 = 0x8;
    #[cfg(not(target_os = "macos"))]
    pub const RTLD_GLOBAL: i32 = 0x100;
}

#[cfg(all(test, unix))]
#[path = "api/venv_tests.rs"]
mod venv_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{discover_python, PythonDiscoveryRequest};

    #[test]
    fn selected_interpreter_exports_the_required_stable_abi() {
        let Ok(installation) = discover_python(&PythonDiscoveryRequest::default()) else {
            return;
        };
        let api = CpythonApi::load(&installation.library).expect("load CPython stable ABI");
        // SAFETY: querying initialization state has no precondition.
        assert!(matches!(unsafe { (api.py_is_initialized)() }, 0 | 1));
    }
}
