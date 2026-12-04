use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use runmat_native_ffi::{
    LoadedLibrary, NativeLibraryMetadata, NativePointer, NativePointerResource, NativeType,
};

#[derive(Clone)]
pub(super) struct LibraryEntry {
    pub library: Rc<LoadedLibrary>,
    pub metadata: Rc<NativeLibraryMetadata>,
    pub artifact_identity: String,
    pub project_owned: bool,
}

impl std::fmt::Debug for LibraryEntry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LibraryEntry")
            .field("metadata", &self.metadata)
            .field("artifact_identity", &self.artifact_identity)
            .finish_non_exhaustive()
    }
}

#[derive(Clone)]
pub(super) enum PointerEntry {
    CallerOwned {
        pointer: Rc<NativePointerResource>,
        metadata: Rc<NativeLibraryMetadata>,
        type_name: String,
        library: Option<Rc<LoadedLibrary>>,
    },
    Opaque {
        pointer: Rc<NativePointer>,
        view: Rc<RefCell<Option<OpaquePointerView>>>,
        library: Rc<LoadedLibrary>,
        metadata: Rc<NativeLibraryMetadata>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct OpaquePointerView {
    pub type_name: String,
    pub pointee: NativeType,
    pub shape: Vec<usize>,
}

impl std::fmt::Debug for PointerEntry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CallerOwned {
                pointer,
                type_name,
                library,
                ..
            } => formatter
                .debug_struct("CallerOwned")
                .field("pointer", pointer)
                .field("type_name", type_name)
                .field(
                    "library_references",
                    &library.as_ref().map(Rc::strong_count),
                )
                .finish(),
            Self::Opaque {
                pointer,
                library,
                metadata,
                ..
            } => formatter
                .debug_struct("Opaque")
                .field("pointer", pointer)
                .field("library_references", &Rc::strong_count(library))
                .field("target_triple", &metadata.target_triple)
                .finish(),
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct NativeFfiSessionState {
    pub libraries: BTreeMap<String, LibraryEntry>,
    pub pointers: BTreeMap<u64, PointerEntry>,
}

impl NativeFfiSessionState {
    /// unloadlibrary unloads the library from memory (MATLAB unloadlibrary).
    /// Once no other alias holds the same loaded library, pointers made from
    /// it stop holding it: an opaque pointer the library returned becomes
    /// invalid, and a caller-owned structure keeps its own memory and type
    /// metadata. The library is released when the removed entry drops.
    pub fn unload_library(&mut self, alias: &str) -> Option<LibraryEntry> {
        let entry = self.libraries.remove(alias)?;
        let still_loaded = self
            .libraries
            .values()
            .any(|other| Rc::ptr_eq(&other.library, &entry.library));
        if !still_loaded {
            release_library_pointers(
                &mut self.pointers,
                &entry.library,
                |pointer| match pointer {
                    PointerEntry::CallerOwned { library, .. } => {
                        PointerLibrary::Detachable(library)
                    }
                    PointerEntry::Opaque { library, .. } => PointerLibrary::Required(library),
                },
            );
        }
        Some(entry)
    }
}

/// How a pointer refers to the library that made it.
pub(super) enum PointerLibrary<'a, L> {
    /// The pointer's memory is RunMat's; the library only typed it.
    Detachable(&'a mut Option<Rc<L>>),
    /// The pointer addresses memory the library owns.
    Required(&'a Rc<L>),
}

/// Drop every reference the pointers hold to `unloaded`, so that the
/// caller's entry is the last owner of the library.
pub(super) fn release_library_pointers<P, L>(
    pointers: &mut BTreeMap<u64, P>,
    unloaded: &Rc<L>,
    library_of: impl Fn(&mut P) -> PointerLibrary<'_, L>,
) {
    pointers.retain(|_, pointer| match library_of(pointer) {
        PointerLibrary::Detachable(library) => {
            if library
                .as_ref()
                .is_some_and(|library| Rc::ptr_eq(library, unloaded))
            {
                *library = None;
            }
            true
        }
        PointerLibrary::Required(library) => !Rc::ptr_eq(library, unloaded),
    });
}

#[cfg(test)]
mod unload_tests {
    use super::*;

    enum TestPointer {
        Owned(Option<Rc<&'static str>>),
        Returned(Rc<&'static str>),
    }

    fn library_of(pointer: &mut TestPointer) -> PointerLibrary<'_, &'static str> {
        match pointer {
            TestPointer::Owned(library) => PointerLibrary::Detachable(library),
            TestPointer::Returned(library) => PointerLibrary::Required(library),
        }
    }

    #[test]
    fn unloading_leaves_the_entry_as_the_last_owner_of_its_library() {
        let unloaded = Rc::new("unloaded");
        let other = Rc::new("other");
        let mut pointers = BTreeMap::from([
            (1, TestPointer::Owned(Some(Rc::clone(&unloaded)))),
            (2, TestPointer::Returned(Rc::clone(&unloaded))),
            (3, TestPointer::Returned(Rc::clone(&other))),
            (4, TestPointer::Owned(Some(Rc::clone(&other)))),
            (5, TestPointer::Owned(None)),
        ]);
        release_library_pointers(&mut pointers, &unloaded, library_of);
        assert_eq!(
            Rc::strong_count(&unloaded),
            1,
            "no pointer keeps the unloaded library mapped"
        );
        assert_eq!(Rc::strong_count(&other), 3, "another library is untouched");
        assert!(
            matches!(pointers.get(&1), Some(TestPointer::Owned(None))),
            "a caller-owned structure stays valid without the library"
        );
        assert!(
            !pointers.contains_key(&2),
            "a pointer the library returned is invalid after unload"
        );
        assert_eq!(pointers.len(), 4);
    }
}
