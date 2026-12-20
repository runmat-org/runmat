use super::*;

enum TestPointer {
    Owned(Option<Rc<u8>>),
    Returned(Rc<u8>),
}

fn library_of(pointer: &mut TestPointer) -> PointerLibrary<'_, u8> {
    match pointer {
        TestPointer::Owned(library) => PointerLibrary::Detachable(library),
        TestPointer::Returned(library) => PointerLibrary::Required(library),
    }
}

#[test]
fn unloading_leaves_the_entry_as_the_last_owner_of_its_library() {
    let unloaded = Rc::new(1);
    let other = Rc::new(2);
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
