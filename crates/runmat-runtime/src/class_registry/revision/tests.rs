use super::ClassRegistryRevision;

#[test]
fn selected_and_current_revisions_cannot_collide_at_the_same_serial() {
    assert_ne!(
        ClassRegistryRevision::Current(1),
        ClassRegistryRevision::Selected(1)
    );
}
