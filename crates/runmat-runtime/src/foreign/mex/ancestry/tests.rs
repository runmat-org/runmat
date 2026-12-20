use super::*;

#[test]
fn exactly_sixty_four_callback_ancestors_are_admitted() {
    let mut depth = MexCallbackAncestry::ROOT;
    for expected in 1..=MAX_CALLBACK_DEPTH {
        depth = depth.child().expect("ancestor within limit");
        assert_eq!(depth.wire(), expected);
        assert_eq!(MexCallbackAncestry::from_wire(expected), Some(depth));
    }
    assert!(depth.child().is_none());
    assert!(MexCallbackAncestry::from_wire(MAX_CALLBACK_DEPTH + 1).is_none());
}
