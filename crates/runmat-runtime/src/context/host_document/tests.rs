use super::*;

#[test]
fn document_wire_preserves_typed_location_and_rejects_zero_positions() {
    for selection in [HostTextSelection::Caret, HostTextSelection::Select] {
        let request = HostDocumentRequest::Navigate {
            path: PathBuf::from("/sample.m"),
            location: HostTextLocation {
                line: NonZeroUsize::new(3).unwrap(),
                column: NonZeroUsize::new(7).unwrap(),
                selection,
            },
        };
        let wire = serde_json::to_value(&request).unwrap();
        assert_eq!(
            serde_json::from_value::<HostDocumentRequest>(wire.clone()).unwrap(),
            request
        );
        let mut invalid = wire;
        invalid["location"]["line"] = serde_json::json!(0);
        assert!(serde_json::from_value::<HostDocumentRequest>(invalid).is_err());
    }
}
