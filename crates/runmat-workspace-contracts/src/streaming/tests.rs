use super::*;

fn scope() -> WorkspaceTransferScope {
    WorkspaceTransferScope {
        root: "/design".into(),
        excluded_subtrees: vec![".git".into(), "scratch".into()],
    }
}

fn start() -> WorkspacePublicationStart {
    WorkspacePublicationStart {
        id: WorkspacePublicationId([3; 16]),
        selection: scope(),
        expected_revision: WorkspaceRevision([19; 32]),
    }
}

fn identity(bytes: &[u8]) -> WorkspaceContentIdentity {
    WorkspaceContentIdentity {
        size: bytes.len() as u64,
        sha256: WorkspaceContentDigest(Sha256::digest(bytes).into()),
    }
}

fn manifest_entry(path: &str) -> WorkspaceManifestEntry {
    WorkspaceManifestEntry {
        path: path.into(),
        version: "immutable-version-1".into(),
        content: identity(b""),
        readonly: false,
    }
}

#[test]
fn manifest_checks_order_scope_revision_and_cursor_before_accepting_a_page() {
    let mut traversal = WorkspaceManifestTraversal::new(scope()).unwrap();
    let revision = WorkspaceRevision([7; 32]);
    let next = WorkspaceManifestCursor {
        revision,
        token: "first-page-end".into(),
    };
    let first = WorkspaceManifestPage {
        revision,
        entries: vec![manifest_entry("a/main.m")],
        next: Some(next.clone()),
    };
    traversal.accept(&first).unwrap();
    assert_eq!(traversal.completed_revision(), None);
    assert_eq!(traversal.request().unwrap().cursor.as_ref(), Some(&next));
    let second = WorkspaceManifestPage {
        revision,
        entries: vec![manifest_entry("β.m")],
        next: None,
    };
    let mut wrong = second.clone();
    wrong.revision = WorkspaceRevision([8; 32]);
    assert_eq!(
        traversal.accept(&wrong),
        Err(WorkspaceTransferError::Identity)
    );
    wrong = second.clone();
    wrong.entries[0].path = "scratch/inside.m".into();
    assert_eq!(traversal.accept(&wrong), Err(WorkspaceTransferError::Path));
    wrong.entries[0].path = "a/main.m".into();
    assert_eq!(traversal.accept(&wrong), Err(WorkspaceTransferError::Order));
    wrong = second.clone();
    wrong.next = Some(next);
    assert_eq!(traversal.accept(&wrong), Err(WorkspaceTransferError::Order));
    traversal.accept(&second).unwrap();
    assert_eq!(traversal.completed_revision(), Some(revision));
    assert!(traversal.request().is_none());
}

#[test]
fn content_hash_verifies_empty_or_incremental_bytes_and_rejects_substitution() {
    WorkspaceContentVerifier::new(identity(b""))
        .verify()
        .unwrap();
    let expected = identity(b"abcdef");
    let mut stream = WorkspaceContentVerifier::new(expected);
    stream.update(b"ab").unwrap();
    assert_eq!(stream.update(b"cdefg"), Err(WorkspaceTransferError::Size));
    stream.update(b"cdef").unwrap();
    stream.verify().unwrap();
    let mut truncated = WorkspaceContentVerifier::new(expected);
    truncated.update(b"abc").unwrap();
    assert_eq!(truncated.verify(), Err(WorkspaceTransferError::Size));
    let mut substituted = WorkspaceContentVerifier::new(expected);
    substituted.update(b"abcdeg").unwrap();
    assert_eq!(substituted.verify(), Err(WorkspaceTransferError::Digest));
}

#[test]
fn staged_publication_identity_is_exact_and_independent_of_page_boundaries() {
    let start = start();
    let mut nested = start.clone();
    nested.selection.excluded_subtrees = vec!["scratch/cache".into()];
    let mut nested_transcript = WorkspacePublicationTranscript::new(&nested).unwrap();
    let mut rename = WorkspacePublicationAppend {
        id: nested.id,
        start: 0,
        edits: vec![StagedWorkspaceEdit::Rename {
            from: "in.m".into(),
            to: "scratch".into(),
        }],
    };
    assert_eq!(
        nested_transcript.append(&rename),
        Err(WorkspaceTransferError::Path)
    );
    rename.edits = vec![StagedWorkspaceEdit::Rename {
        from: "in.m".into(),
        to: "scratch2".into(),
    }];
    assert_eq!(nested_transcript.append(&rename).unwrap().next, 1);
    let first = WorkspacePublicationAppend {
        id: start.id,
        start: 0,
        edits: vec![
            StagedWorkspaceEdit::Write {
                path: "les modèles/a.m".into(),
                upload: StagedWorkspaceContent {
                    stage_id: "stg/one".into(),
                    content: WorkspaceContentIdentity {
                        size: 1029,
                        sha256: WorkspaceContentDigest([7; 32]),
                    },
                },
            },
            StagedWorkspaceEdit::Remove {
                path: "old.m".into(),
            },
        ],
    };
    let second = WorkspacePublicationAppend {
        id: start.id,
        start: 2,
        edits: vec![StagedWorkspaceEdit::Rename {
            from: "in.m".into(),
            to: "out.m".into(),
        }],
    };
    let mut split = WorkspacePublicationTranscript::new(&start).unwrap();
    assert_eq!(split.append(&second), Err(WorkspaceTransferError::Order));
    assert_eq!(
        split.append(&first),
        Ok(WorkspacePublicationAppendAck { next: 2 })
    );
    assert_eq!(split.append(&first), Err(WorkspaceTransferError::Order));
    assert_eq!(
        split.append(&second),
        Ok(WorkspacePublicationAppendAck { next: 3 })
    );
    let mut merged = WorkspacePublicationTranscript::new(&start).unwrap();
    let mut edits = first.edits.clone();
    edits.extend(second.edits);
    merged
        .append(&WorkspacePublicationAppend {
            id: start.id,
            start: 0,
            edits,
        })
        .unwrap();
    let finish = split.finish();
    assert_eq!(finish, merged.finish());
    assert_eq!(
        hex(&finish.fingerprint.0),
        "a85189605a63ed4d845d0f715e0a216ff68c9296d7948684f2f5c67ec0e49fef"
    );
    let first_digest = first.page_digest().unwrap();
    assert_eq!(
        hex(&first_digest.0),
        "15b96524a43380f5366ccb4af3b2ed1a28c6b43d9369d60ebfb3382f6e023c40"
    );
    assert_eq!(
        first.admit(0, None),
        Ok(WorkspacePublicationPageAdmission::Append {
            acknowledgement: WorkspacePublicationAppendAck { next: 2 },
            page_digest: first_digest,
        })
    );
    assert_eq!(
        first.admit(3, Some(first_digest)),
        Ok(WorkspacePublicationPageAdmission::Replay(
            WorkspacePublicationAppendAck { next: 2 }
        ))
    );
    let mut altered = first;
    altered.edits[1] = StagedWorkspaceEdit::Remove {
        path: "scratch/ignored.m".into(),
    };
    assert_ne!(altered.page_digest().unwrap(), first_digest);
    assert_eq!(
        altered.admit(3, Some(first_digest)),
        Err(WorkspaceTransferError::Identity)
    );
    let mut submitted = WorkspacePublicationTranscript::new(&start).unwrap();
    assert_eq!(
        submitted.append(&altered),
        Err(WorkspaceTransferError::Path)
    );
    assert_eq!(submitted.finish().edit_count, 0);
}

#[test]
fn control_frames_allow_unbounded_transcripts_not_unbounded_messages() {
    let start = start();
    let mut transcript = WorkspacePublicationTranscript::new(&start).unwrap();
    let mut offset = 0;
    for _ in 0..40 {
        let page = WorkspacePublicationAppend {
            id: start.id,
            start: offset,
            edits: (offset..offset + MAX_WORKSPACE_PAGE_ENTRIES as u64)
                .map(|n| StagedWorkspaceEdit::Remove {
                    path: format!("file-{n}.m"),
                })
                .collect(),
        };
        let encoded = wire::encode(&page).unwrap();
        let decoded = wire::decode::<WorkspacePublicationAppend>(&encoded).unwrap();
        assert_eq!(decoded, page);
        offset = transcript.append(&decoded).unwrap().next;
    }
    assert_eq!(transcript.finish().edit_count, 10_240);
    let mut trailing = wire::encode(&start).unwrap();
    trailing.push(0);
    assert!(wire::decode::<WorkspacePublicationStart>(&trailing).is_err());
    let over_limit = vec![0; MAX_WORKSPACE_CONTROL_BYTES + 1];
    assert!(wire::encode(&serde_bytes::Bytes::new(&over_limit)).is_err());
    assert!(wire::decode::<WorkspacePublicationAppend>(&over_limit).is_err());
    for path in ["/a", "../a", "a//b", "x/%2E%2E/y", "c:/a", "a\\b"] {
        assert_eq!(
            validate_relative_path(path),
            Err(WorkspaceTransferError::Path)
        );
    }
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut value = String::new();
    for byte in bytes {
        write!(value, "{byte:02x}").unwrap();
    }
    value
}
