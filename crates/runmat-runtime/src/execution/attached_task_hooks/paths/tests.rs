use super::*;
use runmat_value::{CellArray, CharArray, StringArray};

#[test]
fn task_hook_inputs_keep_text_paths_and_reject_invalid_collections() {
    let startup = Value::CharArray(CharArray::new_row("workers/taskStartup.m"));
    let finish = Value::StringArray(
        StringArray::new(vec!["workers/taskFinish.m".into()], vec![1, 1]).unwrap(),
    );
    let expected = [
        PathBuf::from("workers/taskStartup.m"),
        PathBuf::from("workers/taskFinish.m"),
    ];
    let row = Value::Cell(CellArray::new(vec![startup.clone(), finish.clone()], 1, 2).unwrap());
    let column = Value::StringArray(
        StringArray::new(
            vec![
                "workers/taskStartup.m".into(),
                "workers/taskFinish.m".into(),
            ],
            vec![2, 1],
        )
        .unwrap(),
    );
    let project = |value: &Value| paths(value, AttachmentCaller::Batch, || Ok(()));
    assert_eq!(project(&row).unwrap(), expected);
    assert_eq!(project(&column).unwrap(), expected);
    assert_eq!(project(&startup).unwrap(), expected[..1]);
    let empty = Value::Cell(CellArray::new(vec![], 0, 0).unwrap());
    assert!(paths(&empty, AttachmentCaller::Batch, || panic!(
        "empty attachments must not require allocation"
    ))
    .unwrap()
    .is_empty());
    let denied = paths(&row, AttachmentCaller::Batch, || {
        Err(AttachmentCaller::Batch.invalid())
    });
    assert_eq!(
        denied.unwrap_err().identifier(),
        Some("RunMat:batch:InvalidAttachedFiles")
    );

    let count = MAX_GRAPH_ATTACHMENT_PATHS + 1;
    let too_many = Value::Cell(CellArray::new(vec![startup; count], 1, count).unwrap());
    let malformed =
        Value::CharArray(CharArray::from_code_units(vec![0xd800.into()], 1, 1).unwrap());
    for value in [
        too_many,
        malformed,
        Value::Num(42.),
        Value::string("bad\0path"),
        Value::string(""),
    ] {
        assert_eq!(
            project(&value).unwrap_err().identifier(),
            Some("RunMat:batch:InvalidAttachedFiles")
        );
    }
}
