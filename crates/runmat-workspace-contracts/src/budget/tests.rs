use super::*;
use std::path::PathBuf;

const MIB: u64 = 1024 * 1024;

#[test]
fn budget_is_admitted_memory_plus_scratch() {
    let budget = WorkspaceBudget::admitted(512 * MIB, 64 * MIB).unwrap();
    assert_eq!(budget.max_bytes(), 576 * MIB);
    assert_eq!(
        budget.max_entries(),
        576 * MIB / WORKSPACE_ENTRY_RESIDENT_BYTES
    );
    assert!(budget.max_entries() > 10_000);
}

#[test]
fn budget_is_lowered_to_the_platform_ceiling() {
    let budget = WorkspaceBudget::admitted(u64::MAX, u64::MAX).unwrap();
    assert_eq!(budget.max_bytes(), platform_ceiling_bytes());
}

#[test]
fn a_run_without_resources_has_no_budget() {
    assert_eq!(
        WorkspaceBudget::admitted(0, 0),
        Err(WorkspaceBudgetError::Empty)
    );
    assert_eq!(
        WorkspaceBudget::admitted(WORKSPACE_ENTRY_RESIDENT_BYTES - 1, 0),
        Err(WorkspaceBudgetError::Empty)
    );
}

#[test]
fn exceeding_the_budget_names_it_and_how_to_raise_it() {
    let budget = WorkspaceBudget::admitted(96 * MIB, 0).unwrap();
    let error = budget.check(96 * MIB + 1, 1).unwrap_err();
    let message = error.to_string();
    assert!(
        message.contains(&format!("{} bytes", 96 * MIB + 1)),
        "{message}"
    );
    assert!(
        message.contains(&format!("budget is {} bytes", 96 * MIB)),
        "{message}"
    );
    assert!(
        message.contains("Request more memory or scratch for the run"),
        "{message}"
    );
    let io = error.into_io();
    assert_eq!(budget_exceeded(&io), Some(&error));
}

#[test]
fn publication_just_under_and_just_over_the_budget() {
    let budget = WorkspaceBudget::admitted(4 * WORKSPACE_ENTRY_RESIDENT_BYTES, 0).unwrap();
    let write = |len: u64| WorkspaceEdit::Write {
        path: PathBuf::from("a.bin"),
        bytes: vec![0; len as usize],
    };
    budget.check_edits(&[write(budget.max_bytes())]).unwrap();
    budget
        .check_edits(&[write(budget.max_bytes() + 1)])
        .unwrap_err();
    let entries = budget.max_entries();
    let removes = |count: u64| {
        (0..count)
            .map(|index| WorkspaceEdit::Remove {
                path: PathBuf::from(format!("{index}.bin")),
            })
            .collect::<Vec<_>>()
    };
    budget.check_edits(&removes(entries)).unwrap();
    budget.check_edits(&removes(entries + 1)).unwrap_err();
}

#[test]
fn wire_budget_round_trips_and_refuses_empty() {
    let budget = WorkspaceBudget::admitted(8 * MIB, 0).unwrap();
    let json = serde_json::to_string(&budget).unwrap();
    assert_eq!(
        serde_json::from_str::<WorkspaceBudget>(&json).unwrap(),
        budget
    );
    assert!(serde_json::from_str::<WorkspaceBudget>(r#"{"max_bytes":0,"max_entries":0}"#).is_err());
}
