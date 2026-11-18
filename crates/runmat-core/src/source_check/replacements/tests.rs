use super::*;
use runmat_filesystem::{MemoryFsProvider, SelectedFsProvider};
use runmat_runtime::context::AnalyzerReplacement;
use std::{ops::Range, sync::Arc};

#[test]
fn source_edits_check_original_bytes_and_commit_as_one_file() {
    let path = PathBuf::from("/study/values.m");
    let original = "x = 'é', y = 2\n";
    let memory = MemoryFsProvider::new();
    memory
        .write_project_path(&path, original.as_bytes())
        .unwrap();
    let provider = SelectedFsProvider::new(Arc::new(memory.clone()), true, true).unwrap();
    let comma = original.find(',').unwrap();
    let end = original.find('\n').unwrap();
    let start_of_utf8 = original.find('é').unwrap();
    let request = |ranges: Vec<Range<usize>>| AnalyzerSourceEdits {
        path: path.clone(),
        source_revision: Digest::sha256(original),
        edits: ranges
            .into_iter()
            .map(|range| AnalyzerReplacement {
                range,
                text: ";".into(),
            })
            .collect(),
    };
    futures::executor::block_on(async {
        let overlap = request(vec![comma..comma + 1, comma..comma]);
        let mid_character = request(vec![start_of_utf8 + 1..start_of_utf8 + 1]);
        for invalid in [overlap, mid_character] {
            assert!(apply_on(&provider, path.clone(), invalid, || Ok(()))
                .await
                .is_err());
            assert_eq!(
                memory.read_project_path(&path).unwrap(),
                original.as_bytes()
            );
        }
        let edits = || request(vec![end..end, comma..comma + 1]);
        apply_on(&provider, path.clone(), edits(), || Ok(()))
            .await
            .unwrap();
        assert_eq!(
            memory.read_project_path(&path).unwrap(),
            "x = 'é'; y = 2;\n".as_bytes()
        );
        memory.write_project_path(&path, b"x = 'later';\n").unwrap();
        assert!(apply_on(&provider, path.clone(), edits(), || Ok(()))
            .await
            .is_err());
        assert_eq!(memory.read_project_path(&path).unwrap(), b"x = 'later';\n");
    });
}
