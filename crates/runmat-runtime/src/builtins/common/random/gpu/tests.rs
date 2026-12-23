use super::*;

#[test]
fn gpu_child_snapshot_restores_exact_next_range_without_host_stream() {
    let mut stream = GpuRandomStream::new();
    let default = stream.snapshot();
    assert_eq!(default.algorithm, GpuRandomAlgorithm::Threefry4x64_20);
    assert_eq!(default.seed, 0);
    assert_eq!(default.position, 0);
    assert_eq!(default.normal_transform, GpuNormalTransform::BoxMuller);

    let first = stream.reserve(3).expect("first range");
    assert_eq!(first.first, 0);
    assert_eq!(first.count, 3);
    let saved = stream.snapshot();
    let second = stream.reserve(2).expect("second range");
    assert_eq!(second.first, 3);
    assert_eq!(second.count, 2);
    stream.replace(saved);
    let repeated = stream.reserve(2).expect("restored range");
    assert_eq!(second, repeated);
    assert_eq!(second.word(0, 0), repeated.word(0, 0));
    assert_eq!(stream.snapshot().position, 5);
}

#[test]
fn attempted_child_range_only_commits_after_effect_or_unproven_execution() {
    let original = GpuRandomSnapshot::default();
    replace(original).expect("reset test child stream");
    let first =
        with_reserved_attempt(4, "rand", |range| (Ok(range), false)).expect("pre-effect attempt");
    assert_eq!(first.first, 0);
    assert_eq!(snapshot().expect("unchanged stream").position, 0);
    let second = with_reserved_attempt::<()>(4, "rand", |range| {
        assert_eq!(range, first);
        (
            Err(build_runtime_error("unproven provider execution").build()),
            true,
        )
    });
    assert!(second.is_err());
    assert_eq!(snapshot().expect("committed stream").position, 4);
    replace(original).expect("restore test child stream");
}
