use super::*;

#[test]
fn default_query_and_restore_do_not_touch_cpu_stream() {
    let cpu_before = crate::builtins::common::random::snapshot().expect("CPU snapshot");
    gpu::replace(GpuRandomSnapshot::default()).expect("GPU reset");
    let original = futures::executor::block_on(gpurng_builtin(
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("GPU query");
    gpu::reserve(7, NAME).expect("advance GPU stream");
    futures::executor::block_on(gpurng_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![original]),
    ))
    .expect("GPU restore");
    assert_eq!(gpu::snapshot().expect("restored").position, 0);
    let cpu_after = crate::builtins::common::random::snapshot().expect("CPU after");
    assert_eq!(cpu_after.state, cpu_before.state);
    assert_eq!(cpu_after.seed, cpu_before.seed);
    assert_eq!(cpu_after.algorithm(), cpu_before.algorithm());
}

#[test]
fn unsupported_generator_does_not_mutate_the_gpu_child() {
    gpu::replace(GpuRandomSnapshot::default()).expect("GPU reset");
    let before = gpu::snapshot().expect("GPU snapshot");
    let error = futures::executor::block_on(gpurng_builtin(
        crate::builtins::common::test_support::builtin_arguments(vec![Value::from("philox")]),
    ))
    .expect_err("unsupported generator must be rejected");
    assert_eq!(
        error.identifier(),
        Some("RunMat:gpurng:GeneratorUnsupported")
    );
    assert_eq!(gpu::snapshot().expect("GPU unchanged"), before);
}
