use std::rc::Rc;

use super::*;
use crate::execution::RuntimeExecutionService;

fn generate_uniform(len: usize, label: &str) -> BuiltinResult<Vec<f64>> {
    let mut turn = try_acquire_turn(None, label)?;
    super::generate_uniform(&mut turn, len, label)
}

fn context() -> crate::context::RuntimeContext {
    crate::context::RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
}

#[test]
fn caller_owned_offsets_keep_integer_and_permutation_word_order() {
    for span in [1, 10, 1_u128 << 64] {
        let expected_context = context();
        let actual_context = context();
        let mut expected_turn = try_acquire_turn(Some(&expected_context), "randi").unwrap();
        let expected = generate_integer_offsets(&mut expected_turn, span, 31, "randi").unwrap();
        let mut actual_turn = try_acquire_turn(Some(&actual_context), "randi").unwrap();
        let mut actual = [0_u64; 31];
        fill_integer_offsets(&mut actual_turn, span, &mut actual, "randi").unwrap();
        assert_eq!(actual.as_slice(), expected.as_slice());
    }
    let expected_context = context();
    let actual_context = context();
    let mut expected_turn = try_acquire_turn(Some(&expected_context), "randperm").unwrap();
    let expected = generate_permutation_offsets(&mut expected_turn, 37, 19).unwrap();
    let mut actual_turn = try_acquire_turn(Some(&actual_context), "randperm").unwrap();
    let mut actual = [0_u64; 19];
    fill_permutation_offsets(&mut actual_turn, 37, &mut actual).unwrap();
    let expected: Vec<_> = expected.into_iter().map(|offset| offset as u64).collect();
    assert_eq!(actual.as_slice(), expected.as_slice());
}

fn iteration_values(
    context: &crate::context::RuntimeContext,
    streams: &[runmat_execution::ParallelRandomStream],
) -> Vec<Vec<f64>> {
    streams
        .iter()
        .map(|stream| {
            let _scope = context.enter();
            let _stream = enter_parallel_random_stream(context, stream.clone()).unwrap();
            generate_uniform(3, "test").unwrap()
        })
        .collect()
}

#[test]
fn session_streams_are_isolated_and_parallel_substreams_ignore_execution_order() {
    let first = context();
    let second = context();
    {
        let _scope = first.enter();
        set_seed(41).unwrap();
    }
    {
        let _scope = second.enter();
        set_seed(41).unwrap();
    }
    let first_streams = reserve_parallel_random_streams(&first, 4).unwrap();
    let second_streams = reserve_parallel_random_streams(&second, 4).unwrap();
    assert_eq!(first_streams, second_streams);
    assert!(first_streams.iter().all(|stream| matches!(
        stream,
        runmat_execution::ParallelRandomStream::Mt19937InitialSeedV1 { .. }
    )));

    let in_order = iteration_values(&first, &first_streams);
    let mut reverse_streams = second_streams.clone();
    reverse_streams.reverse();
    let mut reversed = iteration_values(&second, &reverse_streams);
    reversed.reverse();
    assert_eq!(in_order, reversed);

    let first_parent = {
        let _scope = first.enter();
        generate_uniform(2, "test").unwrap()
    };
    let second_parent = {
        let _scope = second.enter();
        generate_uniform(2, "test").unwrap()
    };
    assert_eq!(first_parent, second_parent);
}

#[test]
fn versioned_lcg_parallel_replay_preserves_old_word_conversion() {
    let context = context();
    let parent = with_rng_state_in(Some(&context), "test", |rng| rng.snapshot()).unwrap();
    let stream = runmat_execution::ParallelRandomStream::RunMatLcgV1 { state: 41 };
    {
        let _context = context.enter();
        let _scope = enter_parallel_random_stream(&context, stream).unwrap();
        let mut word_state = 41_u64;
        let expected = (next_lcg_word(&mut word_state) >> RNG_SHIFT) as f64 * RNG_SCALE;
        assert_eq!(generate_uniform(1, "test").unwrap(), vec![expected]);
    }
    assert_eq!(
        with_rng_state_in(Some(&context), "test", |rng| rng.snapshot()).unwrap(),
        parent
    );
}

#[test]
fn new_lcg_parallel_range_replays_the_existing_iteration_states() {
    let compact_context = context();
    let vector_context = context();
    let compact_guard = enter_parallel_random_stream(
        &compact_context,
        runmat_execution::ParallelRandomStream::RunMatLcgV1 { state: 41 },
    )
    .unwrap();
    let vector_guard = enter_parallel_random_stream(
        &vector_context,
        runmat_execution::ParallelRandomStream::RunMatLcgV1 { state: 41 },
    )
    .unwrap();
    let compact = futures::executor::block_on(reserve_parallel_randomness_context_async(
        &compact_context,
        5,
    ))
    .unwrap();
    let vector = reserve_parallel_random_streams(&vector_context, 5).unwrap();
    assert!(matches!(
        &compact,
        runmat_execution::ParallelRandomnessContext::RunMatLcgStateRangeV1 { .. }
    ));
    for (index, expected) in vector.into_iter().enumerate() {
        assert_eq!(compact.deterministic_stream(index), Some(expected));
    }
    assert_eq!(
        with_rng_state_in(Some(&compact_context), "test", |rng| rng.snapshot()).unwrap(),
        with_rng_state_in(Some(&vector_context), "test", |rng| rng.snapshot()).unwrap()
    );
    drop((compact_guard, vector_guard));
}

#[test]
fn scoped_parallel_draws_never_replace_coordinator_state() {
    let coordinator = context();
    let streams = reserve_parallel_random_streams(&coordinator, 1).unwrap();
    let parent_after_reservation =
        with_rng_state_in(Some(&coordinator), "test", |rng| rng.snapshot()).unwrap();
    let task = coordinator.clone().with_parallel_random_scope().unwrap();
    {
        let _scope = task.enter();
        let _stream = enter_parallel_random_stream(&task, streams[0].clone()).unwrap();
        let first = generate_uniform(3, "test").unwrap();
        assert_eq!(first.len(), 3);
        assert_eq!(
            with_rng_state_in(Some(&coordinator), "test", |rng| rng.snapshot()).unwrap(),
            parent_after_reservation
        );
    }
    assert_eq!(
        with_rng_state_in(Some(&coordinator), "test", |rng| rng.snapshot()).unwrap(),
        parent_after_reservation
    );
}
