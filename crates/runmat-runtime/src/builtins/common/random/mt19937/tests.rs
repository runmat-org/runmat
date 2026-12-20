use super::*;

#[test]
fn published_single_seed_words_and_53_bit_conversion() {
    let mut engine = Mt19937::seed(5489);
    for expected in [
        3_499_211_612,
        581_869_302,
        3_890_346_734,
        3_586_334_585,
        545_404_204,
        4_161_255_391,
    ] {
        assert_eq!(engine.next_u32(), expected);
    }
    let mut real = Mt19937::seed(5489);
    assert_eq!(
        real.next_f64().to_bits(),
        0.814_723_686_393_178_9_f64.to_bits()
    );
    assert_eq!(real.snapshot().index(), 2);
    assert_eq!(real.next_u32(), 3_890_346_734);
}

#[test]
fn published_array_seed_words_and_state_roundtrip_across_twist() {
    let mut engine = Mt19937::seed_words(&[0x123, 0x234, 0x345, 0x456]).unwrap();
    for expected in [
        1_067_595_299,
        955_945_823,
        477_289_528,
        4_107_218_783,
        4_228_976_476,
    ] {
        assert_eq!(engine.next_u32(), expected);
    }
    for _ in 5..STATE_WORDS - 1 {
        engine.next_u32();
    }
    let state = engine.snapshot();
    assert_eq!(state.index(), STATE_WORDS - 1);
    let mut restored = Mt19937::from_state(state);
    for _ in 0..4 {
        assert_eq!(engine.next_u32(), restored.next_u32());
    }
}

#[test]
fn imported_state_validates_index_and_nonzero_words() {
    assert_eq!(
        Mt19937State::validated([1; STATE_WORDS], STATE_WORDS + 1),
        Err(StateError::InvalidIndex)
    );
    assert_eq!(
        Mt19937State::validated([0; STATE_WORDS], 0),
        Err(StateError::ZeroState)
    );
    assert_eq!(Mt19937::seed_words(&[]), Err(StateError::EmptySeedWords));
    let seed = Mt19937::seed(5489);
    assert_eq!(
        Mt19937State::validated(*seed.snapshot().words(), STATE_WORDS).unwrap(),
        seed.snapshot()
    );
}
