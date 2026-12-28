use super::counter::{philox4x32_10, threefry4x64_20};
use super::*;

/// dSFMT.19937.out.txt: init_gen_rand(0), randoms in [1, 2).
#[test]
fn simd_twister_matches_the_dsfmt_reference_output() {
    let mut generator = Dsfmt::seed(0);
    let expected = [
        1.030581026769374,
        1.213140320067012,
        1.299002525016001,
        1.381138853044628,
        1.863488397063594,
        1.133443440024236,
        1.073465290616508,
        1.924735636004535,
    ];
    for want in expected {
        let got = f64::from_bits(generator.next_close_open_bits());
        assert!((got - want).abs() < 1e-15, "{got} vs {want}");
    }
}

/// L'Ecuyer's MRG32k3a with every seed component 12345.
#[test]
fn comb_recursive_matches_the_mrg32k3a_reference_sequence() {
    let mut generator = Mrg32k3a::seed(0);
    for want in [
        0.127_011_122_046_577_1,
        0.318_527_565_396_794_5,
        0.309_186_015_583_270_1,
    ] {
        let got = generator.next_f64();
        assert!((got - want).abs() < 1e-15, "{got} vs {want}");
    }
}

/// Random123 kat_vectors, philox4x32 10 rounds.
#[test]
fn philox_matches_random123_known_answers() {
    assert_eq!(
        philox4x32_10([0; 4], [0; 2]),
        [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
    );
    assert_eq!(
        philox4x32_10([u32::MAX; 4], [u32::MAX; 2]),
        [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]
    );
    assert_eq!(
        philox4x32_10(
            [0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344],
            [0xa4093822, 0x299f31d0]
        ),
        [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1]
    );
}

/// Random123 kat_vectors, threefry4x64 20 rounds.
#[test]
fn threefry_matches_random123_known_answers() {
    assert_eq!(
        threefry4x64_20([0; 4], [0; 4]),
        [
            0x09218ebde6c85537,
            0x55941f5266d86105,
            0x4bd25e16282434dc,
            0xee29ec846bd2e40b
        ]
    );
    assert_eq!(
        threefry4x64_20(
            [
                0x243f6a8885a308d3,
                0x13198a2e03707344,
                0xa4093822299f31d0,
                0x082efa98ec4e6c89
            ],
            [
                0x452821e638d01377,
                0xbe5466cf34e90c6c,
                0xbe5466cf34e90c6c,
                0xc0ac29b7c97c50dd
            ]
        ),
        [
            0xa7e8fde591651bd9,
            0xbaafd0c30138319b,
            0x84a5c1a729e685b9,
            0x901d406ccebc1ba4
        ]
    );
}

#[test]
fn v4_is_park_miller_from_the_matlab_4_initial_state() {
    let mut generator = Mcg16807::seed(0);
    // Check outputs independently of the constant used for initialization.
    for expected in [0.21895918632809036, 0.04704461621448613, 0.678864716868319] {
        assert_eq!(generator.next_f64(), expected);
    }
    // Park and Miller's check: 10000 steps from 1 reach 1043618065.
    let mut check = Mcg16807::seed(1);
    for _ in 0..10_000 {
        check.next_f64();
    }
    assert_eq!(check.words(), vec![1_043_618_065]);
}

#[test]
fn every_generator_is_open_unit_reproducible_and_restorable() {
    for kind in EngineKind::ALL {
        let mut a = Engine::seeded(kind, 42);
        let mut b = Engine::seeded(kind, 42);
        for _ in 0..1_000 {
            let value = a.next_f64();
            assert!(value > 0.0 && value < 1.0, "{kind:?} {value}");
            assert_eq!(value, b.next_f64());
        }
        let restored = Engine::from_words(kind, &a.words()).expect("state roundtrip");
        assert_eq!(restored, a, "{kind:?}");
        let mut skipped = a.clone();
        skipped.advance_uniforms(37);
        for _ in 0..37 {
            a.next_f64();
        }
        assert_eq!(skipped, a, "{kind:?} skip");
        assert_ne!(
            Engine::seeded(kind, 1).words(),
            Engine::seeded(kind, 2).words()
        );
        let mean = (0..20_000).map(|_| a.next_f64()).sum::<f64>() / 20_000.0;
        assert!((mean - 0.5).abs() < 0.01, "{kind:?} mean {mean}");
        assert_eq!(EngineKind::from_name(kind.as_str()), Some(kind));
    }
}
