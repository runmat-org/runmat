//! Conserved reference prose and independently asserted examples.
use crate::*;
const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Behavior",
        paragraphs: &[
            "`rng()` returns a structure describing the current generator (fields `Type`, `Seed`, and `State`).",
            "`rng(seed)` reads a non-negative integer seed below `2^32` from scalar double or any of the eight native integer classes. Seeds at or above `2^32` are an independently gated RunMat extension.",
            "`rng('default')` selects the generator and seed in `matlab.general.randomnumbers.DefaultAlgorithm` and `DefaultSeed` when the session has application settings (factory: twister, seed 0); session start selects the same generator. Every DefaultAlgorithm value the settings page allows is implemented. Without settings, `rng('default')` restores the host MT19937 engine with user seed 0. It is reproducible within RunMat; MATLAB sequence and state-wire equivalence are separate conformance obligations.",
            "`rng('shuffle')` requires an invocation context. A valid unsigned RUNMAT_RNG_SHUFFLE_SEED from its session environment overrides seeding without a Clock read; otherwise the admitted Clock supplies the wall-time duration. The same duration yields the same seed, without ambient clock or address entropy. Missing context or unavailable Clock fails before changing RNG state.",
            "`rng(seed, generator)` and `rng('shuffle', generator)` select a generator: 'twister' (Mersenne Twister MT19937), 'simdTwister' (dSFMT-19937), 'combRecursive' (MRG32k3a), 'multFibonacci' (multiplicative lagged Fibonacci, lags 63 and 31, modulo 2^64), 'philox' (Philox4x32-10), 'threefry' (Threefry4x64-20), and the legacy 'v4' (multiplicative congruential, multiplier 16807, modulus 2^31-1), 'v5uniform' (subtract-with-borrow, lags 27 and 12, combined with a 32-bit shift register) and 'v5normal' (SHR3 shift register plus the CONG congruential generator). Names are case-insensitive.",
            "Each recurrence is checked against its published reference output: the dSFMT reference sequence, L'Ecuyer's MRG32k3a sequence, the Random123 known-answer vectors for Philox and Threefry, and Park and Miller's check value for 'v4'. The seed-to-state mapping and the conversion from generator words to doubles are RunMat's: 'simdTwister' uses the reference seeding and its open-interval doubles; 'combRecursive' with seed 0 starts from L'Ecuyer's reference seed; 'philox' and 'threefry' use the seed as the key with the counter at zero; 'v4' with seed 0 starts from 931316785. A seeded RunMat stream other than 'twister' is reproducible within RunMat but is not claimed to equal MATLAB's stream for the same seed.",
            "`randn` uses the normal transform each generator selects: Ziggurat for 'twister', 'simdTwister', 'multFibonacci', 'v5uniform' and 'v5normal'; inversion for 'combRecursive', 'philox' and 'threefry'; and the polar method for 'v4'. Within a `parfor` loop, iterations draw from twister streams seeded from the selected generator.",
            "`rng(S)` restores a structure previously returned by RunMat's `rng`, including the supported legacy LCG snapshot format. Independently constructed native-integer Seed or legacy LCG State fields require the separately gated typed-state extension. The explicit device RNG is independent: rng does not forward host MT19937 state to, or reseed, a device provider.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "Execution and residency",
        paragraphs: &["rng is host-stream state control, not an accelerator numeric kernel. The explicit device RNG is independent and is managed by gpurng; no host state token is forwarded to a provider.", "rng changes only the host generator. It does not synchronize or reseed the explicit device RNG. Automatic tensor placement does not turn a host snapshot into device RNG state, and CPU/GPU random-sequence identity is not claimed."],
    },
    BuiltinDocumentationSection {
        heading: "Random state and fusion",
        paragraphs: &["Random generation and RNG state control are stateful boundaries and are not fused into elementwise kernels."],
    },
    BuiltinDocumentationSection {
        heading: "Current implementation limits",
        paragraphs: &["RunMat snapshots are not a MATLAB state-wire interchange format, and exact MATLAB random-sequence/normal-transform parity is not established. Independent host/device stream APIs remain distinct."],
    },
];
const EXAMPLES: &[BuiltinExample] = &[
    BuiltinExample {
        id: "example-1",
        title: "Resetting the generator for reproducible simulation runs",
        program: "rng(0);\nu = rand(1, 4);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(size(u), [1 4])); assert(all(u >= 0 & u < 1)); rng(0); assert(isequal(u, rand(1,4)));",
        },
    },
    BuiltinExample {
        id: "example-2",
        title: "Saving and restoring RNG state around a computation",
        program: "rng(0);\ns = rng;\nrng(1337);\nA = randn(2, 2);\nrng(s);            % restore original stream\nB = randn(2, 2);   % continues from the saved state",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "rng(s); assert(isequal(B, randn(2,2))); assert(isequal(size(A), [2 2])); assert(strcmp(s.Type, 'twister')); assert(isequal(size(s.State), [625 1])); assert(isa(s.State, 'uint32'));",
        },
    },
    BuiltinExample {
        id: "example-3",
        title: "Scrambling the generator with the system clock",
        program: "rng('shuffle');\nu = rand(1, 3)",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(size(u), [1 3])); assert(all(u >= 0 & u < 1));",
        },
    },
    BuiltinExample {
        id: "example-4",
        title: "Replay host-generated data after transferring it to the GPU",
        program: "rng(2024);\nG = gpuArray(rand(1, 3));\nC = gather(G);\nrng(2024);\nH = rand(1, 3);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Wgpu,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isgpuarray(G)); assert(isequal(C, H)); assert(isequal(size(C), [1 3]));",
        },
    },
    BuiltinExample {
        id: "example-5",
        title: "Creating deterministic permutations with `rng` and `randperm`",
        program: "rng(42);\np = randperm(6);\nrng(42);\nq = randperm(6)",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isequal(p,q)); assert(isequal(sort(p), 1:6));",
        },
    },
    BuiltinExample {
        id: "example-6",
        title: "Preserve a wide native seed exactly",
        program: "seed = bitshift(uint64(1),53) + uint64(1); rng(seed); s = rng; u = rand(1,3); rng(s); again = rand(1,3);",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::RunMat,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(isa(s.Seed,'uint64')); assert(s.Seed==seed); assert(isa(s.State,'uint32')); assert(isequal(size(s.State),[625 1])); assert(isequal(u,again));",
        },
    },
];
pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("rng"),
    slug: Some("rng"),
    summary: "Configure, query, and restore RunMat's global pseudorandom number generator through MATLAB-shaped forms.",
    description: "`rng` queries or reconfigures the host pseudorandom generator used by `rand`, `randn`, `randi`, `randperm`, and host-backed distribution samplers. It implements every generator rng documents: twister, simdTwister, combRecursive, multFibonacci, philox, threefry, v4, v5uniform and v5normal. The state format, and the seeded sequences of generators other than twister, are RunMat's.",
    keywords: &["rng", "seed", "twister", "simdTwister", "combRecursive", "multFibonacci", "philox", "threefry", "shuffle", "random state"],
    related: &[],
    sections: SECTIONS,
    examples: EXAMPLES,
    example_exemption: None,
    faqs: &[
        BuiltinDocumentationFaq {
            question: "What generators does RunMat support?",
            answer: "All of the generators rng documents: 'twister', 'simdTwister', 'combRecursive', 'multFibonacci', 'philox', 'threefry', 'v4', 'v5uniform' and 'v5normal'. Legacy LCG snapshots remain restorable for backward compatibility.",
        },
        BuiltinDocumentationFaq {
            question: "What numeric range is valid for seeds?",
            answer: "MATLAB-compatible mode accepts non-negative integer seeds below `2^32`. RunMat mode extends the domain through `u64`; typed values remain exact, and snapshot Seed fields use native `uint64` when binary64 would round.",
        },
        BuiltinDocumentationFaq {
            question: "How can I force a specific seed for `rng('shuffle')` in tests?",
            answer: "Populate RUNMAT_RNG_SHUFFLE_SEED with an unsigned integer in the invocation's frozen session environment. rng('shuffle') uses that override without reading Clock. Without a valid override, an admitted Clock is required; the builtin never consults the process environment, ambient wall clock, or address entropy.",
        },
        BuiltinDocumentationFaq {
            question: "Does `rng` affect GPU random numbers?",
            answer: "No. The explicit device RNG has independent state managed by gpurng. rng configures the host stream and does not pass MT19937 state to device providers or claim CPU/GPU sequence identity.",
        },
        BuiltinDocumentationFaq {
            question: "How do I restore a saved state structure?",
            answer: "Pass a structure returned by the same RunMat build back to rng: s = rng; ...; rng(s); resumes the exact host stream. A RunMat snapshot is not a MATLAB Twister interchange format; legacy LCG snapshots are also accepted.",
        },
        BuiltinDocumentationFaq {
            question: "What is stored in the `State` field?",
            answer: "For MT19937, State is a 625-by-1 uint32 tensor: 624 state words followed by RunMat's next-word index. Other generators store their state words as a uint32 column: simdTwister 769 words (191 128-bit state words, the lung word and the index), combRecursive 6, multFibonacci 127 (63 lag words as low/high pairs and the index), philox 7 (key, counter, position), threefry 17 (key and counter as low/high pairs, position), v4 1, v5uniform 67 and v5normal 2. Legacy LCG snapshots use the older two-word representation. Seed is stored as double when exact, or native uint64 when binary64 would round it. Restoring the returned structure preserves the exact supported engine state.",
        },
        BuiltinDocumentationFaq {
            question: "Can I create independent streams?",
            answer: "Not yet. RunMat exposes MATLAB-compatible `RandStream` APIs in a separate roadmap item; for now `rng` operates on the single global stream.",
        },
        BuiltinDocumentationFaq {
            question: "Does `rng` change automatically when I call other random functions?",
            answer: "Sampling consumes and advances the current stream but does not reseed it. Explicit rng calls configure or restore the host stream; provider-specific state is separate. A discarded result can still consume randomness, according to the called sampler's output-count semantics.",
        },
    ],
    links: &[
        BuiltinDocumentationLink {
            label: "rand",
            target: BuiltinDocumentationLinkTarget::Builtin("rand"),
        },
        BuiltinDocumentationLink {
            label: "randn",
            target: BuiltinDocumentationLinkTarget::Builtin("randn"),
        },
        BuiltinDocumentationLink {
            label: "randi",
            target: BuiltinDocumentationLinkTarget::Builtin("randi"),
        },
        BuiltinDocumentationLink {
            label: "randperm",
            target: BuiltinDocumentationLinkTarget::Builtin("randperm"),
        },
        BuiltinDocumentationLink {
            label: "gpuArray",
            target: BuiltinDocumentationLinkTarget::Builtin("gpuarray"),
        },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[BuiltinDocumentationLink {
            label: "`crates/runmat-runtime/src/builtins/stats/random/rng.rs`",
            target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/stats/random/rng.rs"),
        }],
        verification: &[BuiltinEvidenceReference {
            kind: BuiltinEvidenceKind::UnitTest,
            label: "unit",
            location: "builtins::stats::random::rng::tests",
        }],
        notes: &["Integer compatibility and placement are declared in the canonical contract. Examples assert shape, class, bounds, or state replay rather than fixed random transcripts."],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
