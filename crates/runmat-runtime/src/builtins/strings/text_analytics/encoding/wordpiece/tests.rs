use super::*;
use crate::context::host_effect::ManagedHostEffectLedger;
use crate::context::{
    ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
};
use crate::execution::RuntimeExecutionService;
use std::rc::Rc;

const SPECIALS: [&str; 4] = ["[PAD]", "[CLS]", "[UNK]", "[SEP]"];

fn model(words: &[&str]) -> WordEncodingModel {
    WordEncodingModel {
        vocabulary: words.iter().map(|word| (*word).to_owned()).collect(),
    }
}

#[test]
fn wordpiece_uses_the_original_ordered_vocabulary_and_greedy_continuations() {
    // Reorder the vocabulary and specials deliberately. The token strings
    // match the documented sample; these are fixture IDs, not model weights.
    let model = model(&[
        "[PAD]",
        "##al",
        "##directional",
        "[UNK]",
        "bid",
        "##ire",
        "bi",
        "[CLS]",
        "[SEP]",
        "##ction",
        "a",
        "ab",
        "##bcd",
    ]);
    let vocabulary = Vocabulary::new(None, &model, SPECIALS, 200).unwrap();
    let pieces = vocabulary.segment(None, "bidirectional").unwrap();
    assert_eq!(pieces.as_slice(), [5, 6, 10, 2]);
    assert_eq!(vocabulary.segment(None, "bid").unwrap().as_slice(), [5]);
    // A valid segmentation beginning with a shorter prefix does not rescue
    // the greedy winner once it meets an unknown continuation.
    assert_eq!(vocabulary.segment(None, "abcd").unwrap().as_slice(), [4]);
    assert!(vocabulary.segment(None, "").unwrap().as_slice().is_empty());
}

#[test]
fn wordpiece_counts_unicode_scalars_without_normalizing_or_splitting_utf8() {
    let model = model(&["[PAD]", "[CLS]", "[SEP]", "🧪", "[UNK]", "##é", "##a"]);
    let vocabulary = Vocabulary::new(None, &model, SPECIALS, 2).unwrap();
    assert_eq!(vocabulary.segment(None, "🧪é").unwrap().as_slice(), [4, 6]);
    assert_eq!(vocabulary.segment(None, "🧪éa").unwrap().as_slice(), [5]);
    // Accent stripping and case folding are the caller's pretokenization job.
    assert_eq!(vocabulary.segment(None, "🧪e").unwrap().as_slice(), [5]);
    assert_eq!(vocabulary.segment(None, "🧪É").unwrap().as_slice(), [5]);
}

#[test]
fn wordpiece_validates_special_codes_and_uses_shared_text_model_admission() {
    let missing = model(&["[PAD]", "[CLS]", "[UNK]"]);
    assert!(Vocabulary::new(None, &missing, SPECIALS, 200).is_err());
    let duplicate = model(&["[PAD]", "[CLS]", "[UNK]", "[SEP]", "a", "a"]);
    assert!(Vocabulary::new(None, &duplicate, SPECIALS, 200).is_err());
    let valid = model(&SPECIALS);
    assert!(Vocabulary::new(None, &valid, SPECIALS, MAX_WORD_SCALARS + 1).is_err());

    struct Finite(ManagedHostEffectLedger);
    impl RuntimeParallelService for Finite {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let state = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(state.free_bytes()),
                epoch: state.epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    let ledger = ManagedHostEffectLedger::new(1 << 20);
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new())).with_service_ports(
        RuntimeServicePorts::default().with_parallel(Rc::new(Finite(ledger.clone()))),
    );
    assert!(Vocabulary::new(Some(&runtime), &valid, SPECIALS, 200).is_err());
    assert_eq!(ledger.snapshot().peak_reserved_bytes, 0);

    let reference = Vocabulary::new(None, &valid, SPECIALS, 200).unwrap();
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
        .with_cancellation_token(cancellation.token());
    runtime.set_error_namespace("WordPieceFixture");
    cancellation.cancel(runmat_execution::CancellationReason::User);
    let err = reference.segment(Some(&runtime), "a").err().unwrap();
    assert_eq!(err.identifier(), Some("WordPieceFixture:Cancelled"));
}

#[test]
fn shared_word_lookup_borrows_exact_keys_and_keeps_first_original_index() {
    let model = model(&["É", "é", "É", "AA"]);
    let exact = build_word_lookup(&model.vocabulary, false);
    assert_eq!(exact.get("É"), Some(&0));
    assert_eq!(exact.get("é"), Some(&1));
    assert!(matches!(
        exact.keys().find(|key| key.as_ref() == "É"),
        Some(Cow::Borrowed(_))
    ));
    let folded = build_word_lookup(&model.vocabulary, true);
    assert_eq!(folded.get("é"), Some(&0));
    assert_eq!(folded.get("aa"), Some(&3));
    assert!(!folded.contains_key("AA"));
}
