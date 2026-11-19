//! BERT's greedy WordPiece core for one already-pretokenized word.
//!
//! The supplied vocabulary order defines the embedding row IDs. This layer
//! neither normalizes words nor inserts special tokens into model inputs.

use super::{build_word_lookup, WordEncodingModel};
use crate::builtins::strings::text_analytics::model_admission::UnboundedModelWork;
use crate::context::RuntimeContext;
use crate::{build_runtime_error, BuiltinResult, RuntimeError};
use std::{borrow::Cow, collections::HashMap};

// The reference BERT encoder caps a word at 200 Unicode scalars. This is a
// private stack capacity, not a claim about a MATLAB variant's configured cap.
const MAX_WORD_SCALARS: usize = 200;

struct Vocabulary<'a> {
    words: HashMap<Cow<'a, str>, usize>,
    unknown: usize,
    maximum_word_scalars: usize,
}

struct WordCodes {
    codes: [usize; MAX_WORD_SCALARS],
    used: usize,
}

impl WordCodes {
    fn as_slice(&self) -> &[usize] {
        &self.codes[..self.used]
    }

    fn unknown(&mut self, code: usize) {
        self.codes[0] = code;
        self.used = 1;
    }
}

impl<'a> Vocabulary<'a> {
    fn new(
        runtime: Option<&RuntimeContext>,
        model: &'a WordEncodingModel,
        [padding, start, unknown, separator]: [&str; 4],
        maximum_word_scalars: usize,
    ) -> BuiltinResult<Self> {
        let work = UnboundedModelWork::admit(runtime, "bert")?;
        if !(1..=MAX_WORD_SCALARS).contains(&maximum_word_scalars) {
            return Err(invalid("unsupported WordPiece word-size limit"));
        }
        let words = build_word_lookup(&model.vocabulary, false);
        work.check()?;
        if words.len() != model.vocabulary.len() {
            return Err(invalid(
                "the WordPiece vocabulary contains duplicate entries",
            ));
        }
        for token in [padding, start, unknown, separator] {
            if token.is_empty() || !words.contains_key(token) {
                return Err(invalid(
                    "a required special token is absent from the vocabulary",
                ));
            }
        }
        let Some(unknown) = words.get(unknown).and_then(|index| index.checked_add(1)) else {
            return Err(invalid("invalid unknown token code"));
        };
        work.finish(Ok(Self {
            words,
            unknown,
            maximum_word_scalars,
        }))
    }

    /// Returns one-based codes in original vocabulary order. Failure to
    /// consume the whole word replaces every tentative piece with `[UNK]`.
    fn segment(&self, runtime: Option<&RuntimeContext>, word: &str) -> BuiltinResult<WordCodes> {
        let work = UnboundedModelWork::admit(runtime, "bert")?;
        let mut result = WordCodes {
            codes: [0; MAX_WORD_SCALARS],
            used: 0,
        };
        let mut offsets = [0usize; MAX_WORD_SCALARS + 1];
        let mut length = 0;
        for (offset, _) in word.char_indices() {
            if length == self.maximum_word_scalars {
                result.unknown(self.unknown);
                return work.finish(Ok(result));
            }
            offsets[length] = offset;
            length += 1;
        }
        offsets[length] = word.len();

        let mut continuation = [0u8; MAX_WORD_SCALARS * 4 + 2];
        continuation[..2].copy_from_slice(b"##");
        let mut cursor = 0;
        while cursor < length {
            work.check()?;
            let prefix_start = offsets[cursor];
            if cursor != 0 {
                let suffix = &word.as_bytes()[prefix_start..];
                continuation[2..2 + suffix.len()].copy_from_slice(suffix);
            }
            let mut selected = None;
            for end in (cursor + 1..=length).rev() {
                if end.is_multiple_of(32) {
                    work.check()?;
                }
                let prefix_end = offsets[end];
                let key = if cursor == 0 {
                    &word[..prefix_end]
                } else {
                    std::str::from_utf8(&continuation[..2 + prefix_end - prefix_start])
                        .expect("continuation follows UTF-8 scalar boundaries")
                };
                if let Some(&index) = self.words.get(key) {
                    selected = Some((end, index));
                    break;
                }
            }
            let Some((end, index)) = selected else {
                result.unknown(self.unknown);
                return work.finish(Ok(result));
            };
            result.codes[result.used] = index
                .checked_add(1)
                .ok_or_else(|| invalid("token code overflow"))?;
            result.used += 1;
            cursor = end;
        }
        work.finish(Ok(result))
    }
}

fn invalid(detail: &'static str) -> RuntimeError {
    build_runtime_error(format!("bert: {detail}"))
        .with_builtin("bert")
        .with_identifier("RunMat:bert:InvalidVocabulary")
        .build()
}

#[cfg(test)]
mod tests;
