//! The BERT WordPiece tokenizer: text cleanup, word splitting, case and
//! accent folding, and greedy longest-match-first subword segmentation.
//!
//! Written from the published BERT description (Devlin et al., 2018, and the
//! model cards of the released checkpoints). Codes are one-based positions
//! in the vocabulary, as `bertTokenizer` reports them.

use std::collections::HashMap;

use unicode_normalization::char::is_combining_mark;
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};

/// Words longer than this many characters encode as the unknown token, as
/// in the released BERT tokenizer.
pub(crate) const MAX_WORD_CHARS: usize = 200;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SpecialTokens {
    pub padding: String,
    pub start: String,
    pub unknown: String,
    pub separator: String,
}

impl Default for SpecialTokens {
    fn default() -> Self {
        Self {
            padding: "[PAD]".into(),
            start: "[CLS]".into(),
            unknown: "[UNK]".into(),
            separator: "[SEP]".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Tokenizer {
    pub vocabulary: Vec<String>,
    lookup: HashMap<String, usize>,
    pub ignore_case: bool,
    pub strip_accents: bool,
    pub context_size: usize,
    pub special: SpecialTokens,
}

/// One encoded sequence: codes, segment numbers and, for each code, the
/// one-based index of the input word it came from (`None` for special
/// tokens).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Encoded {
    pub codes: Vec<usize>,
    pub segments: Vec<usize>,
    pub words: Vec<Option<usize>>,
}

impl Tokenizer {
    pub fn new(
        vocabulary: Vec<String>,
        ignore_case: bool,
        strip_accents: bool,
        context_size: usize,
        special: SpecialTokens,
    ) -> Result<Self, String> {
        if vocabulary.is_empty() {
            return Err("the vocabulary must not be empty".into());
        }
        if context_size == 0 {
            return Err("ContextSize must be a positive integer".into());
        }
        let mut lookup = HashMap::with_capacity(vocabulary.len());
        for (index, token) in vocabulary.iter().enumerate() {
            if lookup.insert(token.clone(), index).is_some() {
                return Err(format!(
                    "the vocabulary must not contain repeated entries (\"{token}\")"
                ));
            }
        }
        for (name, token) in [
            ("PaddingToken", &special.padding),
            ("StartToken", &special.start),
            ("UnknownToken", &special.unknown),
            ("SeparatorToken", &special.separator),
        ] {
            if !lookup.contains_key(token.as_str()) {
                return Err(format!(
                    "the vocabulary must contain the {name} \"{token}\""
                ));
            }
        }
        Ok(Self {
            vocabulary,
            lookup,
            ignore_case,
            strip_accents,
            context_size,
            special,
        })
    }

    /// One-based code of a vocabulary entry.
    pub fn code(&self, token: &str) -> Option<usize> {
        self.lookup.get(token).map(|index| index + 1)
    }

    fn special_code(&self, token: &str) -> usize {
        self.code(token)
            .expect("special tokens are admitted at construction")
    }

    pub fn padding_code(&self) -> usize {
        self.special_code(&self.special.padding)
    }
    pub fn start_code(&self) -> usize {
        self.special_code(&self.special.start)
    }
    pub fn unknown_code(&self) -> usize {
        self.special_code(&self.special.unknown)
    }
    pub fn separator_code(&self) -> usize {
        self.special_code(&self.special.separator)
    }

    /// Split text into words: drop control characters, treat every
    /// whitespace character as a separator, isolate CJK ideographs, fold
    /// case and accents as configured, and split punctuation into its own
    /// words. Special tokens written in the text stay whole.
    pub fn words(&self, text: &str) -> Vec<String> {
        let mut spaced = String::with_capacity(text.len());
        for ch in text.chars() {
            if ch == '\0' || ch == '\u{fffd}' || is_control(ch) {
                continue;
            }
            if ch.is_whitespace() {
                spaced.push(' ');
            } else if is_cjk(ch) {
                spaced.push(' ');
                spaced.push(ch);
                spaced.push(' ');
            } else {
                spaced.push(ch);
            }
        }
        let mut words = Vec::new();
        for raw in spaced.split(' ').filter(|word| !word.is_empty()) {
            if self.is_special(raw) {
                words.push(raw.to_string());
                continue;
            }
            let folded = self.fold(raw);
            let mut current = String::new();
            for ch in folded.chars() {
                if is_punctuation(ch) {
                    if !current.is_empty() {
                        words.push(std::mem::take(&mut current));
                    }
                    words.push(ch.to_string());
                } else {
                    current.push(ch);
                }
            }
            if !current.is_empty() {
                words.push(current);
            }
        }
        words
    }

    fn is_special(&self, word: &str) -> bool {
        [
            &self.special.padding,
            &self.special.start,
            &self.special.unknown,
            &self.special.separator,
        ]
        .iter()
        .any(|token| token.as_str() == word)
    }

    fn fold(&self, word: &str) -> String {
        let cased = if self.ignore_case {
            word.to_lowercase()
        } else {
            word.to_string()
        };
        if self.strip_accents {
            cased.nfd().filter(|ch| !is_combining_mark(*ch)).collect()
        } else {
            cased
        }
    }

    /// Greedy longest-match-first segmentation of one word into vocabulary
    /// codes. A word that cannot be covered, or that is longer than
    /// `MAX_WORD_CHARS`, encodes as the unknown code.
    pub fn word_codes(&self, word: &str) -> Vec<usize> {
        if let Some(code) = self.is_special(word).then(|| self.code(word)).flatten() {
            return vec![code];
        }
        let chars: Vec<(usize, char)> = word.char_indices().collect();
        if chars.len() > MAX_WORD_CHARS {
            return vec![self.unknown_code()];
        }
        let mut codes = Vec::new();
        let mut start = 0;
        let mut piece = String::with_capacity(word.len() + 2);
        while start < chars.len() {
            let mut found = None;
            for end in (start + 1..=chars.len()).rev() {
                let from = chars[start].0;
                let to = chars.get(end).map_or(word.len(), |(offset, _)| *offset);
                piece.clear();
                if start > 0 {
                    piece.push_str("##");
                }
                piece.push_str(&word[from..to]);
                if let Some(code) = self.code(&piece) {
                    found = Some((end, code));
                    break;
                }
            }
            let Some((end, code)) = found else {
                return vec![self.unknown_code()];
            };
            codes.push(code);
            start = end;
        }
        codes
    }

    /// Encode one or two word sequences. Words are folded and split before
    /// segmentation, so pretokenized input follows the same rules as text.
    pub fn encode_words(
        &self,
        first: &[String],
        second: Option<&[String]>,
        add_special_tokens: bool,
    ) -> Encoded {
        let mut out = Encoded::default();
        if add_special_tokens {
            out.push(self.start_code(), 1, None);
        }
        for (segment, words) in std::iter::once(first).chain(second).enumerate() {
            for (index, word) in words.iter().enumerate() {
                let pieces = if self.is_special(word) {
                    vec![word.clone()]
                } else {
                    self.words(word)
                };
                for piece in pieces {
                    for code in self.word_codes(&piece) {
                        out.push(code, segment + 1, Some(index + 1));
                    }
                }
            }
            if add_special_tokens {
                out.push(self.separator_code(), segment + 1, None);
            }
        }
        out
    }

    pub fn encode_text(&self, first: &str, second: Option<&str>, add_special: bool) -> Encoded {
        let first = self.words(first);
        let second = second.map(|text| self.words(text));
        self.encode_words(&first, second.as_deref(), add_special)
    }

    /// Vocabulary entry of a one-based code.
    pub fn token(&self, code: usize) -> Option<&str> {
        code.checked_sub(1)
            .and_then(|index| self.vocabulary.get(index))
            .map(String::as_str)
    }

    /// Join decoded tokens with spaces, attaching `##` continuations to the
    /// preceding token.
    pub fn decode(&self, codes: &[usize]) -> Result<String, usize> {
        let mut text = String::new();
        for &code in codes {
            let token = self.token(code).ok_or(code)?;
            match token.strip_prefix("##") {
                Some(rest) if !text.is_empty() => text.push_str(rest),
                _ => {
                    if !text.is_empty() {
                        text.push(' ');
                    }
                    text.push_str(token);
                }
            }
        }
        Ok(text)
    }
}

impl Encoded {
    fn push(&mut self, code: usize, segment: usize, word: Option<usize>) {
        self.codes.push(code);
        self.segments.push(segment);
        self.words.push(word);
    }
}

fn is_control(ch: char) -> bool {
    if matches!(ch, '\t' | '\n' | '\r') {
        return false;
    }
    matches!(
        ch.general_category(),
        GeneralCategory::Control | GeneralCategory::Format
    )
}

fn is_punctuation(ch: char) -> bool {
    let code = ch as u32;
    (33..=47).contains(&code)
        || (58..=64).contains(&code)
        || (91..=96).contains(&code)
        || (123..=126).contains(&code)
        || ch.general_category_group() == GeneralCategoryGroup::Punctuation
}

/// CJK Unified Ideographs blocks, which BERT splits into single characters.
fn is_cjk(ch: char) -> bool {
    matches!(ch as u32,
        0x4E00..=0x9FFF
        | 0x3400..=0x4DBF
        | 0x20000..=0x2A6DF
        | 0x2A700..=0x2B73F
        | 0x2B740..=0x2B81F
        | 0x2B820..=0x2CEAF
        | 0xF900..=0xFAFF
        | 0x2F800..=0x2FA1F)
}
