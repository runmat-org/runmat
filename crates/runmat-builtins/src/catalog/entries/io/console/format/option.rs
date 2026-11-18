//! Public `format` spellings, decoded once into the display domain type.

use runmat_value::FormatMode;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FormatCommand {
    Numeric(FormatMode),
    Compact,
    Loose,
}

impl FormatCommand {
    pub fn decode(text: &str) -> Option<Self> {
        let text = text.trim();
        [
            ("short", Self::Numeric(FormatMode::Short)),
            ("long", Self::Numeric(FormatMode::Long)),
            ("shorte", Self::Numeric(FormatMode::ShortE)),
            ("longe", Self::Numeric(FormatMode::LongE)),
            ("shortg", Self::Numeric(FormatMode::ShortG)),
            ("longg", Self::Numeric(FormatMode::LongG)),
            ("shorteng", Self::Numeric(FormatMode::ShortEng)),
            ("longeng", Self::Numeric(FormatMode::LongEng)),
            ("bank", Self::Numeric(FormatMode::Bank)),
            ("+", Self::Numeric(FormatMode::Plus)),
            ("rat", Self::Numeric(FormatMode::Rational)),
            ("rational", Self::Numeric(FormatMode::Rational)),
            ("hex", Self::Numeric(FormatMode::Hex)),
            ("compact", Self::Compact),
            ("loose", Self::Loose),
        ]
        .into_iter()
        .find_map(|(label, command)| text.eq_ignore_ascii_case(label).then_some(command))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_public_modes_and_alias_decode_without_reparsing() {
        for label in [
            "short", "long", "shortE", "longE", "shortG", "longG", "rat", "rational", "hex",
            "shortEng", "longEng", "bank", "+", "compact", "loose",
        ] {
            assert!(FormatCommand::decode(label).is_some(), "{label}");
            assert!(FormatCommand::decode(&label.to_ascii_uppercase()).is_some());
        }
        assert_eq!(FormatCommand::decode("unsupported"), None);
    }
}
