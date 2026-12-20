/// Closed MAT object constructor control. Spelling is decoded once at the
/// public boundary and is not used as an internal execution identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatFileOptionName {
    Writable,
}

impl MatFileOptionName {
    pub fn parse(text: &str) -> Option<Self> {
        text.eq_ignore_ascii_case("Writable")
            .then_some(Self::Writable)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatLoadOption {
    Mat,
    Regexp,
}

impl MatLoadOption {
    pub fn parse(text: &str) -> Option<Self> {
        if text.eq_ignore_ascii_case("-mat") {
            Some(Self::Mat)
        } else if text.eq_ignore_ascii_case("-regexp") {
            Some(Self::Regexp)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatSaveOption {
    Ascii,
    Double,
    Tabs,
    Mat,
    Version(&'static str),
    NoCompression,
    Append,
    Struct,
    Regexp,
}

impl MatSaveOption {
    pub fn parse(text: &str) -> Option<Self> {
        Some(match text.to_ascii_lowercase().as_str() {
            "-append" => Self::Append,
            "-struct" => Self::Struct,
            "-regexp" => Self::Regexp,
            "-ascii" => Self::Ascii,
            "-double" => Self::Double,
            "-tabs" => Self::Tabs,
            "-mat" => Self::Mat,
            "-v6" => Self::Version("v6"),
            "-v7" => Self::Version("v7"),
            "-v7.3" => Self::Version("v7.3"),
            "-nocompression" => Self::NoCompression,
            _ => return None,
        })
    }
}
