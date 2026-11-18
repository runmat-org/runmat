//! Shared, typed XML class and readstruct option identities.

pub const XML_DOCUMENT_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("org.w3c.dom.Document");
pub const XML_ELEMENT_CLASS: runmat_types::StaticClassIdentity =
    runmat_types::StaticClassIdentity::new("org.w3c.dom.Element");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadStructOption {
    FileType,
    AttributeSuffix,
    TextNodeName,
}

impl ReadStructOption {
    pub fn from_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("FileType") {
            Some(Self::FileType)
        } else if name.eq_ignore_ascii_case("AttributeSuffix") {
            Some(Self::AttributeSuffix)
        } else if name.eq_ignore_ascii_case("TextNodeName") {
            Some(Self::TextNodeName)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteStructOption {
    FileType,
    PrettyPrint,
    StructNodeName,
    AttributeSuffix,
    PreserveInfAndNaN,
}

impl WriteStructOption {
    pub fn from_name(name: &str) -> Option<Self> {
        use WriteStructOption::*;
        [
            ("FileType", FileType),
            ("PrettyPrint", PrettyPrint),
            ("StructNodeName", StructNodeName),
            ("AttributeSuffix", AttributeSuffix),
            ("PreserveInfAndNaN", PreserveInfAndNaN),
        ]
        .into_iter()
        .find_map(|(label, option)| name.eq_ignore_ascii_case(label).then_some(option))
    }
}
