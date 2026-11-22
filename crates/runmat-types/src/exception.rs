/// Implemented public exception properties. Name decoding belongs at the
/// member-access boundary; inference and execution dispatch on this identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExceptionProperty {
    Identifier,
    Message,
    Cause,
    Stack,
}

impl ExceptionProperty {
    pub const ALL: [Self; 4] = [Self::Identifier, Self::Message, Self::Cause, Self::Stack];
    pub const STACK_FIELDS: [&str; 3] = ["file", "name", "line"];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Identifier => "identifier",
            Self::Message => "message",
            Self::Cause => "cause",
            Self::Stack => "stack",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|property| property.name() == name)
    }
}
