//! Match authored local '*' components against the exact paged inventory.
//! A match never grants an independent live path or recursive wildcard.
use super::{error, BuiltinResult};
use glob::Pattern;
use std::{
    path::{Component, Path, PathBuf},
    rc::Rc,
};

#[derive(Clone)]
pub(super) struct Matcher {
    parts: Rc<[Pattern]>,
    index: usize,
}

pub(super) enum Match {
    Reject,
    Complete,
    Descend(Matcher),
}

impl Matcher {
    pub(super) fn advance(mut self, path: &Path) -> Match {
        let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
            return Match::Reject;
        };
        if !self.parts[self.index].matches(name) {
            return Match::Reject;
        }
        self.index += 1;
        if self.index == self.parts.len() {
            Match::Complete
        } else {
            Match::Descend(self)
        }
    }
}

pub(super) fn parse(path: &Path) -> BuiltinResult<(PathBuf, Matcher)> {
    let invalid = || {
        error(
            "parquetDatastore",
            "RunMat:parquetDatastore:InvalidWildcard",
            "expected a local path with ordinary '*' wildcard components",
        )
    };
    let mut root = PathBuf::new();
    let mut parts = Vec::new();
    for component in path.components() {
        let text = component.as_os_str().to_str().ok_or_else(invalid)?;
        if parts.is_empty() && !text.contains('*') {
            root.push(component.as_os_str());
        } else {
            if !matches!(component, Component::Normal(_)) || text.contains("**") {
                return Err(invalid());
            }
            // The documented location wildcard is '*'. Brackets and '?' in
            // actual file names remain literal rather than new pattern syntax.
            let pattern = text
                .split('*')
                .map(Pattern::escape)
                .collect::<Vec<_>>()
                .join("*");
            parts.push(Pattern::new(&pattern).map_err(|_| invalid())?);
        }
    }
    if root.as_os_str().is_empty() || parts.is_empty() {
        return Err(invalid());
    }
    Ok((
        root,
        Matcher {
            parts: parts.into(),
            index: 0,
        },
    ))
}
