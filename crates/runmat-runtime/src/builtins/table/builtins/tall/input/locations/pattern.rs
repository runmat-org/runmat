//! Match authored local '*' components against the exact paged inventory.
//! A match never grants an independent live path or recursive wildcard.
use super::{error, BuiltinResult};
use crate::RuntimeError;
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

pub(super) fn invalid_terminal(caller: &'static str) -> RuntimeError {
    error(
        caller,
        "RunMat:tall:FileDatastoreWildcard",
        "a datastore wildcard must use single '*' wildcards in the final path component",
    )
}

pub(super) fn terminal(name: &str) -> BuiltinResult<Matcher> {
    let pattern = component_pattern(name).map_err(|_| invalid_terminal("gather"))?;
    Ok(Matcher {
        parts: [pattern].into(),
        index: 0,
    })
}

fn component_pattern(text: &str) -> Result<Pattern, glob::PatternError> {
    // The documented wildcard is '*'. Keep brackets and '?' literal.
    let pattern = text
        .split('*')
        .map(Pattern::escape)
        .collect::<Vec<_>>()
        .join("*");
    Pattern::new(&pattern)
}

pub(super) fn parse(path: &Path) -> BuiltinResult<(PathBuf, Matcher)> {
    let invalid = || {
        error(
            "parquetDatastore",
            "RunMat:parquetDatastore:InvalidWildcard",
            "expected a path with ordinary '*' wildcard components",
        )
    };
    // A remote location keeps its storage root (`s3://bucket`): splitting
    // its path into components would fold the `//` after the scheme.
    if let Ok(Some(location)) = runmat_filesystem::remote_location::RemoteLocation::from_path(path)
    {
        let segments: Vec<&str> = location.key.split('/').collect();
        let first = segments
            .iter()
            .position(|segment| segment.contains('*'))
            .ok_or_else(invalid)?;
        let parts = segments[first..]
            .iter()
            .map(|segment| {
                if segment.is_empty() || segment.contains("**") {
                    return Err(invalid());
                }
                component_pattern(segment).map_err(|_| invalid())
            })
            .collect::<BuiltinResult<Vec<_>>>()?;
        let root = location.with_key(segments[..first].join("/")).to_path();
        return Ok((
            root,
            Matcher {
                parts: parts.into(),
                index: 0,
            },
        ));
    }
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
            parts.push(component_pattern(text).map_err(|_| invalid())?);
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
