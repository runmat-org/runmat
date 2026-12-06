use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};

use tokio::process::Command;

use super::EnvironmentAllowlist;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub enum EnvironmentPolicy {
    Inherit,
    InheritExcept(Vec<String>),
    #[default]
    Clear,
    Allow(EnvironmentAllowlist),
}

pub fn apply_environment(
    command: &mut Command,
    policy: &EnvironmentPolicy,
    explicit: &BTreeMap<String, String>,
) {
    command.env_clear();
    command.envs(resolved_environment(policy, explicit));
}

/// The complete environment a child receives under `policy`, with `explicit`
/// entries set last. Names compare case-insensitively on Windows, as the
/// Windows environment does.
pub(crate) fn resolved_environment(
    policy: &EnvironmentPolicy,
    explicit: &BTreeMap<String, String>,
) -> Vec<(OsString, OsString)> {
    let mut environment: Vec<(OsString, OsString)> = match policy {
        EnvironmentPolicy::Clear => Vec::new(),
        EnvironmentPolicy::Inherit => std::env::vars_os().collect(),
        EnvironmentPolicy::InheritExcept(names) => std::env::vars_os()
            .filter(|(name, _)| {
                !names
                    .iter()
                    .any(|removed| same_name(name, OsStr::new(removed)))
            })
            .collect(),
        EnvironmentPolicy::Allow(allowlist) => std::env::vars_os()
            .filter(|(name, _)| allowlist.contains(&name.to_string_lossy()))
            .collect(),
    };
    for (name, value) in explicit {
        environment.retain(|(existing, _)| !same_name(existing, OsStr::new(name)));
        environment.push((name.into(), value.into()));
    }
    environment
}

fn same_name(left: &OsStr, right: &OsStr) -> bool {
    if cfg!(windows) {
        left.to_string_lossy().to_uppercase() == right.to_string_lossy().to_uppercase()
    } else {
        left == right
    }
}
