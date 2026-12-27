//! The environment that solver processes receive from the process that starts them.
use runmat_process_host::environment::{EnvironmentAllowlist, EnvironmentPolicy};

/// The node agent sets this for every process of a cluster run.
const CLUSTER_ALLOCATION_ENV: &str = "RUNMAT_EXECUTION_ALLOCATION_ID";

/// Variables, besides those of the platform loader, that a solver process reads and that its
/// parent doesn't set explicitly. A process that lacks the OpenBLAS timeout replaces itself
/// once at start to set it. The allocation tells a solver process that its own children belong
/// to a cluster run too.
const SOLVER_VARIABLES: &[&str] = &["OPENBLAS_THREAD_TIMEOUT", CLUSTER_ALLOCATION_ENV];

/// The policy for a child of this process. On a cluster the child receives only the variables
/// it uses. On a user's computer it keeps the user's environment without `excluded`.
/// Entries that the caller sets on the command are added in both cases.
pub(crate) fn policy(excluded: &[&str]) -> EnvironmentPolicy {
    if std::env::var_os(CLUSTER_ALLOCATION_ENV).is_some() {
        return EnvironmentPolicy::Allow(EnvironmentAllowlist::new(cluster_names()));
    }
    if excluded.is_empty() {
        EnvironmentPolicy::Inherit
    } else {
        EnvironmentPolicy::InheritExcept(excluded.iter().map(|name| (*name).into()).collect())
    }
}

/// Applies [`policy`] to a command that isn't started through the process host. Call it before
/// setting the command's own variables.
pub(crate) fn apply(command: &mut std::process::Command) {
    if let EnvironmentPolicy::Allow(allowed) = policy(&[]) {
        command.env_clear().envs(
            std::env::vars_os().filter(|(name, _)| allowed.contains(&name.to_string_lossy())),
        );
    }
}

fn cluster_names() -> Vec<String> {
    let mut names: Vec<String> = EnvironmentAllowlist::platform_runtime()
        .names()
        .map(str::to_owned)
        .collect();
    names.extend(SOLVER_VARIABLES.iter().map(|name| (*name).to_owned()));
    names
}
