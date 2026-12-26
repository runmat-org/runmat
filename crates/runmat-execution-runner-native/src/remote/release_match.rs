//! Tells the sender of a run that the cluster has another RunMat.
//!
//! Only a host with the build that packed a program may execute it. The scheduler enforces this
//! for every task. This check finds the difference before the first task, and names the versions.

use runmat_execution::host::{ExecutionHostRequirement, RunMatBuild};
use runmat_execution::Digest;
use runmat_runtime::native::{linked_runtime_fingerprint, runtime_fingerprint_of_version};

/// Patch releases after this one that a sender may already have.
const LATER_PATCHES: u32 = 5;

/// The build of this program, which executes a run without workers itself.
pub(super) fn driver_build() -> RunMatBuild {
    #[cfg(test)]
    if let Some(build) = tests::DRIVER_BUILD.get() {
        return build;
    }
    RunMatBuild::from(&runmat_core::program_environment(
        runmat_core::CompatMode::Matlab,
    ))
}

/// Why none of `hosts` can execute the program, if all of them have another RunMat than its sender.
/// A host that has the same RunMat but refuses for another reason leaves that reason to the
/// scheduler.
pub(super) fn refusal(
    required: &ExecutionHostRequirement,
    hosts: impl IntoIterator<Item = RunMatBuild>,
) -> Option<String> {
    let mut first = None;
    for host in hosts {
        let sender = required
            .environments()
            .map(RunMatBuild::from)
            .find(|sender| !host.may_execute(sender))?;
        first.get_or_insert((sender, host));
    }
    let (sender, cluster) = first?;
    Some(sentence(
        sender.runtime_fingerprint,
        cluster.runtime_fingerprint,
    ))
}

fn sentence(sender: Digest, cluster: Digest) -> String {
    let cluster_version = Release::of(cluster);
    if sender == cluster {
        let name = cluster_version.map_or(String::new(), |release| format!(" {}", release.name));
        return format!(
            "This run was sent with a different build of RunMat{name} than the cluster has. \
             Install the same build on both."
        );
    }
    match (Release::of(sender), cluster_version) {
        (Some(sender), Some(cluster)) => {
            let outdated = if sender.order > cluster.order {
                "the cluster"
            } else {
                "this computer"
            };
            format!(
                "This run was sent with RunMat {}, but the cluster has {}. \
                 Update RunMat on {outdated}, then send the run again.",
                sender.name, cluster.name
            )
        }
        (_, cluster) => {
            let name = cluster.map_or(String::new(), |release| format!(" ({})", release.name));
            format!(
                "This run was sent with a different version of RunMat than the cluster has{name}. \
                 Install the same version on both."
            )
        }
    }
}

struct Release {
    name: String,
    /// The patch number, then whether the version is released.
    order: (u32, bool),
}

impl Release {
    /// The version whose programs have this runtime fingerprint. A program names no version, so
    /// this compares the fingerprints of the versions around this one. A version with another
    /// runtime contract is not found.
    fn of(fingerprint: Digest) -> Option<Self> {
        let patch: u32 = env!("CARGO_PKG_VERSION_PATCH").parse().ok()?;
        if fingerprint == linked_runtime_fingerprint() {
            return Some(Self {
                name: env!("CARGO_PKG_VERSION").into(),
                order: (patch, env!("CARGO_PKG_VERSION_PRE").is_empty()),
            });
        }
        let line = concat!(
            env!("CARGO_PKG_VERSION_MAJOR"),
            ".",
            env!("CARGO_PKG_VERSION_MINOR")
        );
        (0..=patch + LATER_PATCHES)
            .flat_map(|patch| [(patch, false), (patch, true)])
            .map(|order| Self {
                name: format!("{line}.{}{}", order.0, if order.1 { "" } else { "-dev" }),
                order,
            })
            .find(|release| runtime_fingerprint_of_version(&release.name) == fingerprint)
    }
}

#[cfg(test)]
pub(super) mod tests;
