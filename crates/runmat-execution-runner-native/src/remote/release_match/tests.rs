use std::cell::Cell;

use super::*;

thread_local! {
    pub(super) static DRIVER_BUILD: Cell<Option<RunMatBuild>> = const { Cell::new(None) };
}

pub(in crate::remote) struct DrivenWith;

impl Drop for DrivenWith {
    fn drop(&mut self) {
        DRIVER_BUILD.set(None);
    }
}

/// Let the driver of this thread have `build` until the guard is dropped.
pub(in crate::remote) fn drive_with(build: RunMatBuild) -> DrivenWith {
    DRIVER_BUILD.set(Some(build));
    DrivenWith
}

fn own_patch() -> u32 {
    env!("CARGO_PKG_VERSION_PATCH").parse().unwrap()
}

fn version(patch: u32) -> String {
    format!(
        "{}.{}.{patch}",
        env!("CARGO_PKG_VERSION_MAJOR"),
        env!("CARGO_PKG_VERSION_MINOR")
    )
}

fn build_of(version: &str) -> RunMatBuild {
    RunMatBuild {
        runtime_fingerprint: runtime_fingerprint_of_version(version),
        ..driver_build()
    }
}

/// A cluster with an older release than this program, and the sentence its driver must send.
pub(in crate::remote) fn an_older_cluster() -> (RunMatBuild, String) {
    // The first development version of this line, which is older than every release in it.
    let older = format!("{}-dev", version(0));
    let text = format!(
        "This run was sent with RunMat {}, but the cluster has {older}. \
         Update RunMat on the cluster, then send the run again.",
        env!("CARGO_PKG_VERSION")
    );
    (build_of(&older), text)
}

fn refused_by(hosts: impl IntoIterator<Item = RunMatBuild>) -> Option<String> {
    refusal(&crate::test_support::host_requirement(), hosts)
}

#[test]
fn a_sender_with_a_newer_version_is_told_to_update_the_cluster() {
    let (older, text) = an_older_cluster();
    assert_eq!(refused_by([older]), Some(text));
}

#[test]
fn a_sender_with_an_older_version_is_told_to_update_its_computer() {
    let newer = version(own_patch() + 1);
    let text = format!(
        "This run was sent with RunMat {}, but the cluster has {newer}. \
         Update RunMat on this computer, then send the run again.",
        env!("CARGO_PKG_VERSION")
    );
    assert_eq!(refused_by([build_of(&newer)]), Some(text));
}

#[test]
fn versions_are_compared_as_numbers() {
    let release = |name: &str| Release::of(runtime_fingerprint_of_version(name)).unwrap();
    let two_digits = release(&version(10));
    assert!(release(&version(9)).order < two_digits.order);
    let development = release(&format!("{}-dev", version(10)));
    assert_eq!(development.name, format!("{}-dev", version(10)));
    assert!(release(&version(9)).order < development.order);
    assert!(development.order < two_digits.order);
}

#[test]
fn the_same_version_with_another_build_is_named() {
    let other = RunMatBuild {
        catalog_fingerprint: Digest::sha256(b"another catalog"),
        ..driver_build()
    };
    let text = format!(
        "This run was sent with a different build of RunMat {} than the cluster has. \
         Install the same build on both.",
        env!("CARGO_PKG_VERSION")
    );
    assert_eq!(refused_by([other]), Some(text));
}

#[test]
fn a_version_that_is_not_found_is_not_guessed() {
    let mut required = crate::test_support::host_requirement();
    required.environment.runtime_fingerprint = Digest::sha256(b"an unknown runtime");
    let text = format!(
        "This run was sent with a different version of RunMat than the cluster has ({}). \
         Install the same version on both.",
        env!("CARGO_PKG_VERSION")
    );
    assert_eq!(refusal(&required, [driver_build()]), Some(text));
}

#[test]
fn one_worker_with_the_same_build_is_enough() {
    let (older, _) = an_older_cluster();
    assert_eq!(refused_by([driver_build()]), None);
    assert_eq!(refused_by([older, driver_build()]), None);
    assert_eq!(refused_by([]), None);
}
