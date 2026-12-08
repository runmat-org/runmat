//! Explicit organization context. Absence and malformed context are distinct.
use anyhow::{Context as _, Result};
use uuid::Uuid;

use super::RemoteConfig;
use crate::ids::OrgId;

pub fn configured_public_org_id(
    config: &RemoteConfig,
    explicit: Option<Uuid>,
) -> Result<Option<OrgId>> {
    Ok(configured_org_uuid(config, explicit)?.map(OrgId::from_uuid))
}

pub(super) fn configured_org_uuid(
    config: &RemoteConfig,
    explicit: Option<Uuid>,
) -> Result<Option<Uuid>> {
    if explicit.is_some() {
        return Ok(explicit);
    }
    let environment = match std::env::var("RUNMAT_ORG_ID") {
        Ok(value) => Some(value),
        Err(std::env::VarError::NotPresent) => None,
        Err(error) => return Err(error).context("Invalid RUNMAT_ORG_ID"),
    };
    select_context(config, explicit, environment.as_deref())
}

/// What `runmat login` did with the saved organization and project.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SavedContext {
    /// The saved context (or the one given to login) stands.
    Kept,
    /// The sign-in moved to another server, whose organizations and projects are different.
    ClearedForServer,
    /// The new sign-in is not a member of the saved organization.
    ClearedForMembership,
}

/// Apply login's organization and project arguments to `config`. `membership` says whether the
/// new sign-in is a member of the saved organization; login checks it only when it keeps a saved
/// organization on the same server.
pub(super) fn settle_after_login(
    config: &mut RemoteConfig,
    server_changed: bool,
    org: Option<Uuid>,
    project: Option<Uuid>,
    membership: Option<bool>,
) -> SavedContext {
    let outcome = match org {
        Some(org) => {
            if server_changed || config.org_id != Some(org) {
                config.project_id = None;
            }
            config.org_id = Some(org);
            SavedContext::Kept
        }
        None if server_changed => {
            config.org_id = None;
            config.project_id = None;
            SavedContext::ClearedForServer
        }
        None if membership == Some(false) => {
            config.org_id = None;
            config.project_id = None;
            SavedContext::ClearedForMembership
        }
        None => SavedContext::Kept,
    };
    if let Some(project) = project {
        config.project_id = Some(project);
    }
    outcome
}

/// Whether the person behind `token` is a member of `org` on `server_url`.
pub(super) async fn is_member(server_url: &str, token: &str, org: Uuid) -> Result<bool> {
    let client = super::build_public_client(server_url, token)?;
    let wanted = OrgId::from_uuid(org);
    let mut cursor: Option<String> = None;
    loop {
        let page = client
            .list_orgs(cursor.as_deref(), Some(100))
            .await
            .map_err(super::map_public_error)?
            .into_inner();
        if page.items.iter().any(|item| item.id == wanted.as_str()) {
            return Ok(true);
        }
        match page.next_cursor {
            Some(next) if Some(&next) != cursor.as_ref() => cursor = Some(next),
            Some(_) => anyhow::bail!("Server returned a non-advancing organization cursor"),
            None => return Ok(false),
        }
    }
}

fn select_context(
    config: &RemoteConfig,
    explicit: Option<Uuid>,
    environment: Option<&str>,
) -> Result<Option<Uuid>> {
    if explicit.is_some() {
        return Ok(explicit);
    }
    match environment.filter(|value| !value.is_empty()) {
        Some(value) => super::parse_org_id_input(value)
            .map(Some)
            .context("Invalid RUNMAT_ORG_ID"),
        None => Ok(config.org_id),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved(org: u128, project: u128) -> RemoteConfig {
        RemoteConfig {
            org_id: Some(Uuid::from_u128(org)),
            project_id: Some(Uuid::from_u128(project)),
            ..Default::default()
        }
    }

    #[test]
    fn login_keeps_a_saved_organization_only_while_the_sign_in_can_use_it() {
        // Same server, still a member: organization and project stand.
        let mut config = saved(1, 2);
        assert_eq!(
            settle_after_login(&mut config, false, None, None, Some(true)),
            SavedContext::Kept
        );
        assert_eq!(config.org_id, Some(Uuid::from_u128(1)));
        assert_eq!(config.project_id, Some(Uuid::from_u128(2)));

        // Same server, no longer a member: both are cleared.
        let mut config = saved(1, 2);
        assert_eq!(
            settle_after_login(&mut config, false, None, None, Some(false)),
            SavedContext::ClearedForMembership
        );
        assert_eq!((config.org_id, config.project_id), (None, None));

        // Another server: its organizations differ, so both are cleared unchecked.
        let mut config = saved(1, 2);
        assert_eq!(
            settle_after_login(&mut config, true, None, None, None),
            SavedContext::ClearedForServer
        );
        assert_eq!((config.org_id, config.project_id), (None, None));
    }

    #[test]
    fn login_with_an_explicit_organization_replaces_the_saved_context() {
        // A different organization drops the old organization's project.
        let mut config = saved(1, 2);
        settle_after_login(&mut config, false, Some(Uuid::from_u128(3)), None, None);
        assert_eq!(
            (config.org_id, config.project_id),
            (Some(Uuid::from_u128(3)), None)
        );

        // The same organization keeps its project; an explicit project always wins.
        let mut config = saved(1, 2);
        settle_after_login(&mut config, false, Some(Uuid::from_u128(1)), None, None);
        assert_eq!(config.project_id, Some(Uuid::from_u128(2)));
        settle_after_login(
            &mut config,
            false,
            Some(Uuid::from_u128(1)),
            Some(Uuid::from_u128(4)),
            None,
        );
        assert_eq!(config.project_id, Some(Uuid::from_u128(4)));
    }

    #[test]
    fn explicit_environment_and_saved_context_preserve_precedence_and_errors() {
        let explicit = Uuid::from_u128(1);
        let environment = Uuid::from_u128(2);
        let saved = Uuid::from_u128(3);
        let config = RemoteConfig {
            org_id: Some(saved),
            ..Default::default()
        };
        assert_eq!(
            select_context(&config, Some(explicit), Some("invalid")).unwrap(),
            Some(explicit)
        );
        assert_eq!(
            select_context(&config, None, Some(OrgId::from_uuid(environment).as_str())).unwrap(),
            Some(environment)
        );
        assert_eq!(
            select_context(&config, None, Some("")).unwrap(),
            Some(saved)
        );
        assert!(select_context(&config, None, Some("invalid")).is_err());
        assert_eq!(
            select_context(&RemoteConfig::default(), None, None).unwrap(),
            None
        );
    }
}
