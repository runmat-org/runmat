//! Original-host receiver and temporary-value lifetime for language settings.
//! These opaque Rust receivers are not snapshot structs exposed as MATLAB objects.
use super::{
    CustomSettingsGroup, CustomSettingsMutation, CustomSettingsSnapshot, PreferenceServiceError,
    RuntimeContext, RuntimeContextState, RuntimePreferenceService, SettingsReceiverIdentity,
};
use crate::execution::RootedValue;
use runmat_value::Value;
use std::rc::{Rc, Weak};
pub(crate) mod factory;
pub(crate) mod language;
pub(crate) mod validation;

#[cfg(test)]
mod tests;

struct TemporaryValue {
    host: Weak<dyn RuntimePreferenceService>,
    identity: SettingsReceiverIdentity,
    value: RootedValue,
}

#[derive(Default)]
pub(crate) struct SettingsSessionState {
    cleanup_registered: bool,
    retired: bool,
    revision: u64,
    temporary: Vec<TemporaryValue>,
    issued: Vec<language::IssuedSettingsReceiver>,
    validators: Vec<validation::ValidationEntry>,
}
impl SettingsSessionState {
    fn advance(&mut self) -> Result<(), PreferenceServiceError> {
        self.revision = self
            .revision
            .checked_add(1)
            .ok_or_else(|| invalid("settings temporary revision is exhausted"))?;
        Ok(())
    }
}
impl std::fmt::Debug for SettingsSessionState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SettingsSessionState")
            .field("retired", &self.retired)
            .field("temporary_values", &self.temporary.len())
            .finish()
    }
}

/// The selected service is retained; the issuing session is only weakly held.
/// Private identity cannot be reconstructed from public object properties.
#[derive(Clone)]
pub struct SettingsReceiver {
    session: Weak<RuntimeContextState>,
    host: Rc<dyn RuntimePreferenceService>,
    identity: SettingsReceiverIdentity,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SettingsReceiverKind {
    Group,
    Setting,
}
impl std::fmt::Debug for SettingsReceiver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SettingsReceiver")
            .field("identity", &self.identity)
            .finish_non_exhaustive()
    }
}
enum Node<'a> {
    Group(&'a CustomSettingsGroup),
    Setting(&'a super::CustomSetting),
}
fn installed_setting<'a>(
    snapshot: &'a CustomSettingsSnapshot,
    parent: &[String],
    name: &str,
) -> Option<&'a super::CustomSetting> {
    let mut group = &snapshot.root;
    for segment in parent {
        group = group.groups.get(segment)?;
    }
    group.settings.get(name)
}
/// Personal and installation values, groups and settings are kept for later runs.
fn admit_kept(runtime: &RuntimeContext) -> Result<(), PreferenceServiceError> {
    super::outside_effects::admit_kept_setting(runtime, "settings")
        .map_err(PreferenceServiceError::Validation)
}
fn invalid(message: &str) -> PreferenceServiceError {
    PreferenceServiceError::InvalidTransaction(message.into())
}
fn resolve<'a>(
    snapshot: &'a CustomSettingsSnapshot,
    identity: &SettingsReceiverIdentity,
) -> Result<Node<'a>, PreferenceServiceError> {
    let (incarnation, path, name, expected) = match identity {
        SettingsReceiverIdentity::Root => return Ok(Node::Group(&snapshot.root)),
        SettingsReceiverIdentity::Group {
            incarnation,
            path,
            identity,
        } => (incarnation, path, None, identity),
        SettingsReceiverIdentity::Setting {
            incarnation,
            parent,
            name,
            identity,
        } => (incarnation, parent, Some(name), identity),
    };
    if snapshot.incarnation.as_ref() != Some(incarnation)
        && !(factory::is_factory_identity(*expected) && *incarnation == factory::INCARNATION)
    {
        return Err(invalid("settings receiver document was reset"));
    }
    let mut group = &snapshot.root;
    for part in path {
        group = group
            .groups
            .get(part)
            .ok_or_else(|| invalid("settings receiver group was removed"))?;
    }
    match name {
        Some(name) => {
            let setting = group
                .settings
                .get(name)
                .ok_or_else(|| invalid("settings receiver was removed"))?;
            if setting.identity != *expected {
                return Err(invalid("settings receiver was replaced"));
            }
            Ok(Node::Setting(setting))
        }
        None if group.identity == *expected => Ok(Node::Group(group)),
        None => Err(invalid("settings receiver group was replaced")),
    }
}
fn same_host(
    host: &Weak<dyn RuntimePreferenceService>,
    selected: &Rc<dyn RuntimePreferenceService>,
) -> bool {
    host.upgrade()
        .is_some_and(|host| Rc::ptr_eq(&host, selected))
}

impl SettingsReceiver {
    pub fn kind(&self) -> SettingsReceiverKind {
        match self.identity {
            SettingsReceiverIdentity::Root | SettingsReceiverIdentity::Group { .. } => {
                SettingsReceiverKind::Group
            }
            SettingsReceiverIdentity::Setting { .. } => SettingsReceiverKind::Setting,
        }
    }
    pub async fn root(runtime: &RuntimeContext) -> Result<Self, PreferenceServiceError> {
        super::preferences::settings::preflight(runtime)?;
        let host = runtime
            .service_ports()
            .preferences()
            .cloned()
            .ok_or(PreferenceServiceError::SettingsUnavailable)?;
        let receiver = Self {
            session: Rc::downgrade(runtime.state()),
            host,
            identity: SettingsReceiverIdentity::Root,
        };
        {
            let mut settings = runtime.state().settings.borrow_mut();
            if settings.retired {
                return Err(invalid("settings session was retired"));
            }
            if !settings.cleanup_registered {
                settings.cleanup_registered = true;
                let session = receiver.session.clone();
                runtime.register_session_resource_cleanup(move || {
                    if let Some(session) = session.upgrade() {
                        let retired = {
                            let mut settings = session.settings.borrow_mut();
                            settings.retired = true;
                            (
                                std::mem::take(&mut settings.temporary),
                                std::mem::take(&mut settings.issued),
                                std::mem::take(&mut settings.validators),
                            )
                        };
                        drop(retired);
                    }
                });
            }
        }
        receiver.snapshot(runtime).await?;
        Ok(receiver)
    }
    fn check(&self, runtime: &RuntimeContext) -> Result<(), PreferenceServiceError> {
        super::preferences::settings::preflight(runtime)?;
        if runtime.is_cancelled() {
            return Err(PreferenceServiceError::Execution(
                crate::execution::ExecutionServiceError::Cancelled,
            ));
        }
        let session = self
            .session
            .upgrade()
            .ok_or_else(|| invalid("settings receiver session expired"))?;
        if !Rc::ptr_eq(&session, runtime.state()) || session.settings.borrow().retired {
            return Err(invalid(
                "settings receiver belongs to another or retired session",
            ));
        }
        if !runtime
            .service_ports()
            .preferences()
            .is_some_and(|host| Rc::ptr_eq(host, &self.host))
        {
            return Err(invalid(
                "settings receiver belongs to another preference host",
            ));
        }
        Ok(())
    }
    async fn snapshot(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<CustomSettingsSnapshot, PreferenceServiceError> {
        loop {
            self.check(runtime)?;
            let revision = runtime.state().settings.borrow().revision;
            let mut snapshot = self.host.custom_settings(runtime.clone()).await?;
            factory::overlay(&mut snapshot);
            self.check(runtime)?;
            // A temporary edit during host I/O could otherwise combine an old
            // personal value with a new overlay that never existed together.
            if runtime.state().settings.borrow().revision != revision {
                continue;
            }
            let retired = {
                let mut settings = runtime.state().settings.borrow_mut();
                let mut retired = Vec::new();
                if settings.temporary.iter().any(|entry| {
                    entry.host.strong_count() == 0
                        || (same_host(&entry.host, &self.host)
                            && resolve(&snapshot, &entry.identity).is_err())
                }) {
                    settings.advance()?;
                }
                let mut index = 0;
                while index < settings.temporary.len() {
                    let entry = &settings.temporary[index];
                    if entry.host.strong_count() == 0
                        || (same_host(&entry.host, &self.host)
                            && resolve(&snapshot, &entry.identity).is_err())
                    {
                        retired.push(settings.temporary.swap_remove(index));
                    } else {
                        index += 1;
                    }
                }
                let mut validators = Vec::new();
                let mut index = 0;
                while index < settings.validators.len() {
                    let entry = &settings.validators[index];
                    if entry.host.strong_count() == 0
                        || (same_host(&entry.host, &self.host)
                            && resolve(&snapshot, &entry.identity).is_err())
                    {
                        validators.push(settings.validators.swap_remove(index));
                    } else {
                        index += 1;
                    }
                }
                (retired, validators)
            };
            drop(retired);
            resolve(&snapshot, &self.identity)?;
            return Ok(snapshot);
        }
    }
    pub async fn child(
        &self,
        runtime: &RuntimeContext,
        name: &str,
    ) -> Result<Self, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        let Node::Group(group) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("settings child lookup requires a group"));
        };
        let mut path = match &self.identity {
            SettingsReceiverIdentity::Root => vec![],
            SettingsReceiverIdentity::Group { path, .. } => path.clone(),
            _ => unreachable!(),
        };
        let child_identity = group
            .groups
            .get(name)
            .map(|child| child.identity)
            .or_else(|| group.settings.get(name).map(|setting| setting.identity));
        let incarnation = match child_identity {
            Some(identity) if factory::is_factory_identity(identity) => factory::INCARNATION,
            _ => snapshot
                .incarnation
                .ok_or_else(|| invalid("settings child has no authoritative incarnation"))?,
        };
        let identity = if let Some(child) = group.groups.get(name) {
            path.push(name.to_owned());
            SettingsReceiverIdentity::Group {
                incarnation,
                path,
                identity: child.identity,
            }
        } else if let Some(setting) = group.settings.get(name) {
            SettingsReceiverIdentity::Setting {
                incarnation,
                parent: path,
                name: name.to_owned(),
                identity: setting.identity,
            }
        } else {
            return Err(invalid("settings child does not exist"));
        };
        Ok(Self {
            session: self.session.clone(),
            host: self.host.clone(),
            identity,
        })
    }
    /// Visible children of a group in creation order. Hidden children stay
    /// reachable by exact name but are not listed.
    pub async fn visible_children(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Vec<(String, SettingsReceiverKind)>, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        let Node::Group(group) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("settings children require a group"));
        };
        // Creation order, as in the reference's root display (mysettings,
        // then mytest): identities come from one monotonic document sequence.
        let mut children = group
            .groups
            .iter()
            .filter(|(_, child)| !child.hidden)
            .map(|(name, child)| (child.identity, name.clone(), SettingsReceiverKind::Group))
            .chain(
                group
                    .settings
                    .iter()
                    .filter(|(_, setting)| !setting.hidden)
                    .map(|(name, setting)| {
                        (
                            setting.identity,
                            name.clone(),
                            SettingsReceiverKind::Setting,
                        )
                    }),
            )
            .collect::<Vec<_>>();
        // Product (factory) groups come first, as `matlab` does in the
        // reference's root display, then custom nodes in creation order.
        children
            .sort_by_key(|(identity, _, _)| (!factory::is_factory_identity(*identity), *identity));
        Ok(children
            .into_iter()
            .map(|(_, name, kind)| (name, kind))
            .collect())
    }
    pub async fn has_group(
        &self,
        runtime: &RuntimeContext,
        name: &str,
    ) -> Result<bool, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        let Node::Group(group) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("group lookup requires a SettingsGroup receiver"));
        };
        Ok(group.groups.contains_key(name))
    }
    pub async fn has_setting(
        &self,
        runtime: &RuntimeContext,
        name: &str,
    ) -> Result<bool, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        let Node::Group(group) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("setting lookup requires a SettingsGroup receiver"));
        };
        Ok(group.settings.contains_key(name))
    }
    /// The host's definitive commit result is returned unchanged. A later
    /// cancellation/revocation must not be reported as evidence of rollback.
    pub fn mutate<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        mutation: CustomSettingsMutation,
    ) -> futures::future::LocalBoxFuture<'a, Result<(), PreferenceServiceError>> {
        let mutation = self.mutate_with_receipt(runtime, mutation);
        Box::pin(async move { mutation.await.map(|_| ()) })
    }
    pub(crate) fn mutate_with_receipt<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        mutation: CustomSettingsMutation,
    ) -> futures::future::LocalBoxFuture<
        'a,
        Result<super::SettingsMutationReceipt, PreferenceServiceError>,
    > {
        self.mutate_with_selected_validator(runtime, mutation, None)
    }
    pub(crate) fn mutate_with_selected_validator<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        mutation: CustomSettingsMutation,
        selected: Option<Rc<validation::SettingsValidator>>,
    ) -> futures::future::LocalBoxFuture<
        'a,
        Result<super::SettingsMutationReceipt, PreferenceServiceError>,
    > {
        let roots = self
            .check(runtime)
            .and_then(|_| admit_kept(runtime))
            .and_then(|_| {
                let definition = match &mutation {
                    CustomSettingsMutation::AddGroup { validation_function, .. }
                    | CustomSettingsMutation::AddSetting { validation_function, .. } => validation_function.as_deref(),
                    _ => None,
                };
                if let Some(function) = definition {
                    if selected.as_ref().is_none_or(|selected| selected.name() != function) {
                        return Err(invalid("creating a validation definition requires its supplied selected function handle"));
                    }
                }
                super::preferences::settings::roots(runtime, &mutation)
            });
        let captured = if roots.is_ok() {
            self.capture_validators(runtime, selected.clone())
        } else {
            validation::CapturedValidators::default()
        };
        let installs_validator = matches!(
            &mutation,
            CustomSettingsMutation::AddSetting {
                validation_function: Some(_),
                ..
            } | CustomSettingsMutation::AddGroup {
                validation_function: Some(_),
                ..
            }
        );
        Box::pin(async move {
            let _roots = roots?;
            self.check(runtime)?;
            match &mutation {
                CustomSettingsMutation::SetPersonalValue {
                    parent,
                    name,
                    value,
                } if factory::is_factory_setting(parent, name) => {
                    self.set_factory_personal(runtime, Some(value.clone()))
                        .await?;
                    return Ok(super::SettingsMutationReceipt::default());
                }
                CustomSettingsMutation::ClearPersonalValue { parent, name }
                    if factory::is_factory_setting(parent, name) =>
                {
                    self.set_factory_personal(runtime, None).await?;
                    return Ok(super::SettingsMutationReceipt::default());
                }
                CustomSettingsMutation::AddGroup { parent, name, .. }
                | CustomSettingsMutation::AddSetting { parent, name, .. }
                | CustomSettingsMutation::RemoveGroup { parent, name }
                | CustomSettingsMutation::RemoveSetting { parent, name } => {
                    let mut target = parent.clone();
                    target.push(name.clone());
                    if factory::is_factory_group(parent)
                        || factory::is_factory_group(&target)
                        || factory::is_factory_setting(parent, name)
                    {
                        return Err(invalid(
                            "product settings groups cannot be added to or removed",
                        ));
                    }
                }
                _ => {}
            }
            let prepared = self
                .prepare_validated_mutation(runtime, &mutation, &captured)
                .await?;
            let receipt = match prepared {
                Some(prepared) => {
                    self.host
                        .commit_prepared_custom_settings(
                            runtime.clone(),
                            self.identity.clone(),
                            prepared,
                        )
                        .await?
                }
                None => {
                    self.host
                        .mutate_custom_settings_checked(
                            runtime.clone(),
                            self.identity.clone(),
                            mutation,
                        )
                        .await?
                }
            };
            // Retire precisely the removed identities, never a path that a
            // concurrent writer may already have recreated. Drop roots outside
            // the session borrow. This follows definitive commit observation.
            let retired = {
                let mut settings = runtime.state().settings.borrow_mut();
                let mut retired = Vec::new();
                let mut index = 0;
                while index < settings.temporary.len() {
                    let entry = &settings.temporary[index];
                    if same_host(&entry.host, &self.host)
                        && receipt.removed.contains(&entry.identity)
                    {
                        retired.push(settings.temporary.remove(index));
                    } else {
                        index += 1;
                    }
                }
                if !retired.is_empty() {
                    // Invalidate in-flight overlay snapshots without creating
                    // a post-commit failure. Exhaustion retires authority so an
                    // observer cannot accept an unchanged maximum revision.
                    if let Some(revision) = settings.revision.checked_add(1) {
                        settings.revision = revision;
                    } else {
                        settings.retired = true;
                    }
                }
                let mut validators = Vec::new();
                let mut index = 0;
                while index < settings.validators.len() {
                    let entry = &settings.validators[index];
                    if same_host(&entry.host, &self.host)
                        && receipt.removed.contains(&entry.identity)
                    {
                        validators.push(settings.validators.swap_remove(index));
                    } else {
                        index += 1;
                    }
                }
                if !settings.retired && installs_validator {
                    if let (Some(identity), Some(validator)) = (&receipt.created, selected) {
                        settings.validators.push(validation::ValidationEntry {
                            host: Rc::downgrade(&self.host),
                            identity: identity.clone(),
                            validator,
                        });
                    }
                }
                (retired, validators)
            };
            drop(retired);
            Ok(receipt)
        })
    }
    pub(crate) fn created_receiver(
        &self,
        receipt: super::SettingsMutationReceipt,
    ) -> Result<Self, PreferenceServiceError> {
        let identity = receipt
            .created
            .ok_or_else(|| invalid("settings transaction did not create a receiver"))?;
        Ok(Self {
            session: self.session.clone(),
            host: self.host.clone(),
            identity,
        })
    }
    pub async fn temporary(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<RootedValue>, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        if !matches!(resolve(&snapshot, &self.identity)?, Node::Setting(_)) {
            return Err(invalid("temporary values require a setting"));
        }
        Ok(runtime
            .state()
            .settings
            .borrow()
            .temporary
            .iter()
            .find(|entry| same_host(&entry.host, &self.host) && entry.identity == self.identity)
            .map(|entry| entry.value.clone()))
    }
    pub async fn personal(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<RootedValue>, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        let Node::Setting(setting) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("personal values require a setting"));
        };
        setting
            .personal_value
            .as_ref()
            .map(|value| {
                RootedValue::in_optional_context(value.clone(), Some(runtime))
                    .map_err(PreferenceServiceError::Storage)
            })
            .transpose()
    }
    /// The installation layer lives in the installation-scoped settings
    /// document (`RuntimeServicePorts::installation_settings`), keyed by the
    /// same group/setting path. Its custom tree stores each installation value
    /// in the mirrored setting's stored value slot. A host without an
    /// installation document has no installation values.
    pub async fn installation(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<RootedValue>, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        if !matches!(resolve(&snapshot, &self.identity)?, Node::Setting(_)) {
            return Err(invalid("installation values require a setting"));
        }
        let Some(installed) = self.installation_snapshot(runtime).await? else {
            return Ok(None);
        };
        let (parent, name) = self.setting_names()?;
        installed_setting(&installed, &parent, &name)
            .and_then(|setting| setting.personal_value.as_ref())
            .map(|value| {
                RootedValue::in_optional_context(value.clone(), Some(runtime))
                    .map_err(PreferenceServiceError::Storage)
            })
            .transpose()
    }
    async fn installation_snapshot(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<CustomSettingsSnapshot>, PreferenceServiceError> {
        let Some(host) = runtime.service_ports().installation_settings().cloned() else {
            return Ok(None);
        };
        match host.custom_settings(runtime.clone()).await {
            Ok(snapshot) => Ok(Some(snapshot)),
            Err(PreferenceServiceError::SettingsUnavailable) => Ok(None),
            Err(error) => Err(error),
        }
    }
    fn setting_names(&self) -> Result<(Vec<String>, String), PreferenceServiceError> {
        match &self.identity {
            SettingsReceiverIdentity::Setting { parent, name, .. } => {
                Ok((parent.clone(), name.clone()))
            }
            _ => Err(invalid("installation values require a setting")),
        }
    }
    /// Validate with the setting's validator, then write the installation
    /// document. Missing mirror groups and the mirror setting are created in
    /// that document; they carry no validator or display metadata of their own.
    pub fn set_installation<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        value: RootedValue,
    ) -> futures::future::LocalBoxFuture<'a, Result<(), PreferenceServiceError>> {
        let checked = self.check(runtime).and_then(|_| admit_kept(runtime));
        let captured = if checked.is_ok() {
            self.capture_validators(runtime, None)
        } else {
            validation::CapturedValidators::default()
        };
        Box::pin(async move {
            checked?;
            let host = runtime
                .service_ports()
                .installation_settings()
                .cloned()
                .ok_or(PreferenceServiceError::InstallationSettingsUnwritable)?;
            self.validate_candidate(runtime, &value, &captured, false)
                .await?;
            let (parent, name) = self.setting_names()?;
            let installed = host.custom_settings(runtime.clone()).await?;
            let mut group = Some(&installed.root);
            let mut prefix = Vec::with_capacity(parent.len());
            for segment in &parent {
                group = group.and_then(|group| group.groups.get(segment));
                if group.is_none() {
                    host.mutate_custom_settings(
                        runtime.clone(),
                        CustomSettingsMutation::AddGroup {
                            parent: prefix.clone(),
                            name: segment.clone(),
                            hidden: false,
                            validation_function: None,
                        },
                    )
                    .await?;
                }
                prefix.push(segment.clone());
            }
            let exists = group.is_some_and(|group| group.settings.contains_key(&name));
            let mutation = if exists {
                CustomSettingsMutation::SetPersonalValue {
                    parent,
                    name,
                    value: value.value().clone(),
                }
            } else {
                CustomSettingsMutation::AddSetting {
                    parent,
                    name,
                    hidden: false,
                    read_only: false,
                    personal_value: Some(value.value().clone()),
                    validation_function: None,
                }
            };
            host.mutate_custom_settings(runtime.clone(), mutation)
                .await?;
            self.changed(runtime).await
        })
    }
    /// The reference requires an existing, writable installation value.
    pub async fn clear_installation(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<(), PreferenceServiceError> {
        admit_kept(runtime)?;
        if self.installation(runtime).await?.is_none() {
            return Err(invalid("setting has no installation value"));
        }
        let host = runtime
            .service_ports()
            .installation_settings()
            .cloned()
            .ok_or(PreferenceServiceError::InstallationSettingsUnwritable)?;
        let (parent, name) = self.setting_names()?;
        host.mutate_custom_settings(
            runtime.clone(),
            CustomSettingsMutation::ClearPersonalValue { parent, name },
        )
        .await?;
        self.changed(runtime).await
    }
    /// Query the same live layer owner without cloning a selected value into
    /// a second output. Snapshot acquisition fences temporary-overlay changes.
    pub async fn has_active_value(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<bool, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        let Node::Setting(setting) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("active values require a setting"));
        };
        let temporary = runtime
            .state()
            .settings
            .borrow()
            .temporary
            .iter()
            .any(|entry| same_host(&entry.host, &self.host) && entry.identity == self.identity);
        if temporary || setting.personal_value.is_some() {
            return Ok(true);
        }
        if self.installation(runtime).await?.is_some() {
            return Ok(true);
        }
        Ok(self.factory(runtime).await?.is_some())
    }
    pub async fn active(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<RootedValue>, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        let Node::Setting(setting) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("active values require a setting"));
        };
        if let Some(value) = runtime
            .state()
            .settings
            .borrow()
            .temporary
            .iter()
            .find(|entry| same_host(&entry.host, &self.host) && entry.identity == self.identity)
            .map(|entry| entry.value.clone())
        {
            return Ok(Some(value));
        }
        if let Some(value) = &setting.personal_value {
            return RootedValue::in_optional_context(value.clone(), Some(runtime))
                .map(Some)
                .map_err(PreferenceServiceError::Storage);
        }
        if let Some(value) = self.installation(runtime).await? {
            return Ok(Some(value));
        }
        self.factory(runtime).await
    }
    /// FactoryValue: the documented value of a product (`matlab.*`) setting.
    /// Custom settings have none.
    pub async fn factory(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<Option<RootedValue>, PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        if !matches!(resolve(&snapshot, &self.identity)?, Node::Setting(_)) {
            return Err(invalid("factory values require a setting"));
        }
        let Some((parent, name)) = self.factory_setting_path() else {
            return Ok(None);
        };
        factory::factory_value(&parent, &name)
            .map(|value| {
                RootedValue::in_optional_context(value, Some(runtime))
                    .map_err(PreferenceServiceError::Storage)
            })
            .transpose()
    }
    /// Apply a factory setting's new ActiveValue to the owner it drives.
    async fn changed(&self, runtime: &RuntimeContext) -> Result<(), PreferenceServiceError> {
        match self.factory_setting_path() {
            Some((parent, name)) => factory::apply_effect(runtime, &parent, &name).await,
            None => Ok(()),
        }
    }
    /// Personal values of product settings live at the same path in the
    /// personal document; missing groups and the setting are created there.
    async fn set_factory_personal(
        &self,
        runtime: &RuntimeContext,
        value: Option<Value>,
    ) -> Result<(), PreferenceServiceError> {
        let (parent, name) = self.setting_names()?;
        let stored = self.host.custom_settings(runtime.clone()).await?;
        let mut group = Some(&stored.root);
        for segment in &parent {
            group = group.and_then(|group| group.groups.get(segment));
        }
        let exists = group.is_some_and(|group| group.settings.contains_key(&name));
        let Some(value) = value else {
            if !exists || self.personal(runtime).await?.is_none() {
                return Err(invalid("setting has no personal value"));
            }
            self.host
                .mutate_custom_settings(
                    runtime.clone(),
                    CustomSettingsMutation::ClearPersonalValue { parent, name },
                )
                .await?;
            return self.changed(runtime).await;
        };
        let rooted = RootedValue::in_optional_context(value.clone(), Some(runtime))
            .map_err(PreferenceServiceError::Storage)?;
        self.validate_candidate(
            runtime,
            &rooted,
            &validation::CapturedValidators::default(),
            true,
        )
        .await?;
        let mut group = Some(&stored.root);
        let mut prefix = Vec::with_capacity(parent.len());
        for segment in &parent {
            group = group.and_then(|group| group.groups.get(segment));
            if group.is_none() {
                self.host
                    .mutate_custom_settings(
                        runtime.clone(),
                        CustomSettingsMutation::AddGroup {
                            parent: prefix.clone(),
                            name: segment.clone(),
                            hidden: false,
                            validation_function: None,
                        },
                    )
                    .await?;
            }
            prefix.push(segment.clone());
        }
        let mutation = if exists {
            CustomSettingsMutation::SetPersonalValue {
                parent,
                name,
                value,
            }
        } else {
            CustomSettingsMutation::AddSetting {
                parent,
                name,
                hidden: false,
                read_only: false,
                personal_value: Some(value),
                validation_function: None,
            }
        };
        self.host
            .mutate_custom_settings(runtime.clone(), mutation)
            .await?;
        self.changed(runtime).await
    }
    pub fn set_temporary<'a>(
        &'a self,
        runtime: &'a RuntimeContext,
        value: RootedValue,
    ) -> futures::future::LocalBoxFuture<'a, Result<(), PreferenceServiceError>> {
        let checked = self.check(runtime);
        let captured = if checked.is_ok() {
            self.capture_validators(runtime, None)
        } else {
            validation::CapturedValidators::default()
        };
        Box::pin(async move {
            checked?;
            self.check(runtime)?;
            self.validate_candidate(runtime, &value, &captured, true)
                .await?;
            let retired = {
                let mut settings = runtime.state().settings.borrow_mut();
                settings.advance()?;
                if let Some(entry) = settings.temporary.iter_mut().find(|entry| {
                    same_host(&entry.host, &self.host) && entry.identity == self.identity
                }) {
                    Some(std::mem::replace(&mut entry.value, value))
                } else {
                    settings.temporary.push(TemporaryValue {
                        host: Rc::downgrade(&self.host),
                        identity: self.identity.clone(),
                        value,
                    });
                    None
                }
            };
            drop(retired);
            self.changed(runtime).await
        })
    }
    /// Validate one proposed layer value with the setting's effective
    /// validator, exactly as an assignment does, without publishing it.
    /// Temporary and personal layers honour ReadOnly; the installation layer
    /// does not (the reference restricts only personal and temporary values).
    async fn validate_candidate(
        &self,
        runtime: &RuntimeContext,
        value: &RootedValue,
        captured: &validation::CapturedValidators,
        reject_read_only: bool,
    ) -> Result<(), PreferenceServiceError> {
        let mut budget = runtime.cpu_cooperation();
        // Restrict this checkpoint to the existing validated value subset,
        // but retain the original rooted Value; never persist this encoding.
        let payload =
            super::preferences::encode_selected_preference(value.value(), &mut budget, runtime)
                .await?;
        let snapshot = self.snapshot(runtime).await?;
        let Node::Setting(setting) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("setting values require a setting"));
        };
        if reject_read_only && setting.read_only {
            return Err(invalid("setting is read-only"));
        }
        if let Some((parent, name)) = self.factory_setting_path() {
            return factory::validate(&parent, &name, value.value());
        }
        let recipe = self.effective_validation(&snapshot)?;
        captured.check_recipe(recipe.as_ref())?;
        if let Some(recipe) = &recipe {
            let validator = self.validator_for_recipe(runtime, recipe, captured).await?;
            let current = self.snapshot(runtime).await?;
            if self.effective_validation(&current)?.as_ref() != Some(recipe) {
                return Err(invalid(
                    "settings validation recipe changed during source selection",
                ));
            }
            validator.validate_payload(self, runtime, &payload).await?;
            let after =
                super::preferences::encode_selected_preference(value.value(), &mut budget, runtime)
                    .await?;
            if after != payload {
                return Err(invalid("settings candidate changed during validation"));
            }
            let current = self.snapshot(runtime).await?;
            let Node::Setting(setting) = resolve(&current, &self.identity)? else {
                return Err(invalid("validation requires a setting"));
            };
            if self.effective_validation(&current)?.as_ref() != Some(recipe)
                || (reject_read_only && setting.read_only)
            {
                return Err(invalid(
                    "settings validation contract changed during callback",
                ));
            }
        }
        Ok(())
    }
    pub async fn clear_temporary(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<(), PreferenceServiceError> {
        let snapshot = self.snapshot(runtime).await?;
        let Node::Setting(setting) = resolve(&snapshot, &self.identity)? else {
            return Err(invalid("temporary values require a setting"));
        };
        if setting.read_only {
            return Err(invalid("setting is read-only"));
        }
        let retired = {
            let mut settings = runtime.state().settings.borrow_mut();
            let index = settings
                .temporary
                .iter()
                .position(|entry| {
                    same_host(&entry.host, &self.host) && entry.identity == self.identity
                })
                .ok_or_else(|| invalid("setting has no temporary value"))?;
            settings.advance()?;
            settings.temporary.remove(index)
        };
        drop(retired);
        self.changed(runtime).await
    }
}
