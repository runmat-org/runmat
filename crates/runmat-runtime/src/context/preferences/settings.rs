//! Typed custom-settings data owned by the existing preference transaction.
//! These DTOs are not language SettingsGroup/Setting objects or session state.
use super::{PreferenceServiceError, RuntimeContext};
use runmat_execution::value::ValuePayload;
use runmat_value::Value;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomSetting<V = Value> {
    /// Persistent receiver identity; deleting/recreating a name never reuses it.
    pub identity: u64,
    pub hidden: bool,
    pub read_only: bool,
    pub personal_value: Option<V>,
    /// Inert named-path recipe. Executable authority remains session-owned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_function: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomSettingsGroup<V = Value> {
    /// Zero denotes the root, never a user-created group or setting.
    pub identity: u64,
    pub hidden: bool,
    /// Default validator recipe; execution authority belongs to this group's session.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_function: Option<String>,
    pub groups: BTreeMap<String, CustomSettingsGroup<V>>,
    pub settings: BTreeMap<String, CustomSetting<V>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CustomSettingsSnapshot {
    pub incarnation: Option<[u8; 16]>,
    pub root: CustomSettingsGroup,
}
impl CustomSettingsSnapshot {
    pub(super) fn empty() -> Self {
        Self {
            incarnation: None,
            root: CustomSettingsGroup::default(),
        }
    }
}

/// Original receiver authority to compare inside the host's locked transaction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SettingsReceiverIdentity {
    Root,
    Group {
        incarnation: [u8; 16],
        path: Vec<String>,
        identity: u64,
    },
    Setting {
        incarnation: [u8; 16],
        parent: Vec<String>,
        name: String,
        identity: u64,
    },
}

/// Authoritative identities from the transaction that actually committed.
/// These are host receipts, never language object properties or wire values.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SettingsMutationReceipt {
    pub created: Option<SettingsReceiverIdentity>,
    pub removed: Vec<SettingsReceiverIdentity>,
}

/// Encoded candidate and successful validation receipt from the language owner.
/// Hosts commit this candidate without re-encoding a callback-visible Value.
/// This transport is deliberately not serializable or publicly constructible.
pub struct PreparedSettingsMutation {
    pub(in crate::context) mutation: CustomSettingsMutation<ValuePayload>,
    pub(in crate::context) proof: Option<SettingsValidationProof>,
}
pub(in crate::context) struct SettingsValidationProof {
    pub(in crate::context) function: String,
    pub(in crate::context) owner: Option<SettingsReceiverIdentity>,
    pub(in crate::context) value: ValuePayload,
}
/// The defining node is part of the checked receipt. Equal display names in a
/// removed/recreated ancestor cannot authorize a candidate validated earlier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::context) struct SettingsValidationRecipe {
    pub(in crate::context) function: String,
    /// None is the explicit validator supplied for a not-yet-created setting.
    pub(in crate::context) owner: Option<SettingsReceiverIdentity>,
}

pub(in crate::context) fn effective_validation<V>(
    root: &CustomSettingsGroup<V>,
    incarnation: Option<[u8; 16]>,
    parent: &[String],
    existing_setting: Option<&str>,
    proposed_function: Option<&str>,
) -> Result<Option<SettingsValidationRecipe>, String> {
    let mut group = root;
    let mut inherited = None;
    for (index, part) in parent.iter().enumerate() {
        group = group
            .groups
            .get(part)
            .ok_or_else(|| "settings parent was removed".to_string())?;
        if let Some(function) = &group.validation_function {
            inherited = Some((function, index, group.identity));
        }
    }
    if let Some(name) = existing_setting {
        let setting = group
            .settings
            .get(name)
            .ok_or_else(|| "setting was removed".to_string())?;
        if let Some(function) = &setting.validation_function {
            return Ok(Some(SettingsValidationRecipe {
                function: function.clone(),
                owner: Some(SettingsReceiverIdentity::Setting {
                    incarnation: incarnation
                        .ok_or_else(|| "settings document has no incarnation".to_string())?,
                    parent: parent.to_vec(),
                    name: name.to_owned(),
                    identity: setting.identity,
                }),
            }));
        }
    } else if let Some(function) = proposed_function {
        return Ok(Some(SettingsValidationRecipe {
            function: function.to_owned(),
            owner: None,
        }));
    }
    inherited
        .map(|(function, index, identity)| {
            // The custom-group reference establishes immediate defaults. The
            // factory-group reference separately documents recursive inheritance;
            // do not infer that custom R2026a contract from a different class.
            if index + 1 != parent.len() {
                return Err(
                    "nested custom-group default validation requires R2026a qualification"
                        .to_string(),
                );
            }
            Ok(SettingsValidationRecipe {
                function: function.clone(),
                owner: Some(SettingsReceiverIdentity::Group {
                    incarnation: incarnation
                        .ok_or_else(|| "settings document has no incarnation".to_string())?,
                    path: parent[..=index].to_vec(),
                    identity,
                }),
            })
        })
        .transpose()
}
pub(in crate::context) fn mutation_validation<V, M>(
    root: &CustomSettingsGroup<V>,
    incarnation: Option<[u8; 16]>,
    mutation: &CustomSettingsMutation<M>,
) -> Result<Option<SettingsValidationRecipe>, String> {
    match mutation {
        CustomSettingsMutation::AddSetting {
            parent,
            validation_function,
            ..
        } => effective_validation(
            root,
            incarnation,
            parent,
            None,
            validation_function.as_deref(),
        ),
        CustomSettingsMutation::SetPersonalValue { parent, name, .. }
        | CustomSettingsMutation::ClearPersonalValue { parent, name } => {
            effective_validation(root, incarnation, parent, Some(name), None)
        }
        _ => Ok(None),
    }
}
impl PreparedSettingsMutation {
    pub fn mutation(&self) -> &CustomSettingsMutation<ValuePayload> {
        &self.mutation
    }
}
impl SettingsReceiverIdentity {
    pub(in crate::context) fn matches_operation<V>(
        &self,
        mutation: &CustomSettingsMutation<V>,
    ) -> Result<(), String> {
        use CustomSettingsMutation::*;
        let valid = match (self, mutation) {
            (
                Self::Root,
                AddGroup { parent, .. }
                | RemoveGroup { parent, .. }
                | AddSetting { parent, .. }
                | RemoveSetting { parent, .. },
            ) => parent.is_empty(),
            (
                Self::Group { path, .. },
                AddGroup { parent, .. }
                | RemoveGroup { parent, .. }
                | AddSetting { parent, .. }
                | RemoveSetting { parent, .. },
            ) => path == parent,
            (
                Self::Setting {
                    parent: expected_parent,
                    name: expected_name,
                    ..
                },
                SetPersonalValue { parent, name, .. } | ClearPersonalValue { parent, name },
            ) => expected_parent == parent && expected_name == name,
            _ => false,
        };
        if valid {
            Ok(())
        } else {
            Err("settings mutation does not target its original receiver".into())
        }
    }
}

fn removed_identities<V>(
    incarnation: [u8; 16],
    path: &[String],
    group: &CustomSettingsGroup<V>,
    removed: &mut Vec<SettingsReceiverIdentity>,
) {
    removed.push(SettingsReceiverIdentity::Group {
        incarnation,
        path: path.to_vec(),
        identity: group.identity,
    });
    for (name, setting) in &group.settings {
        removed.push(SettingsReceiverIdentity::Setting {
            incarnation,
            parent: path.to_vec(),
            name: name.clone(),
            identity: setting.identity,
        });
    }
    for (name, child) in &group.groups {
        let mut child_path = path.to_vec();
        child_path.push(name.clone());
        removed_identities(incarnation, &child_path, child, removed);
    }
}
impl<V> Default for CustomSettingsGroup<V> {
    fn default() -> Self {
        Self {
            identity: 0,
            hidden: false,
            validation_function: None,
            groups: BTreeMap::new(),
            settings: BTreeMap::new(),
        }
    }
}

/// Paths contain exact individual names, never an ambiguous dotted encoding.
#[derive(Clone, Debug)]
pub enum CustomSettingsMutation<V = Value> {
    AddGroup {
        parent: Vec<String>,
        name: String,
        hidden: bool,
        validation_function: Option<String>,
    },
    RemoveGroup {
        parent: Vec<String>,
        name: String,
    },
    AddSetting {
        parent: Vec<String>,
        name: String,
        hidden: bool,
        read_only: bool,
        personal_value: Option<V>,
        validation_function: Option<String>,
    },
    RemoveSetting {
        parent: Vec<String>,
        name: String,
    },
    SetPersonalValue {
        parent: Vec<String>,
        name: String,
        value: V,
    },
    ClearPersonalValue {
        parent: Vec<String>,
        name: String,
    },
}

pub(in crate::context) fn preflight(
    runtime: &RuntimeContext,
) -> Result<(), PreferenceServiceError> {
    crate::context::host_allocation::require_unbounded_workspace(
        Some(runtime),
        "settings",
        "hierarchical settings transport requires an unrestricted workspace",
    )
    .map_err(PreferenceServiceError::Storage)
}
pub(in crate::context) fn roots(
    runtime: &RuntimeContext,
    mutation: &CustomSettingsMutation,
) -> Result<super::input_roots::PreferenceInputRoots, PreferenceServiceError> {
    preflight(runtime)?;
    let value = match mutation {
        CustomSettingsMutation::AddSetting { personal_value, .. } => personal_value.as_ref(),
        CustomSettingsMutation::SetPersonalValue { value, .. } => Some(value),
        _ => None,
    };
    let values: &[Value] = match value {
        Some(value) => std::slice::from_ref(value),
        None => &[],
    };
    super::input_roots::PreferenceInputRoots::for_values(values)
}
pub(in crate::context) async fn encode(
    mutation: &CustomSettingsMutation,
    budget: &mut crate::execution::CpuCooperationBudget,
    runtime: &RuntimeContext,
) -> Result<CustomSettingsMutation<ValuePayload>, PreferenceServiceError> {
    use CustomSettingsMutation::*;
    Ok(match mutation {
        AddGroup {
            parent,
            name,
            hidden,
            validation_function,
        } => AddGroup {
            parent: parent.clone(),
            name: name.clone(),
            hidden: *hidden,
            validation_function: validation_function.clone(),
        },
        RemoveGroup { parent, name } => RemoveGroup {
            parent: parent.clone(),
            name: name.clone(),
        },
        AddSetting {
            parent,
            name,
            hidden,
            read_only,
            personal_value,
            validation_function,
        } => AddSetting {
            parent: parent.clone(),
            name: name.clone(),
            hidden: *hidden,
            read_only: *read_only,
            personal_value: match personal_value {
                Some(value) => {
                    Some(super::encode_selected_preference(value, budget, runtime).await?)
                }
                None => None,
            },
            validation_function: validation_function.clone(),
        },
        RemoveSetting { parent, name } => RemoveSetting {
            parent: parent.clone(),
            name: name.clone(),
        },
        SetPersonalValue {
            parent,
            name,
            value,
        } => SetPersonalValue {
            parent: parent.clone(),
            name: name.clone(),
            value: super::encode_selected_preference(value, budget, runtime).await?,
        },
        ClearPersonalValue { parent, name } => ClearPersonalValue {
            parent: parent.clone(),
            name: name.clone(),
        },
    })
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct StoredSettings {
    version: u32,
    incarnation: [u8; 16],
    next_identity: u64,
    root: CustomSettingsGroup<ValuePayload>,
}
impl StoredSettings {
    pub(super) fn new() -> Result<Self, String> {
        let mut incarnation = [0; 16];
        getrandom::getrandom(&mut incarnation)
            .map_err(|error| format!("could not create settings incarnation: {error}"))?;
        if incarnation == [0; 16] {
            return Err("settings incarnation must not be zero".into());
        }
        Ok(Self {
            version: 1,
            incarnation,
            next_identity: 1,
            root: CustomSettingsGroup::default(),
        })
    }
}
pub(in crate::context) fn valid_name(name: &str) -> Result<(), String> {
    if name.is_empty()
        || [
            "addGroup",
            "addSetting",
            "removeGroup",
            "removeSetting",
            "hasGroup",
            "hasSetting",
        ]
        .contains(&name)
    {
        return Err(
            "settings names must be nonempty and must not shadow a supported SettingsGroup operation".into(),
        );
    }
    Ok(())
}

/// Exact recipe spelling for a bare function or package-qualified function.
/// This mirrors compiled identifier shape, including RunMat underscore starts;
/// source lookup and the selected callable still own declaration eligibility.
/// Never normalize a saved recipe into a different name or grant code authority.
pub(in crate::context) fn valid_validation_function_name(name: &str) -> bool {
    name.split('.').all(|segment| {
        let mut bytes = segment.bytes();
        bytes
            .next()
            .is_some_and(|first| first.is_ascii_alphabetic() || first == b'_')
            && bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    })
}
impl StoredSettings {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!(
                "unsupported hierarchical settings version {}",
                self.version
            ));
        }
        if self.incarnation == [0; 16] {
            return Err("settings incarnation must not be zero".into());
        }
        if self.root.identity != 0 || self.next_identity == 0 {
            return Err("invalid settings root or identity counter".into());
        }
        if self.root.validation_function.is_some() {
            return Err("the settings root cannot define a custom validation function".into());
        }
        let mut identities = std::collections::HashSet::new();
        let mut identity = |id| {
            if id == 0 || id >= self.next_identity || !identities.insert(id) {
                Err(
                    "settings receiver identities must be unique and precede the next identity"
                        .to_string(),
                )
            } else {
                Ok(())
            }
        };
        let mut pending = vec![&self.root];
        while let Some(group) = pending.pop() {
            if group
                .validation_function
                .as_ref()
                .is_some_and(|function| !valid_validation_function_name(function))
            {
                return Err("settings group validation function name is invalid".into());
            }
            for (name, child) in &group.groups {
                identity(child.identity)?;
                valid_name(name)?;
                if group.settings.contains_key(name) {
                    return Err("a settings group and setting share a name".into());
                }
                pending.push(child);
            }
            for (name, setting) in &group.settings {
                identity(setting.identity)?;
                valid_name(name)?;
                if let Some(function) = &setting.validation_function {
                    if !valid_validation_function_name(function) {
                        return Err("settings validation function name is invalid".into());
                    }
                }
                if setting.read_only && setting.personal_value.is_none() {
                    return Err("a read-only custom setting requires a personal value".into());
                }
                if let Some(value) = &setting.personal_value {
                    crate::execution::value_codec::validate_durable_payload(value)
                        .map_err(|error| error.to_string())?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn check_validation(
        &self,
        mutation: &CustomSettingsMutation<ValuePayload>,
        proof: Option<&SettingsValidationProof>,
    ) -> Result<(), String> {
        use CustomSettingsMutation::*;
        let (recipe, value) = match mutation {
            AddSetting {
                parent,
                validation_function,
                personal_value,
                ..
            } => (
                effective_validation(
                    &self.root,
                    Some(self.incarnation),
                    parent,
                    None,
                    validation_function.as_deref(),
                )?,
                personal_value.as_ref(),
            ),
            SetPersonalValue { parent, name, .. } | ClearPersonalValue { parent, name } => {
                let recipe = effective_validation(
                    &self.root,
                    Some(self.incarnation),
                    parent,
                    Some(name),
                    None,
                )?;
                if matches!(mutation, ClearPersonalValue { .. }) && recipe.is_some() {
                    return Err("clearing a validated setting's personal value requires qualified fallback semantics".into());
                }
                let value = match mutation {
                    SetPersonalValue { value, .. } => Some(value),
                    _ => None,
                };
                (recipe, value)
            }
            _ => (None, None),
        };
        match (recipe, value, proof) {
            (Some(recipe), Some(value), Some(proof))
                if proof.function == recipe.function
                    && proof.owner == recipe.owner
                    && &proof.value == value =>
            {
                Ok(())
            }
            (Some(_), Some(_), _) => {
                Err("settings candidate lacks its exact successful validation receipt".into())
            }
            (_, _, None) => Ok(()),
            _ => Err("settings validation receipt differs from its candidate".into()),
        }
    }
    pub(super) fn mutate(
        &mut self,
        mutation: CustomSettingsMutation<ValuePayload>,
    ) -> Result<SettingsMutationReceipt, String> {
        use CustomSettingsMutation::*;
        let mut receipt = SettingsMutationReceipt::default();
        let (parent, name) = match &mutation {
            AddGroup { parent, name, .. }
            | RemoveGroup { parent, name }
            | AddSetting { parent, name, .. }
            | RemoveSetting { parent, name }
            | SetPersonalValue { parent, name, .. }
            | ClearPersonalValue { parent, name } => (parent, name),
        };
        valid_name(name)?;
        let mut group = &mut self.root;
        for part in parent {
            group = group
                .groups
                .get_mut(part)
                .ok_or_else(|| "parent settings group does not exist".to_string())?;
        }
        match mutation {
            AddGroup {
                mut parent,
                name,
                hidden,
                validation_function,
            } => {
                if group.groups.contains_key(&name) || group.settings.contains_key(&name) {
                    return Err("settings name already exists".into());
                }
                let identity = self.next_identity;
                self.next_identity = identity
                    .checked_add(1)
                    .ok_or_else(|| "settings receiver identity is exhausted".to_string())?;
                parent.push(name.clone());
                receipt.created = Some(SettingsReceiverIdentity::Group {
                    incarnation: self.incarnation,
                    path: parent,
                    identity,
                });
                group.groups.insert(
                    name,
                    CustomSettingsGroup {
                        identity,
                        hidden,
                        validation_function,
                        ..CustomSettingsGroup::default()
                    },
                );
            }
            RemoveGroup { mut parent, name } => {
                let removed = group
                    .groups
                    .remove(&name)
                    .ok_or_else(|| "settings group does not exist".to_string())?;
                parent.push(name);
                removed_identities(self.incarnation, &parent, &removed, &mut receipt.removed);
            }
            AddSetting {
                parent,
                name,
                hidden,
                read_only,
                personal_value,
                validation_function,
            } => {
                if group.groups.contains_key(&name) || group.settings.contains_key(&name) {
                    return Err("settings name already exists".into());
                }
                if read_only && personal_value.is_none() {
                    return Err("a read-only custom setting requires a personal value".into());
                }
                let identity = self.next_identity;
                self.next_identity = identity
                    .checked_add(1)
                    .ok_or_else(|| "settings receiver identity is exhausted".to_string())?;
                receipt.created = Some(SettingsReceiverIdentity::Setting {
                    incarnation: self.incarnation,
                    parent,
                    name: name.clone(),
                    identity,
                });
                group.settings.insert(
                    name,
                    CustomSetting {
                        identity,
                        hidden,
                        read_only,
                        personal_value,
                        validation_function,
                    },
                );
            }
            RemoveSetting { parent, name } => {
                let removed = group
                    .settings
                    .remove(&name)
                    .ok_or_else(|| "setting does not exist".to_string())?;
                receipt.removed.push(SettingsReceiverIdentity::Setting {
                    incarnation: self.incarnation,
                    parent,
                    name,
                    identity: removed.identity,
                });
            }
            SetPersonalValue { name, value, .. } => {
                let setting = group
                    .settings
                    .get_mut(&name)
                    .ok_or_else(|| "setting does not exist".to_string())?;
                if setting.read_only {
                    return Err("setting is read-only".into());
                }
                setting.personal_value = Some(value);
            }
            ClearPersonalValue { name, .. } => {
                let setting = group
                    .settings
                    .get_mut(&name)
                    .ok_or_else(|| "setting does not exist".to_string())?;
                if setting.read_only {
                    return Err("setting is read-only".into());
                }
                if setting.personal_value.take().is_none() {
                    return Err("setting has no personal value".into());
                }
            }
        }
        Ok(receipt)
    }
    pub(super) fn check<V>(
        &self,
        expected: &SettingsReceiverIdentity,
        mutation: &CustomSettingsMutation<V>,
    ) -> Result<(), String> {
        expected.matches_operation(mutation)?;
        let (incarnation, path, setting, identity) = match expected {
            SettingsReceiverIdentity::Root => return Ok(()),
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
        if incarnation != &self.incarnation {
            return Err("settings receiver belongs to a retired document incarnation".into());
        }
        let mut group = &self.root;
        for part in path {
            group = group
                .groups
                .get(part)
                .ok_or_else(|| "settings receiver group was removed".to_string())?;
        }
        let current = if let Some(name) = setting {
            group.settings.get(name).map(|setting| setting.identity)
        } else {
            Some(group.identity)
        };
        if current != Some(*identity) {
            return Err("settings receiver was removed or replaced".into());
        }
        Ok(())
    }
    pub(super) async fn decode(
        &self,
        runtime: &RuntimeContext,
        budget: &mut crate::execution::CpuCooperationBudget,
    ) -> Result<CustomSettingsSnapshot, PreferenceServiceError> {
        fn group<'a>(
            source: &'a CustomSettingsGroup<ValuePayload>,
            runtime: &'a RuntimeContext,
            budget: &'a mut crate::execution::CpuCooperationBudget,
        ) -> futures::future::LocalBoxFuture<'a, Result<CustomSettingsGroup, PreferenceServiceError>>
        {
            Box::pin(async move {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(PreferenceServiceError::Execution)?;
                let mut result = CustomSettingsGroup {
                    identity: source.identity,
                    hidden: source.hidden,
                    validation_function: source.validation_function.clone(),
                    ..CustomSettingsGroup::default()
                };
                for (name, child) in &source.groups {
                    result
                        .groups
                        .insert(name.clone(), group(child, runtime, budget).await?);
                }
                for (name, setting) in &source.settings {
                    let personal_value = match &setting.personal_value {
                        Some(value) => {
                            Some(super::decode_selected_preference(value, budget, runtime).await?)
                        }
                        None => None,
                    };
                    result.settings.insert(
                        name.clone(),
                        CustomSetting {
                            identity: setting.identity,
                            hidden: setting.hidden,
                            read_only: setting.read_only,
                            personal_value,
                            validation_function: setting.validation_function.clone(),
                        },
                    );
                    budget
                        .checkpoint(1)
                        .await
                        .map_err(PreferenceServiceError::Execution)?;
                }
                Ok(result)
            })
        }
        Ok(CustomSettingsSnapshot {
            incarnation: Some(self.incarnation),
            root: group(&self.root, runtime, budget).await?,
        })
    }
}

pub(super) async fn snapshot(
    source: Option<&StoredSettings>,
    runtime: &RuntimeContext,
    budget: &mut crate::execution::CpuCooperationBudget,
) -> Result<CustomSettingsSnapshot, PreferenceServiceError> {
    match source {
        Some(source) => source.decode(runtime, budget).await,
        None => Ok(CustomSettingsSnapshot::empty()),
    }
}
