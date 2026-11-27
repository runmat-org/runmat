//! Factory layer for the documented R2026a product settings under `matlab.*`.
//!
//! The factory tree is a static base layer merged under the host's personal
//! settings document. Factory nodes carry identities from a reserved range
//! and a fixed incarnation, so their receivers survive the personal document
//! being created or reset. The personal document stores only the personal
//! values of factory settings, at the same group/setting path.
//!
//! Effects: `matlab.commandwindow.NumericFormat` and `DisplayLineSpacing` drive
//! the session's display format owner (the owner `format` sets), the
//! `matlab.general.matfile` settings choose `save` defaults, and the
//! `matlab.general.randomnumbers` settings define the generator that
//! `rng default` and session start select. `matlab.fonts` and `matlab.editor`
//! are host settings: RunMat publishes and validates them, and editors read
//! them through the settings port.

mod table;

use super::super::{CustomSetting, CustomSettingsGroup, CustomSettingsSnapshot};
use super::{SettingsReceiver, SettingsReceiverKind};
use crate::context::{PreferenceServiceError, RuntimeContext};
use crate::execution::RootedValue;
use runmat_value::{CharArray, DisplaySpacing, FormatMode, Tensor, Value};
use std::sync::OnceLock;

/// Identities at or above this value belong to factory nodes. Host documents
/// allocate identities from one counter starting at 1 and never reach it.
pub(crate) const IDENTITY_BASE: u64 = 1 << 62;
/// Receiver incarnation of every factory node, independent of the host document.
pub(crate) const INCARNATION: [u8; 16] = *b"runmat-factory/1";

#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    /// Logical scalar, or numeric 0/1.
    Logical,
    /// Real integer-valued numeric scalar in `[min, max]`.
    Integer { min: f64, max: f64 },
    /// Text scalar (character vector or string) equal to one of the choices.
    Choice(&'static [&'static str]),
    /// Any text scalar.
    Text,
    /// RGB triplet with components in [0,255].
    Rgb,
    /// RGB triplet in [0,255], optionally followed by alpha in [0,1].
    Color,
    /// 1-by-4 [left top right bottom] integers in [0,255].
    Margins,
    /// 'plain', 'bold', 'italic', or the string array ["bold","italic"].
    FontStyle,
    /// Points as a positive number (at most 100), or text "<n>pt" (n in
    /// [0,100]) or "<n>px" (n in [0,133]).
    FontSize,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Factory {
    None,
    Logical(bool),
    Number(f64),
    Char(&'static str),
    Str(&'static str),
    Row(&'static [f64]),
    /// CRLF on Windows, LF elsewhere.
    LineEnding,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
    pub group: &'static str,
    pub name: &'static str,
    pub kind: Kind,
    pub factory: Factory,
}

struct Tree {
    /// Group paths in first-appearance order with their identities.
    groups: Vec<(Vec<String>, u64)>,
    /// One identity per row, in table order after the groups it needs.
    settings: Vec<u64>,
}

fn tree() -> &'static Tree {
    static TREE: OnceLock<Tree> = OnceLock::new();
    TREE.get_or_init(|| {
        let mut next = IDENTITY_BASE;
        let mut groups: Vec<(Vec<String>, u64)> = Vec::new();
        let mut settings = Vec::with_capacity(table::ROWS.len());
        for row in table::ROWS {
            let path: Vec<String> = row.group.split('.').map(str::to_owned).collect();
            for depth in 1..=path.len() {
                if !groups.iter().any(|(known, _)| known[..] == path[..depth]) {
                    groups.push((path[..depth].to_vec(), next));
                    next += 1;
                }
            }
            settings.push(next);
            next += 1;
        }
        Tree { groups, settings }
    })
}

pub(crate) fn is_factory_identity(identity: u64) -> bool {
    identity >= IDENTITY_BASE
}

fn row_for(parent: &[String], name: &str) -> Option<&'static Row> {
    table::ROWS.iter().find(|row| {
        row.name == name
            && row.group.split('.').count() == parent.len()
            && row.group.split('.').zip(parent).all(|(a, b)| a == b)
    })
}

/// A factory group path (including `matlab` itself).
pub(crate) fn is_factory_group(path: &[String]) -> bool {
    tree().groups.iter().any(|(known, _)| known[..] == path[..])
}

/// A factory setting at this parent/name.
pub(crate) fn is_factory_setting(parent: &[String], name: &str) -> bool {
    row_for(parent, name).is_some()
}

/// Merge the factory tree under the host document. Host nodes at factory
/// paths keep only their personal values; identities, visibility, ReadOnly
/// and validation come from the factory definition.
pub(crate) fn overlay(snapshot: &mut CustomSettingsSnapshot) {
    let tree = tree();
    for (path, identity) in &tree.groups {
        let group = group_mut(&mut snapshot.root, path);
        group.identity = *identity;
        group.hidden = false;
        group.validation_function = None;
    }
    for (row, identity) in table::ROWS.iter().zip(&tree.settings) {
        let path: Vec<String> = row.group.split('.').map(str::to_owned).collect();
        let group = group_mut(&mut snapshot.root, &path);
        let setting = group
            .settings
            .entry(row.name.to_owned())
            .or_insert_with(|| CustomSetting {
                identity: *identity,
                hidden: false,
                read_only: false,
                personal_value: None,
                validation_function: None,
            });
        setting.identity = *identity;
        setting.hidden = false;
        setting.read_only = false;
        setting.validation_function = None;
    }
}

fn group_mut<'a>(
    root: &'a mut CustomSettingsGroup,
    path: &[String],
) -> &'a mut CustomSettingsGroup {
    let mut group = root;
    for segment in path {
        group = group
            .groups
            .entry(segment.clone())
            .or_insert_with(|| CustomSettingsGroup {
                identity: 0,
                hidden: false,
                validation_function: None,
                groups: Default::default(),
                settings: Default::default(),
            });
    }
    group
}

fn char_row(text: &str) -> Value {
    Value::CharArray(CharArray::new_row(text))
}

/// The documented factory value of a factory setting, or `None`.
pub(crate) fn factory_value(parent: &[String], name: &str) -> Option<Value> {
    let row = row_for(parent, name)?;
    Some(match row.factory {
        Factory::None => return None,
        Factory::Logical(value) => Value::Bool(value),
        Factory::Number(value) => Value::Num(value),
        Factory::Char(text) => char_row(text),
        Factory::Str(text) => Value::from(text),
        Factory::Row(values) => {
            Value::Tensor(Tensor::new(values.to_vec(), vec![1, values.len()]).ok()?)
        }
        Factory::LineEnding => char_row(if cfg!(windows) { "CRLF" } else { "LF" }),
    })
}

fn text_of(value: &Value) -> Option<String> {
    crate::builtins::common::validation::value_text_scalar_string(value)
}

fn numbers_of(value: &Value) -> Option<Vec<f64>> {
    let (data, shape): (Vec<f64>, Vec<usize>) = match value {
        Value::Num(value) => (vec![*value], vec![1, 1]),
        Value::Bool(value) => (vec![f64::from(u8::from(*value))], vec![1, 1]),
        Value::Int(value) => (vec![value.to_f64()], vec![1, 1]),
        Value::Tensor(tensor) => (tensor.as_f64_slice()?.to_vec(), tensor.shape().to_vec()),
        _ => return None,
    };
    // Scalars and row or column vectors only.
    (shape.iter().filter(|&&extent| extent != 1).count() <= 1).then_some(data)
}

fn integral_in(value: f64, min: f64, max: f64) -> bool {
    value.is_finite() && value.fract() == 0. && value >= min && value <= max
}

fn check(kind: Kind, value: &Value) -> Result<(), String> {
    match kind {
        Kind::Logical => match numbers_of(value).as_deref() {
            Some([flag]) if *flag == 0. || *flag == 1. => Ok(()),
            _ => Err("a logical scalar, 1 (true) or 0 (false)".into()),
        },
        Kind::Integer { min, max } => match numbers_of(value).as_deref() {
            Some([number]) if integral_in(*number, min, max) => Ok(()),
            _ if max == f64::MAX && min == 1. => Err("a positive integer".into()),
            _ => Err(format!("an integer from {min} to {max}")),
        },
        Kind::Choice(choices) => match text_of(value) {
            Some(text) if choices.contains(&text.as_str()) => Ok(()),
            _ => Err(format!("one of {}", quoted(choices))),
        },
        Kind::Text => text_of(value)
            .map(|_| ())
            .ok_or_else(|| "a character vector or string scalar".into()),
        Kind::Rgb => match numbers_of(value) {
            Some(rgb) if rgb.len() == 3 && rgb.iter().all(|c| (0. ..=255.).contains(c)) => Ok(()),
            _ => Err("an RGB triplet with values in [0,255]".into()),
        },
        Kind::Color => match numbers_of(value) {
            Some(color)
                if (color.len() == 3 || color.len() == 4)
                    && color[..3].iter().all(|c| (0. ..=255.).contains(c))
                    && color.get(3).is_none_or(|alpha| (0. ..=1.).contains(alpha)) =>
            {
                Ok(())
            }
            _ => Err("an RGB triplet in [0,255] with an optional alpha in [0,1]".into()),
        },
        Kind::Margins => match numbers_of(value) {
            Some(margins)
                if margins.len() == 4 && margins.iter().all(|m| integral_in(*m, 0., 255.)) =>
            {
                Ok(())
            }
            _ => Err("a 1-by-4 vector [left top right bottom] of integers in [0,255]".into()),
        },
        Kind::FontStyle => {
            let accepted = match value {
                Value::StringArray(strings) if strings.data().len() == 2 => {
                    let mut names = strings
                        .data()
                        .iter()
                        .filter_map(|text| text.as_str())
                        .collect::<Vec<_>>();
                    names.sort_unstable();
                    names == ["bold", "italic"]
                }
                _ => text_of(value)
                    .is_some_and(|text| ["plain", "bold", "italic"].contains(&text.as_str())),
            };
            if accepted {
                Ok(())
            } else {
                Err("'plain', 'bold', 'italic', or [\"bold\",\"italic\"]".into())
            }
        }
        Kind::FontSize => {
            let accepted = if let Some(text) = text_of(value) {
                let text = text.trim();
                let (number, limit) = if let Some(points) = text.strip_suffix("pt") {
                    (points, 100.)
                } else if let Some(pixels) = text.strip_suffix("px") {
                    (pixels, 133.)
                } else {
                    ("", 0.)
                };
                number
                    .trim()
                    .parse::<f64>()
                    .is_ok_and(|size| size.is_finite() && (0. ..=limit).contains(&size))
                    && limit > 0.
            } else {
                matches!(numbers_of(value).as_deref(), Some([size]) if integral_in(*size, 1., 100.))
            };
            if accepted {
                Ok(())
            } else {
                Err("a positive integer number of points up to 100, or text such as '12pt' (0 to 100) or '14px' (0 to 133)".into())
            }
        }
    }
}

fn quoted(choices: &[&str]) -> String {
    choices
        .iter()
        .map(|choice| format!("'{choice}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Validate a proposed value for a factory setting. Non-factory paths pass.
pub(crate) fn validate(
    parent: &[String],
    name: &str,
    value: &Value,
) -> Result<(), PreferenceServiceError> {
    let Some(row) = row_for(parent, name) else {
        return Ok(());
    };
    check(row.kind, value).map_err(|expected| {
        PreferenceServiceError::Validation(
            crate::build_runtime_error(format!(
                "settings: value for {}.{} must be {expected}",
                row.group, row.name
            ))
            .with_builtin("settings")
            .with_identifier("RunMat:settings:InvalidValue")
            .build(),
        )
    })
}

fn numeric_format_name(mode: FormatMode) -> &'static str {
    match mode {
        FormatMode::Short => "short",
        FormatMode::Long => "long",
        FormatMode::ShortE => "shortE",
        FormatMode::LongE => "longE",
        FormatMode::ShortG => "shortG",
        FormatMode::LongG => "longG",
        FormatMode::ShortEng => "shortEng",
        FormatMode::LongEng => "longEng",
        FormatMode::Bank => "bank",
        FormatMode::Plus => "+",
        FormatMode::Rational => "rational",
        FormatMode::Hex => "hex",
    }
}

fn numeric_format_mode(name: &str) -> Option<FormatMode> {
    match runmat_builtins::FormatCommand::decode(name)? {
        runmat_builtins::FormatCommand::Numeric(mode) => Some(mode),
        _ => None,
    }
}

fn path(group: &str) -> Vec<String> {
    group.split('.').map(str::to_owned).collect()
}

const COMMAND_WINDOW: &str = "matlab.commandwindow";
const MATFILE: &str = "matlab.general.matfile";
const RANDOM: &str = "matlab.general.randomnumbers";

/// Look up the receiver of one factory setting in this session.
async fn receiver(
    runtime: &RuntimeContext,
    group: &str,
    name: &str,
) -> Result<SettingsReceiver, PreferenceServiceError> {
    let mut receiver = SettingsReceiver::root(runtime).await?;
    for segment in group.split('.') {
        receiver = receiver.child(runtime, segment).await?;
    }
    receiver.child(runtime, name).await
}

async fn active_text(
    runtime: &RuntimeContext,
    group: &str,
    name: &str,
) -> Result<Option<String>, PreferenceServiceError> {
    let receiver = receiver(runtime, group, name).await?;
    Ok(receiver
        .active(runtime)
        .await?
        .and_then(|value| text_of(value.value())))
}

async fn active_number(
    runtime: &RuntimeContext,
    group: &str,
    name: &str,
) -> Result<Option<f64>, PreferenceServiceError> {
    let receiver = receiver(runtime, group, name).await?;
    Ok(receiver.active(runtime).await?.and_then(|value| {
        match numbers_of(value.value()).as_deref() {
            Some([number]) => Some(*number),
            _ => None,
        }
    }))
}

/// Apply a changed factory setting's ActiveValue to the session owner it
/// drives. Settings without a RunMat effect are left to the host.
pub(crate) async fn apply_effect(
    runtime: &RuntimeContext,
    parent: &[String],
    name: &str,
) -> Result<(), PreferenceServiceError> {
    if parent[..] != path(COMMAND_WINDOW)[..] {
        return Ok(());
    }
    match name {
        "NumericFormat" => {
            if let Some(mode) = active_text(runtime, COMMAND_WINDOW, name)
                .await?
                .as_deref()
                .and_then(numeric_format_mode)
            {
                runtime.display_format_owner().set(mode);
            }
        }
        "DisplayLineSpacing" => {
            if let Some(text) = active_text(runtime, COMMAND_WINDOW, name).await? {
                runtime
                    .display_format_owner()
                    .set_spacing(if text == "loose" {
                        DisplaySpacing::Loose
                    } else {
                        DisplaySpacing::Compact
                    });
            }
        }
        _ => {}
    }
    Ok(())
}

/// Hosts without hierarchical settings, restricted workspaces and other
/// host refusals leave RunMat's own defaults in place. Cancellation and
/// execution failures still propagate.
fn settings_absent(error: &PreferenceServiceError) -> bool {
    !matches!(error, PreferenceServiceError::Execution(_))
}

/// Session start: select the stored command-window display and the default
/// random number generator. A host without settings keeps RunMat's defaults.
pub async fn apply_session_start(runtime: &RuntimeContext) -> Result<(), PreferenceServiceError> {
    if runtime.service_ports().preferences().is_none() {
        return Ok(());
    }
    let result = async {
        for name in ["NumericFormat", "DisplayLineSpacing"] {
            apply_effect(runtime, &path(COMMAND_WINDOW), name).await?;
        }
        if let Some((algorithm, seed)) = default_generator(runtime).await? {
            use crate::builtins::common::random;
            let mut turn = random::acquire_turn(Some(runtime), "rng")
                .await
                .map_err(PreferenceServiceError::Validation)?;
            if algorithm == "twister" {
                random::set_seed_in_turn(&mut turn, seed)
                    .map_err(PreferenceServiceError::Validation)?;
            } else if let Some(kind) = random::EngineKind::from_name(&algorithm) {
                random::apply_snapshot_in_turn(
                    &mut turn,
                    random::RngSnapshot::new(
                        random::RandomState::seeded_engine(kind, seed),
                        Some(seed),
                    ),
                )
                .map_err(PreferenceServiceError::Validation)?;
            }
        }
        Ok(())
    }
    .await;
    match result {
        Err(error) if settings_absent(&error) => Ok(()),
        other => other,
    }
}

/// The generator `rng default` selects: DefaultAlgorithm and DefaultSeed.
/// `None` when this session has no settings host.
pub(crate) async fn default_generator(
    runtime: &RuntimeContext,
) -> Result<Option<(String, u64)>, PreferenceServiceError> {
    if runtime.service_ports().preferences().is_none() {
        return Ok(None);
    }
    let result = async {
        let algorithm = active_text(runtime, RANDOM, "DefaultAlgorithm")
            .await?
            .unwrap_or_else(|| "twister".into());
        let seed = active_number(runtime, RANDOM, "DefaultSeed")
            .await?
            .unwrap_or(0.);
        Ok(Some((algorithm, seed as u64)))
    }
    .await;
    match result {
        Err(error) if settings_absent(&error) => Ok(None),
        other => other,
    }
}

/// MAT-file defaults for `save` without a version or compression option:
/// (SaveFormat, EnableCompression). `None` when the session has no settings.
pub(crate) async fn matfile_defaults(
    runtime: &RuntimeContext,
) -> Result<Option<(String, bool)>, PreferenceServiceError> {
    if runtime.service_ports().preferences().is_none() {
        return Ok(None);
    }
    let result = async {
        let format = active_text(runtime, MATFILE, "SaveFormat")
            .await?
            .unwrap_or_else(|| "v7".into());
        let compression = active_number(runtime, MATFILE, "EnableCompression")
            .await?
            .is_none_or(|flag| flag != 0.);
        Ok(Some((format, compression)))
    }
    .await;
    match result {
        Err(error) if settings_absent(&error) => Ok(None),
        other => other,
    }
}

/// `format <style>` sets the session (temporary) value of the matching
/// command-window setting, as the Command Window settings do. A bare
/// `format` clears both temporary values and applies the remaining layers.
/// Hosts without settings keep only the display owner change.
pub async fn format_changed(
    runtime: &RuntimeContext,
    change: FormatChange,
) -> Result<(), PreferenceServiceError> {
    if runtime.service_ports().preferences().is_none() {
        return Ok(());
    }
    let result = async {
        match change {
            FormatChange::Numeric(mode) => {
                let receiver = receiver(runtime, COMMAND_WINDOW, "NumericFormat").await?;
                let value = RootedValue::in_optional_context(
                    char_row(numeric_format_name(mode)),
                    Some(runtime),
                )
                .map_err(PreferenceServiceError::Storage)?;
                receiver.set_temporary(runtime, value).await
            }
            FormatChange::Spacing(spacing) => {
                let receiver = receiver(runtime, COMMAND_WINDOW, "DisplayLineSpacing").await?;
                let text = match spacing {
                    DisplaySpacing::Loose => "loose",
                    DisplaySpacing::Compact => "compact",
                };
                let value = RootedValue::in_optional_context(char_row(text), Some(runtime))
                    .map_err(PreferenceServiceError::Storage)?;
                receiver.set_temporary(runtime, value).await
            }
            FormatChange::Reset => {
                for name in ["NumericFormat", "DisplayLineSpacing"] {
                    let receiver = receiver(runtime, COMMAND_WINDOW, name).await?;
                    if receiver.temporary(runtime).await?.is_some() {
                        receiver.clear_temporary(runtime).await?;
                    } else {
                        apply_effect(runtime, &path(COMMAND_WINDOW), name).await?;
                    }
                }
                Ok(())
            }
        }
    }
    .await;
    match result {
        Err(error) if settings_absent(&error) => Ok(()),
        other => other,
    }
}

#[derive(Clone, Copy, Debug)]
pub enum FormatChange {
    Numeric(FormatMode),
    Spacing(DisplaySpacing),
    Reset,
}

impl SettingsReceiver {
    /// Parent path and name when this receiver is a factory setting.
    pub(crate) fn factory_setting_path(&self) -> Option<(Vec<String>, String)> {
        if self.kind() != SettingsReceiverKind::Setting {
            return None;
        }
        let (parent, name) = self.setting_names().ok()?;
        is_factory_setting(&parent, &name).then_some((parent, name))
    }
}
