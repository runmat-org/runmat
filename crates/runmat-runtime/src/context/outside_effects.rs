//! What a run may do outside RunMat: start programs, load outside code, use the network, open web
//! pages, use the clipboard, use saved secrets, and change settings that later runs use.
//!
//! A host picks the rule for each run ([`RuntimeContext::set_outside_effects`]). The rule lives
//! with the run's services, so workers, callbacks and cleanup code the run leaves behind keep
//! it. Two checks hold:
//!
//! - The run's services for programs, outside code, the network and secrets are absent.
//! - A builtin whose catalog entry declares one of these effects stops before it starts
//!   ([`admit_builtin`]).
//!
//! Remote file names (`s3://`, `https://`, …) are checked where they are opened, and so is the
//! address `web` opens: a page in the project still opens ([`admit_web_page`]). Settings are
//! checked where a value is kept, so reading them and temporary values stay open
//! ([`admit_kept_setting`]).

use super::RuntimeContext;
use crate::RuntimeError;
use runmat_types::{CapabilityRequirement, EffectKind};

/// The identifier of every refusal.
pub const REFUSED: &str = "RunMat:OutsideEffects:NotAllowed";

/// What a run may do outside RunMat.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutsideEffects {
    /// Everything the host offers. A person's own run.
    #[default]
    Open,
    /// Nothing. Math, plots and the project's files work as usual.
    Refused,
}

/// Builtins that start a program on this computer. The catalog has no effect of that name.
const PROGRAMS: &[&str] = &["system", "unix", "dos", "perl"];

/// The builtin that opens a web page whatever its arguments are.
const WEB_PAGES: &[&str] = &["demo"];

/// The clipboard holds what the person last copied, in any program.
const CLIPBOARD: &[&str] = &["clipboard"];

/// Builtins that change the saved secrets. The catalog declares only the ones that read them.
const SECRET_CHANGES: &[&str] = &[
    "importSecrets",
    "removeSecret",
    "removeSecretMetadata",
    "renameSecret",
    "setSecret",
    "setSecretMetadata",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Outside {
    Program,
    Code,
    Network,
    WebPage,
    Clipboard,
    Secret,
    KeptSetting,
}

fn outside(name: &str) -> Option<Outside> {
    if PROGRAMS.contains(&name) {
        return Some(Outside::Program);
    }
    if WEB_PAGES.contains(&name) {
        return Some(Outside::WebPage);
    }
    if CLIPBOARD.contains(&name) {
        return Some(Outside::Clipboard);
    }
    if SECRET_CHANGES.contains(&name) {
        return Some(Outside::Secret);
    }
    let contract = &runmat_builtins::builtin_catalog_entry_by_name(name)?.contract;
    let needs = |need| contract.capabilities.contains(&need);
    let has = |effect| contract.effects.contains(&effect);
    if needs(CapabilityRequirement::ForeignRuntime) || needs(CapabilityRequirement::NativeCode) {
        Some(Outside::Code)
    } else if has(EffectKind::SecretRead) {
        Some(Outside::Secret)
    } else if has(EffectKind::Network) || needs(CapabilityRequirement::Network) {
        Some(Outside::Network)
    } else {
        None
    }
}

impl RuntimeContext {
    pub fn outside_effects(&self) -> OutsideEffects {
        self.service_ports().outside_effects()
    }
}

/// Whether the running code may not reach outside RunMat.
pub(crate) fn refused_here() -> bool {
    super::scope::with_active_runtime_context(|active| {
        active.is_some_and(|active| active.outside_effects() == OutsideEffects::Refused)
    })
}

/// Refuses a builtin that reaches outside RunMat, whether the rule is the call's own context's
/// or that of the context the call is made under.
pub(crate) fn admit_builtin(
    context: Option<&RuntimeContext>,
    name: impl FnOnce() -> &'static str,
) -> Result<(), RuntimeError> {
    if !refuses(context) {
        return Ok(());
    }
    let name = name();
    outside(name).map_or(Ok(()), |what| Err(refused(name, what)))
}

fn refuses(context: Option<&RuntimeContext>) -> bool {
    context.is_some_and(|context| context.outside_effects() == OutsideEffects::Refused)
        || refused_here()
}

/// Refuses to open a web address in the person's browser.
pub(super) fn admit_web_page(context: &RuntimeContext) -> Result<(), RuntimeError> {
    if refuses(Some(context)) {
        return Err(refused("web", Outside::WebPage));
    }
    Ok(())
}

/// Refuses to change a setting that outlasts the session: the user path, and the personal and
/// installation layers of the settings.
pub(crate) fn admit_kept_setting(context: &RuntimeContext, name: &str) -> Result<(), RuntimeError> {
    if refuses(Some(context)) {
        return Err(refused(name, Outside::KeptSetting));
    }
    Ok(())
}

/// The refusal for a MEX function, Python, Java or a native library.
pub(crate) fn refuse_foreign(context: &RuntimeContext, name: &str) -> Result<(), RuntimeError> {
    match context.outside_effects() {
        OutsideEffects::Open => Ok(()),
        OutsideEffects::Refused => Err(refused(name, Outside::Code)),
    }
}

fn refused(name: &str, what: Outside) -> RuntimeError {
    let what = match what {
        Outside::Program => "starts another program",
        Outside::Code => "runs code from outside RunMat",
        Outside::Network => "uses the network",
        Outside::WebPage => "opens a web page",
        Outside::Clipboard => "uses the clipboard",
        Outside::Secret => "uses saved secrets",
        Outside::KeptSetting => "changes settings that later runs use",
    };
    crate::runtime_error::semantic_error(
        REFUSED,
        format!("'{name}' {what}, which this run isn't allowed to do. Changes made before this line remain."),
    )
}

#[cfg(test)]
mod tests;
