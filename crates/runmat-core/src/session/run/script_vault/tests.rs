use std::cell::RefCell;

use futures::executor::block_on;
use runmat_builtins::{BuiltinFunction, BuiltinFuture, Type};
use runmat_execution::CancellationToken;
use runmat_runtime::console::ConsoleStream;
use runmat_runtime::context::{
    RuntimeServiceFuture, ScriptSecretName, ScriptSecretValue, ScriptVaultError, ScriptVaultQuery,
    ScriptVaultReply,
};
use runmat_value::Value;

use super::super::{
    request_scope::RequestExecutionScope, resolve_source_identity, source_input_text,
};
use super::*;
use crate::abi::{ExecutionRequest, HostExecutionPolicy};
use crate::{CompatMode, RunMatSession};

// Only the native Core unit-test binary advertises this spelling. The normal
// dispatch implementation must remain unreachable; this test requires the
// frontend to reach the dedicated local operation and its selected provider.
runmat_builtins::inventory::submit! {
    #![crate = runmat_builtins]
    BuiltinFunction::new(
        runmat_mir::SCRIPT_SECRET_BUILTIN,
        "Core test fixture",
        "Test",
        "",
        "",
        vec![Type::String],
        Type::String,
        None,
        unexpected_named_dispatch,
        &[],
        false,
        false,
    )
}

fn unexpected_named_dispatch(_: &[Value]) -> BuiltinFuture {
    panic!("the vault fixture reached the ordinary builtin dispatcher");
}

const ALIAS: &str = "core/fixture";
const SYNTHETIC_VALUE: &str = "in-memory-synthetic-fixture";
const PUBLIC_LINE: &str = "ordinary public output";

#[derive(Default)]
struct MemoryVault {
    queries: RefCell<Vec<ScriptVaultQuery>>,
}

impl RuntimeScriptSecretVault for MemoryVault {
    fn query(
        &self,
        name: ScriptSecretName,
        query: ScriptVaultQuery,
        _: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ScriptVaultReply, ScriptVaultError>> {
        assert!(name.as_str() == ALIAS, "unexpected fixture alias");
        self.queries.borrow_mut().push(query);
        Box::pin(async move {
            match query {
                ScriptVaultQuery::Probe => Ok(ScriptVaultReply::Found),
                ScriptVaultQuery::Read => {
                    ScriptSecretValue::new(SYNTHETIC_VALUE.to_owned()).map(ScriptVaultReply::Value)
                }
            }
        })
    }
}

// Derive the approval from normal interactive compiler preparation before
// executing any code. The fixture has no project or companion selections.
fn prepare_approval(session: &mut RunMatSession, request: &ExecutionRequest) -> Digest {
    let resolved = block_on(source_input_text(request.source.clone())).unwrap();
    let mut scope = RequestExecutionScope::enter(session);
    let session = scope.session();
    session.compat_mode = request.compatibility;
    session.top_level_await_enabled = request.host_policy.top_level_await;
    session.dynamic_eval_enabled = request.host_policy.dynamic_eval;
    session.active_source_name = resolved.display_name;
    session.active_source_fullpath_name = resolved.fullpath_name;
    session.abi_workspace_handle = request.workspace;
    session.active_source_identity = resolve_source_identity(&request.source, &resolved.text);
    let (prepared, lease) = session
        .prepare_interactive_product(&resolved.text, None)
        .unwrap();
    assert!(lease.is_none());
    let unit = prepared.unit;
    let current = unit.compiled_current_body_ids().unwrap();
    assert!(current.is_empty());
    unit.local_script_vault_code_digest(&current, unit.primary_source_id().unwrap())
        .unwrap()
}

#[test]
fn approved_foreground_vault_masks_reads_and_rejects_a_changed_script() {
    let source = format!(
        "getSecret('{ALIAS}')\n\
         getSecret(\"{ALIAS}\");\n\
         intermediate = getSecret('{ALIAS}')\n\
         if strlength(intermediate) ~= {}\n\
             error('the fixture read did not produce its expected string')\n\
         end\n\
         fprintf('{PUBLIC_LINE}\\n');\n\
         terminal = getSecret('{ALIAS}')\n",
        SYNTHETIC_VALUE.len(),
    );
    let directory = tempfile::TempDir::new().unwrap();
    let path = directory.path().join("approvedVaultFixture.m");
    std::fs::write(&path, &source).unwrap();
    let path = path.canonicalize().unwrap();
    let request_for = |session: &RunMatSession| {
        ExecutionRequest::for_source(
            SourceInput::Path(path.to_str().unwrap().into()),
            CompatMode::RunMat,
            HostExecutionPolicy::default(),
            session.workspace_handle(),
        )
    };
    let mut session = RunMatSession::with_options(true, false).unwrap();
    let request = request_for(&session);
    let approved_product = prepare_approval(&mut session, &request);
    let vault = Rc::new(MemoryVault::default());
    let approval =
        ApprovedForegroundScriptVault::new(path.clone(), approved_product, vault.clone()).unwrap();
    let response = block_on(session.execute_request_with_approved_script_vault(request, approval));
    // Do not format the outcome or any value even if a future regression
    // accidentally sends the fixture text to a public output channel.
    let outcome = response.result.unwrap_or_else(|error| match error {
        RunError::Runtime(cause) => {
            panic!("approved fixture request failed: {:?}", cause.identifier());
        }
        _ => panic!("approved fixture request failed before execution"),
    });
    assert!(
        !outcome.has_errors(),
        "approved fixture reported a language error"
    );
    assert!(
        outcome.flow.is_no_value(),
        "a vault read became the implicit result"
    );
    assert!(
        outcome.display_events.is_empty(),
        "a vault read became an implicit display event",
    );
    let expected = ["************", "************", PUBLIC_LINE, "************"];
    assert!(
        outcome.streams.len() == expected.len()
            && outcome.streams.iter().zip(expected).all(|(entry, line)| {
                entry.stream == ConsoleStream::Stdout && entry.text.strip_suffix('\n') == Some(line)
            }),
        "public console must contain only literal masks and the explicit ordinary line",
    );
    assert_eq!(
        *vault.queries.borrow(),
        [
            ScriptVaultQuery::Probe,
            ScriptVaultQuery::Probe,
            ScriptVaultQuery::Read,
            ScriptVaultQuery::Read,
        ],
    );

    // A fresh session rules out incidental prior workspace bindings as the
    // reason the same path is refused. A replacement must reach no provider.
    std::fs::write(&path, format!("changed = true;\n{source}")).unwrap();
    let mut fresh = RunMatSession::with_options(true, false).unwrap();
    let changed = request_for(&fresh);
    let old =
        ApprovedForegroundScriptVault::new(path.clone(), approved_product, vault.clone()).unwrap();
    let denied = block_on(fresh.execute_request_with_approved_script_vault(changed, old));
    assert!(
        matches!(denied.result, Err(RunError::Runtime(ref cause))
            if cause.identifier() == Some("RunMat:getSecret:Denied")),
        "changed source must be refused by approval, before execution",
    );
    assert_eq!(
        vault.queries.borrow().len(),
        4,
        "changed source queried the vault"
    );
}
