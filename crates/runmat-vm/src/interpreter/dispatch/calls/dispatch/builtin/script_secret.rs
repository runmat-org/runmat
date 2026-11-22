use super::*;
use crate::interpreter::dispatch::stack::emit_script_secret_mask;
use runmat_mir::LocalScriptSecretUse;
use runmat_runtime::context::{ScriptSecretName, ScriptVaultQuery, ScriptVaultReply};
use std::borrow::Cow;
use std::future::Future;

enum Publication<T> {
    Nothing,
    Mask,
    Value(T),
}

async fn selected_publication<Probe, Read, T>(
    mode: LocalScriptSecretUse,
    probe: impl FnOnce() -> Probe,
    read: impl FnOnce() -> Read,
) -> Result<Publication<T>, RuntimeError>
where
    Probe: Future<Output = Result<(), RuntimeError>>,
    Read: Future<Output = Result<T, RuntimeError>>,
{
    match mode {
        LocalScriptSecretUse::MaskedProbe => {
            probe().await?;
            Ok(Publication::Mask)
        }
        LocalScriptSecretUse::SilentProbe => {
            probe().await?;
            Ok(Publication::Nothing)
        }
        LocalScriptSecretUse::ReadWithoutEcho | LocalScriptSecretUse::ReadWithMaskedEcho => {
            // Both forms return the same ordinary value. The masked form's
            // echo belongs to the instruction after the assignment store.
            Ok(Publication::Value(read().await?))
        }
    }
}

fn secret_error(identifier: &'static str, text: &'static str) -> RuntimeError {
    crate::interpreter::errors::mex(identifier, text)
}

fn publish<T>(
    publication: Publication<T>,
    push_value: impl FnOnce(T) -> Result<(), RuntimeError>,
    emit_mask: impl FnOnce() -> Result<(), RuntimeError>,
) -> Result<(), RuntimeError> {
    match publication {
        Publication::Nothing => Ok(()),
        Publication::Mask => emit_mask(),
        Publication::Value(value) => push_value(value),
    }
}

pub(super) async fn dispatch(
    ctx: CallDispatchContext<'_>,
    mode: LocalScriptSecretUse,
) -> Result<Option<DispatchHandled>, RuntimeError> {
    let argument = crate::interpreter::stack::pop_value(ctx.stack)?;
    let project_name = || match &argument {
        Value::String(text) => text.as_str().map(Cow::Borrowed),
        Value::StringArray(array) if array.data().len() == 1 && array.validate_layout().is_ok() => {
            array.data()[0].as_str().map(Cow::Borrowed)
        }
        Value::CharArray(chars)
            if (chars.rows == 1 || chars.cols == 1)
                && chars.shape().iter().skip(2).all(|extent| *extent == 1)
                && chars.data().len() <= ScriptSecretName::MAX_BYTES
                && chars.validate_layout().is_ok() =>
        {
            // Character vectors have the same storage order for either
            // orientation. Check the input bound before making a UTF-8 copy.
            runmat_value::decode_utf16_code_units(chars.data())
                .ok()
                .map(Cow::Owned)
        }
        _ => None,
    };
    let runtime = &ctx.context.runtime;
    let invalid_reply = || {
        secret_error(
            "RunMat:getSecret:InvalidResponse",
            "The script vault returned an invalid lookup response",
        )
    };
    let publication = selected_publication(
        mode,
        || async {
            match runtime
                .query_script_secret_with_name(ScriptVaultQuery::Probe, project_name)
                .await?
            {
                ScriptVaultReply::Found => Ok(()),
                ScriptVaultReply::Value(_) => Err(invalid_reply()),
            }
        },
        || async {
            match runtime
                .query_script_secret_with_name(ScriptVaultQuery::Read, project_name)
                .await?
            {
                ScriptVaultReply::Value(value) => Ok(value),
                ScriptVaultReply::Found => Err(invalid_reply()),
            }
        },
    )
    .await?;
    publish(
        publication,
        |value| {
            ctx.stack
                .try_push(Value::string(value.into_revealed_text()))
        },
        emit_script_secret_mask,
    )?;
    Ok(Some(DispatchHandled::Generic(
        DispatchDecision::FallThrough,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interpreter::dispatch::stack::SCRIPT_SECRET_STATEMENT_MASK;
    use std::cell::Cell;

    #[test]
    fn verified_use_cannot_publish_plaintext_as_automatic_output() {
        const TEXT: &str = "synthetic secret fixture";
        let probes = Cell::new(0);
        let reads = Cell::new(0);
        let mut console = Vec::new();
        let mut values = Vec::new();
        for mode in [
            LocalScriptSecretUse::MaskedProbe,
            LocalScriptSecretUse::SilentProbe,
            LocalScriptSecretUse::ReadWithoutEcho,
            LocalScriptSecretUse::ReadWithMaskedEcho,
        ] {
            let result = futures::executor::block_on(selected_publication(
                mode,
                || {
                    probes.set(probes.get() + 1);
                    std::future::ready(Ok(()))
                },
                || {
                    reads.set(reads.get() + 1);
                    std::future::ready(Ok(TEXT.to_owned()))
                },
            ));
            publish(
                result.unwrap(),
                |value| {
                    values.push(value);
                    Ok(())
                },
                || {
                    console.push(SCRIPT_SECRET_STATEMENT_MASK);
                    Ok(())
                },
            )
            .unwrap();
        }
        assert_eq!((probes.get(), reads.get()), (2, 2));
        assert_eq!(values, [TEXT, TEXT]);
        // A successful read only publishes a value. Assignment echo is a
        // distinct, fixed-mask instruction following the binding store.
        assert_eq!(console, [SCRIPT_SECRET_STATEMENT_MASK]);
    }
}
