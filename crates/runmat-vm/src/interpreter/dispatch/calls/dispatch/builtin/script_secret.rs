use super::*;
use crate::interpreter::dispatch::stack::emit_script_secret_mask;
use runmat_mir::LocalScriptSecretUse;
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

/// A getSecret statement or assignment with automatic output: probe for a
/// bare statement, read for an assignment, and print a mask in place of the
/// value. The session vault serves the request.
pub(super) async fn dispatch(
    ctx: CallDispatchContext<'_>,
    mode: LocalScriptSecretUse,
) -> Result<Option<DispatchHandled>, RuntimeError> {
    let runtime = &ctx.context.runtime;
    runtime.admit_interpreted_builtin("getSecret")?;
    let argument = crate::interpreter::stack::pop_value(ctx.stack)?;
    let publication = selected_publication(
        mode,
        || runtime.probe_secret(&argument),
        || runtime.read_secret(&argument),
    )
    .await?;
    publish(
        publication,
        |value| ctx.stack.try_push(value),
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
