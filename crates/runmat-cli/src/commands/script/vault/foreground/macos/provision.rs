//! Import a value directly from an explicit pipe into a dedicated keychain.

use super::{
    account_for, cf_key, expect_selected_identity, open_selected_keychain, selected_file_identity,
    SelectedVaultFile, MAX_SECRET_BYTES, SERVICE,
};
use anyhow::{bail, Result};
use core_foundation::{base::TCFType, data::CFData, dictionary::CFDictionary, string::CFString};
use runmat_runtime::context::ScriptSecretName;
use security_framework::os::macos::keychain::SecKeychain;
use security_framework_sys::{
    base::{errSecDuplicateItem as ERR_SEC_DUPLICATE_ITEM, errSecSuccess as ERR_SEC_SUCCESS},
    item::{
        kSecAttrAccount, kSecAttrService, kSecClass, kSecClassGenericPassword, kSecUseKeychain,
        kSecValueData,
    },
    keychain_item::SecItemAdd,
};
use std::{
    fs::File,
    io::{self, Read},
    os::{fd::AsFd, unix::fs::FileTypeExt},
    path::PathBuf,
    sync::Arc,
};
use uuid::Uuid;
use zeroize::Zeroizing;

struct ImportValue(Zeroizing<Vec<u8>>);

impl AsRef<[u8]> for ImportValue {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

pub(in super::super) async fn provision_from_pipe(
    path: PathBuf,
    name: ScriptSecretName,
) -> Result<()> {
    let SelectedVaultFile { path, namespace } = SelectedVaultFile::parse(path).map_err(|_| {
        anyhow::anyhow!(
            "Select the absolute path of a dedicated runmat-script-vault-UUID.keychain-db"
        )
    })?;
    // Take a duplicate of the raw handle. The global Stdin reader buffers
    // ordinary input; no separate unprotected buffer should hold this value.
    let descriptor = io::stdin()
        .as_fd()
        .try_clone_to_owned()
        .map_err(|_| anyhow::anyhow!("The script vault input pipe is unavailable"))?;
    let input = File::from(descriptor);
    if !input
        .metadata()
        .is_ok_and(|metadata| metadata.file_type().is_fifo())
    {
        bail!("The script vault value must arrive through a pipe on stdin");
    }
    // This is one create-only OS write. Do not report that a discontinued
    // attempt left the store unchanged or retry after a lost acknowledgement.
    tokio::task::spawn_blocking(move || {
        let identity = selected_file_identity(&path)
            .map_err(|_| anyhow::anyhow!("The dedicated private keychain is unavailable"))?;
        let keychain = open_selected_keychain(&path, identity)
            .map_err(|_| anyhow::anyhow!("The dedicated private keychain is unavailable"))?;
        import(namespace, &name, input, |account, value| {
            expect_selected_identity(&path, identity)
                .map_err(|_| anyhow::anyhow!("The selected private keychain changed"))?;
            add(&keychain, account, value)
        })
    })
    .await
    .map_err(|_| anyhow::anyhow!("Script vault import confirmation was lost"))?
}

fn import(
    namespace: Uuid,
    name: &ScriptSecretName,
    mut input: impl Read,
    add: impl FnOnce(&str, ImportValue) -> Result<()>,
) -> Result<()> {
    let mut bytes = Zeroizing::new(vec![0; MAX_SECRET_BYTES + 1]);
    let mut used = 0;
    loop {
        let count = match input.read(&mut bytes[used..]) {
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => bail!("Reading the script vault input failed"),
        };
        if count == 0 {
            break;
        }
        used += count;
        if used > MAX_SECRET_BYTES {
            bail!("The script vault value exceeds the input limit");
        }
    }
    if used == 0 || std::str::from_utf8(&bytes[..used]).is_err() {
        bail!("The script vault value must be nonempty UTF-8");
    }
    bytes.truncate(used);
    add(&account_for(namespace, name), ImportValue(bytes))
}

fn add(keychain: &SecKeychain, account: &str, value: ImportValue) -> Result<()> {
    // The CFData retains the zeroizing allocation instead of copying the
    // plaintext into an ordinary Rust buffer. Security owns its native copy.
    let value = CFData::from_arc(Arc::new(value));
    // SAFETY: the dictionary retains these static Security constants and
    // selected objects through the synchronous call. No result is requested.
    let status = unsafe {
        let attributes = CFDictionary::from_CFType_pairs(&[
            (
                cf_key(kSecClass),
                cf_key(kSecClassGenericPassword).into_CFType(),
            ),
            (
                cf_key(kSecAttrService),
                CFString::new(SERVICE).into_CFType(),
            ),
            (
                cf_key(kSecAttrAccount),
                CFString::new(account).into_CFType(),
            ),
            (cf_key(kSecUseKeychain), keychain.clone().into_CFType()),
            (cf_key(kSecValueData), value.into_CFType()),
        ]);
        SecItemAdd(attributes.as_concrete_TypeRef(), std::ptr::null_mut())
    };
    match status {
        ERR_SEC_SUCCESS => Ok(()),
        ERR_SEC_DUPLICATE_ITEM => {
            bail!("The script vault entry already exists; no change was made")
        }
        _ => bail!("The selected keychain did not confirm the script vault import"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn imports_only_bounded_exact_input_to_the_same_account_as_readback() {
        let name = ScriptSecretName::parse("Synthetic/Test").unwrap();
        let namespace = Uuid::from_bytes([1; 16]);
        let expected = account_for(namespace, &name);
        let synthetic = b"synthetic-opaque-input\r\n";
        let mut inserts = 0;
        import(namespace, &name, synthetic.as_slice(), |account, value| {
            inserts += 1;
            assert_eq!(account, expected);
            assert!(
                value.as_ref() == synthetic,
                "input bytes must not be changed"
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(inserts, 1);

        let too_long = vec![b'x'; MAX_SECRET_BYTES + 1];
        for input in [&[][..], &[0xff][..], too_long.as_slice()] {
            assert!(import(namespace, &name, input, |_, _| {
                panic!("an invalid input reached the selected store")
            })
            .is_err());
        }
    }
}
