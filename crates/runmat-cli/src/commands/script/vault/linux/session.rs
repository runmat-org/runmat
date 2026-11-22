//! Secret Service encrypted-session algorithm. The caller owns all D-Bus
//! authority: this module never selects, connects to, or starts a service.

use super::{VaultResult, MAX_VALUE_BYTES};
use openssl::{
    bn::{BigNum, BigNumContext},
    derive::Deriver,
    dh::Dh,
    md::Md,
    pkey::{Id, PKey, Private},
    pkey_ctx::PkeyCtx,
    symm::{Cipher, Crypter, Mode},
};
use runmat_runtime::context::ScriptVaultError;
use std::cmp::Ordering;
use zbus::zvariant::OwnedObjectPath;
use zeroize::Zeroizing;

pub(super) const ALGORITHM: &str = "dh-ietf1024-sha256-aes128-cbc-pkcs7";
const SHARED_BYTES: usize = 128;
const AES_BLOCK: usize = 16;
const GROUP_PRIME: &str = concat!(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74",
    "020BBEA63B139B22514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F1437",
    "4FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED",
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE65381FFFFFFFFFFFFFFFF",
);

pub(super) struct Handshake(Dh<Private>);

impl Handshake {
    pub(super) fn new() -> VaultResult<Self> {
        let dh = group()?.generate_key().map_err(host)?;
        Ok(Self(dh))
    }

    pub(super) fn public_bytes(&self) -> Vec<u8> {
        self.0.public_key().to_vec()
    }

    pub(super) fn complete(self, peer: &[u8]) -> VaultResult<SessionKey> {
        if peer.is_empty() || peer.len() > SHARED_BYTES {
            return Err(ScriptVaultError::InvalidResponse);
        }
        let peer = BigNum::from_slice(peer).map_err(host)?;
        let one = BigNum::from_u32(1).map_err(host)?;
        let mut last = BigNum::new().map_err(host)?;
        last.checked_sub(self.0.prime_p(), &one).map_err(host)?;
        if peer.ucmp(&one) != Ordering::Greater || peer.ucmp(&last) != Ordering::Less {
            return Err(ScriptVaultError::InvalidResponse);
        }
        let q = self.0.prime_q().ok_or(ScriptVaultError::HostFailure)?;
        let mut scratch = BigNumContext::new().map_err(host)?;
        let mut power = BigNum::new().map_err(host)?;
        power
            .mod_exp(&peer, q, self.0.prime_p(), &mut scratch)
            .map_err(host)?;
        if power.ucmp(&one) != Ordering::Equal {
            return Err(ScriptVaultError::InvalidResponse);
        }
        let peer = PKey::from_dh(group()?.set_public_key(peer).map_err(host)?).map_err(host)?;
        let key = PKey::from_dh(self.0).map_err(host)?;
        let mut derive = Deriver::new(&key).map_err(host)?;
        derive.set_peer(&peer).map_err(host)?;
        let mut shared = Zeroizing::new([0u8; SHARED_BYTES]);
        let written = derive.derive(&mut shared[..]).map_err(host)?;
        if !(1..=SHARED_BYTES).contains(&written) {
            return Err(ScriptVaultError::InvalidResponse);
        }
        // Secret Service derives HKDF from the DH integer padded to the group size.
        shared.copy_within(0..written, SHARED_BYTES - written);
        shared[..SHARED_BYTES - written].fill(0);
        let mut hkdf = PkeyCtx::new_id(Id::HKDF).map_err(host)?;
        hkdf.derive_init().map_err(host)?;
        hkdf.set_hkdf_md(Md::sha256()).map_err(host)?;
        hkdf.set_hkdf_key(&shared[..]).map_err(host)?;
        let mut cipher_key = Zeroizing::new([0u8; AES_BLOCK]);
        if hkdf.derive(Some(&mut cipher_key[..])).map_err(host)? != AES_BLOCK {
            return Err(ScriptVaultError::HostFailure);
        }
        Ok(SessionKey(cipher_key))
    }
}

fn group() -> VaultResult<Dh<openssl::pkey::Params>> {
    let p = BigNum::from_hex_str(GROUP_PRIME).map_err(host)?;
    let one = BigNum::from_u32(1).map_err(host)?;
    let mut p_minus_one = BigNum::new().map_err(host)?;
    p_minus_one.checked_sub(&p, &one).map_err(host)?;
    let mut q = BigNum::new().map_err(host)?;
    q.rshift1(&p_minus_one).map_err(host)?;
    Dh::from_pqg(p, Some(q), BigNum::from_u32(2).map_err(host)?).map_err(host)
}

// The D-Bus Secret tuple is (session object path, algorithm parameters,
// encrypted bytes, content type). No plaintext is sent in this reply.
pub(super) type WireSecret = (OwnedObjectPath, Vec<u8>, Vec<u8>, String);

pub(super) struct SessionKey(Zeroizing<[u8; AES_BLOCK]>);

impl SessionKey {
    #[cfg(test)]
    pub(super) fn encrypt_fixture(&self, value: &[u8], iv: &[u8]) -> VaultResult<Vec<u8>> {
        openssl::symm::encrypt(Cipher::aes_128_cbc(), &self.0[..], Some(iv), value).map_err(host)
    }

    pub(super) fn decrypt(
        &self,
        expected: &OwnedObjectPath,
        (session, iv, ciphertext, mime): WireSecret,
    ) -> VaultResult<Zeroizing<Vec<u8>>> {
        if ciphertext.len() > MAX_VALUE_BYTES + AES_BLOCK {
            return Err(ScriptVaultError::ValueTooLarge);
        }
        if &session != expected
            || iv.len() != AES_BLOCK
            || ciphertext.is_empty()
            || ciphertext.len() % AES_BLOCK != 0
            || !matches!(
                mime.as_str(),
                "text/plain" | "text/plain; charset=utf8" | "text/plain; charset=utf-8"
            )
        {
            return Err(ScriptVaultError::InvalidResponse);
        }
        let mut decrypt =
            Crypter::new(Cipher::aes_128_cbc(), Mode::Decrypt, &self.0[..], Some(&iv))
                .map_err(host)?;
        // Clear all output bytes on success or a late validation/decrypt error.
        let mut plaintext = Zeroizing::new(vec![0u8; ciphertext.len() + AES_BLOCK]);
        let data = decrypt
            .update(&ciphertext, &mut plaintext[..])
            .map_err(|_| ScriptVaultError::InvalidResponse)?;
        let tail = decrypt
            .finalize(&mut plaintext[data..])
            .map_err(|_| ScriptVaultError::InvalidResponse)?;
        let size = data
            .checked_add(tail)
            .ok_or(ScriptVaultError::InvalidResponse)?;
        if size > MAX_VALUE_BYTES {
            return Err(ScriptVaultError::ValueTooLarge);
        }
        plaintext.truncate(size);
        Ok(plaintext)
    }
}

fn host(_: openssl::error::ErrorStack) -> ScriptVaultError {
    ScriptVaultError::HostFailure
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encrypted_selected_session_binds_and_decodes_only_the_original_reply() {
        let client = Handshake::new().unwrap();
        let service = Handshake::new().unwrap();
        let service_public = service.public_bytes();
        let server_key = service.complete(&client.public_bytes()).unwrap();
        let client_key = client.complete(&service_public).unwrap();
        let origin =
            OwnedObjectPath::try_from("/org/freedesktop/secrets/session/selected").unwrap();
        let foreign =
            OwnedObjectPath::try_from("/org/freedesktop/secrets/session/foreign").unwrap();
        let iv = vec![7; AES_BLOCK];
        let synthetic = b"synthetic-session-fixture\n";
        let ciphertext = server_key.encrypt_fixture(synthetic, &iv).unwrap();
        let reply = |path: &OwnedObjectPath, mime: &str| {
            (
                path.clone(),
                iv.clone(),
                ciphertext.clone(),
                mime.to_owned(),
            )
        };
        let bytes = client_key
            .decrypt(&origin, reply(&origin, "text/plain; charset=utf-8"))
            .unwrap();
        assert!(bytes.as_slice() == synthetic);
        assert!(matches!(
            client_key.decrypt(&origin, reply(&foreign, "text/plain")),
            Err(ScriptVaultError::InvalidResponse)
        ));
        assert!(matches!(
            client_key.decrypt(&origin, reply(&origin, "application/octet-stream")),
            Err(ScriptVaultError::InvalidResponse)
        ));
        assert!(matches!(
            client_key.decrypt(
                &origin,
                (
                    origin.clone(),
                    iv,
                    vec![0; MAX_VALUE_BYTES + AES_BLOCK + 1],
                    "text/plain".into()
                )
            ),
            Err(ScriptVaultError::ValueTooLarge)
        ));
    }

    #[test]
    fn encrypted_selected_session_rejects_invalid_dh_shares() {
        let prime = BigNum::from_hex_str(GROUP_PRIME).unwrap().to_vec();
        assert_eq!(prime.len(), SHARED_BYTES);
        for bad in [&[][..], &[0][..], &[1][..], prime.as_slice()] {
            assert!(matches!(
                Handshake::new().unwrap().complete(bad),
                Err(ScriptVaultError::InvalidResponse)
            ));
        }
    }
}
