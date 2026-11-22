#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(target_arch = "wasm32")]
mod wasm;
#[cfg(test)]
mod workspace_wire;
mod workspace_streaming;

#[cfg(not(target_arch = "wasm32"))]
pub use native::{
    NativeWorkspaceAuth, NativeWorkspaceCredential, RemoteFsConfig, RemoteFsProvider,
};
#[cfg(target_arch = "wasm32")]
pub use wasm::{RemoteFsConfig, RemoteFsProvider};
