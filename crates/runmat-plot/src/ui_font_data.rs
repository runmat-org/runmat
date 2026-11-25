//! The bytes of the UI font faces (Inter, SIL Open Font License 1.1,
//! `assets/fonts/Inter-OFL.txt`).
//!
//! The overlay installs these faces for app controls; the runtime loads the
//! same faces to lay out text inside SVG Icon files, so icon text matches the
//! control text on every host.

/// Inter Regular.
pub static INTER_REGULAR: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
/// Inter Medium.
pub static INTER_MEDIUM: &[u8] = include_bytes!("../assets/fonts/Inter-Medium.ttf");
/// Inter SemiBold.
pub static INTER_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/Inter-SemiBold.ttf");

/// Every UI face, regular first.
pub fn faces() -> [&'static [u8]; 3] {
    [INTER_REGULAR, INTER_MEDIUM, INTER_SEMIBOLD]
}
