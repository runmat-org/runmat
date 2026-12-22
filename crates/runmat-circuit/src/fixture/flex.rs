//! Flex boards the flex checks are tested on, as layouts.

/// Two rigid islands joined by a thin tail with two opposing folds. Two inner foils run
/// through; at the far end the tail comes out as a plug whose contacts are on an inner foil,
/// open through a coverlay window and backed by a stiffener.
pub const RIGID_FLEX_LAYOUT: &str = include_str!("flex/rigid_flex.circuit.layout");

/// A one-sided side-key flex: a backed connector tongue, one fold, and key contacts over
/// mounting tape.
pub const SIDE_KEY_LAYOUT: &str = include_str!("flex/side_key.circuit.layout");
