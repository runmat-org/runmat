//! Immutable paint data for an exact Figure menu-bar revision. No live
//! receiver, callback, context popup, or serialized Figure data lives here.

use runmat_value::GraphicsSceneLease;
use std::sync::Arc;
use std::{borrow::Cow, ops::Range};

pub const MAX_MENU_ITEMS: u32 = 64;

/// A focused host menu input. The selected presenter still decides whether
/// the current painted menu and input lease admit it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MenuKey {
    Hints(bool),
    Mnemonic(char),
    Accelerator(char),
    Dismiss,
    OpenContext,
}
pub const MAX_MENU_TEXT_BYTES: usize = 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuBarItem {
    pub slot: u32,
    pub parent_slot: Option<u32>,
    pub text: String,
    pub tooltip: String,
    pub foreground: Option<[u8; 3]>,
    pub accelerator: Option<char>,
    pub has_callback: bool,
    pub visible: bool,
    pub enabled: bool,
    pub checked: bool,
    pub separator: bool,
}

pub(crate) struct MenuCaption<'a> {
    pub(crate) text: Cow<'a, str>,
    /// UTF-8 range in the visible label; users read back the authored text.
    pub(crate) mnemonic: Option<Range<usize>>,
}

impl MenuBarItem {
    pub(crate) fn mnemonic(&self) -> Option<char> {
        let caption = self.caption();
        caption.text[caption.mnemonic?].chars().next()
    }

    pub(crate) fn caption(&self) -> MenuCaption<'_> {
        let raw = self.text.as_str();
        let raw = match raw.strip_prefix('\\') {
            Some(word @ ("default" | "factory" | "remove")) => word,
            _ => raw,
        };
        if !raw.contains('&') {
            return MenuCaption {
                text: Cow::Borrowed(raw),
                mnemonic: None,
            };
        }
        let mut text = String::with_capacity(raw.len());
        let mut mnemonic = None;
        let mut characters = raw.chars().peekable();
        while let Some(character) = characters.next() {
            match (character, characters.peek().copied()) {
                ('&', Some('&')) => {
                    characters.next();
                    text.push('&');
                }
                ('&', Some(letter)) if mnemonic.is_none() && !letter.is_control() => {
                    characters.next();
                    let start = text.len();
                    text.push(letter);
                    mnemonic = Some(start..text.len());
                }
                _ => text.push(character),
            }
        }
        MenuCaption {
            text: Cow::Owned(text),
            mnemonic,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MenuBarFrame {
    revision: GraphicsSceneLease,
    items: Arc<[MenuBarItem]>,
}

impl MenuBarFrame {
    /// Parents must be present before children; sibling order is the order in
    /// the provided frame. Slots are paint coordinates, not handle leases.
    pub fn new(revision: GraphicsSceneLease, items: Vec<MenuBarItem>) -> Option<Self> {
        if items.is_empty() || items.len() > MAX_MENU_ITEMS as usize {
            return None;
        }
        let mut admitted = 0_u64;
        for item in &items {
            if item.slot >= MAX_MENU_ITEMS
                || item.text.len() > MAX_MENU_TEXT_BYTES
                || item.tooltip.len() > super::app_control::MAX_APP_CONTROL_TEXT_BYTES
                || item.accelerator.is_some_and(char::is_control)
                || admitted & (1_u64 << item.slot) != 0
                || item.parent_slot.is_some_and(|parent| {
                    parent >= MAX_MENU_ITEMS || admitted & (1_u64 << parent) == 0
                })
            {
                return None;
            }
            admitted |= 1_u64 << item.slot;
        }
        Some(Self {
            revision,
            items: items.into(),
        })
    }

    pub fn revision(&self) -> &GraphicsSceneLease {
        &self.revision
    }

    pub fn items(&self) -> &[MenuBarItem] {
        &self.items
    }

    pub fn admits_mnemonic(&self, slot: u32, key: char) -> bool {
        self.items.iter().all(|item| item.mnemonic().is_some())
            && self.items.iter().any(|item| {
                item.slot == slot
                    && item.visible
                    && item.enabled
                    && item
                        .mnemonic()
                        .is_some_and(|letter| letter.to_lowercase().eq(key.to_lowercase()))
            })
    }

    /// Keep the identical labels and hierarchy but retire the presentation
    /// authority after changing an action. Keyboard eligibility follows the
    /// same committed callback claim as pointer input.
    pub fn revise_callback(&self, slot: u32, has_callback: bool) -> Self {
        let items = if self
            .items
            .iter()
            .any(|item| item.slot == slot && item.has_callback != has_callback)
        {
            self.items
                .iter()
                .cloned()
                .map(|mut item| {
                    if item.slot == slot {
                        item.has_callback = has_callback;
                    }
                    item
                })
                .collect()
        } else {
            self.items.clone()
        };
        Self {
            revision: GraphicsSceneLease::candidate(self.revision.figure()),
            items,
        }
    }

    /// A shortcut can reach a conceptual leaf even if its submenu is closed.
    /// Hidden or disabled ancestors, duplicate active keys and parent menus
    /// suppress activation. Matching uses the host's logical character.
    pub fn active_accelerator(&self, key: char) -> Option<u32> {
        let mut eligible = self.items.iter().filter(|item| {
            self.is_accelerator_item(item.slot)
                && item
                    .accelerator
                    .is_some_and(|candidate| candidate.to_lowercase().eq(key.to_lowercase()))
        });
        let first = eligible.next()?;
        eligible.next().is_none().then_some(first.slot)
    }

    pub fn is_accelerator_item(&self, slot: u32) -> bool {
        let Some(item) = self.items.iter().find(|item| item.slot == slot) else {
            return false;
        };
        if item.parent_slot.is_none()
            || !item.has_callback
            || item.accelerator.is_none()
            || self
                .items
                .iter()
                .any(|child| child.parent_slot == Some(slot))
        {
            return false;
        }
        let mut next = Some(item);
        while let Some(current) = next {
            if !current.visible || !current.enabled {
                return false;
            }
            next = current
                .parent_slot
                .and_then(|parent| self.items.iter().find(|node| node.slot == parent));
        }
        true
    }

    pub(super) fn retained_bytes(&self) -> Option<usize> {
        let base = super::clone_budget::arc_slice::<MenuBarItem>(self.items.len())?;
        self.items.iter().try_fold(base, |n, item| {
            n.checked_add(item.text.capacity())?
                .checked_add(item.tooltip.capacity())
        })
    }
}
