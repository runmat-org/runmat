//! Poll-local selection of the session's display presentation.

use super::FormatMode;
use crate::{ExactHostAllocationClaim, ExactHostAllocationPermit, ExactHostNumericAllocationError};
use runmat_execution::resource::ExactShared;
use runmat_thread_local::runmat_thread_local;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DisplaySpacing {
    #[default]
    Compact,
    Loose,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DisplayPresentation {
    pub numeric: FormatMode,
    pub spacing: DisplaySpacing,
    pub logical_words: bool,
    pub markup: bool,
}

impl DisplayPresentation {
    const DEFAULT: Self = Self {
        numeric: FormatMode::Short,
        spacing: DisplaySpacing::Compact,
        logical_words: false,
        markup: false,
    };

    pub fn logical(self, value: bool) -> &'static str {
        match (self.logical_words, value) {
            (true, true) => "true",
            (true, false) => "false",
            (false, true) => "1",
            (false, false) => "0",
        }
    }
}

/// The mutable presentation for one session, shared by nested invocations.
#[derive(Clone)]
pub struct DisplayFormatOwner(DisplayFormatBacking);

#[derive(Clone)]
enum DisplayFormatBacking {
    Ordinary(Rc<Cell<DisplayPresentation>>),
    Admitted(ExactShared<AdmittedDisplayFormat>),
}

struct AdmittedDisplayFormat {
    presentation: Cell<DisplayPresentation>,
    _claim: ExactHostAllocationClaim,
}

impl std::fmt::Debug for DisplayFormatOwner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("DisplayFormatOwner")
            .field(&self.cell().get())
            .finish()
    }
}

impl Default for DisplayFormatOwner {
    fn default() -> Self {
        Self::new(FormatMode::default())
    }
}

impl DisplayFormatOwner {
    pub fn new(mode: FormatMode) -> Self {
        Self::with_presentation(DisplayPresentation {
            numeric: mode,
            ..DisplayPresentation::DEFAULT
        })
    }

    pub fn with_presentation(presentation: DisplayPresentation) -> Self {
        Self(DisplayFormatBacking::Ordinary(Rc::new(Cell::new(
            presentation,
        ))))
    }

    pub fn admitted_requested_bytes() -> usize {
        ExactShared::<AdmittedDisplayFormat>::requested_bytes()
    }

    pub fn try_admit_presentation(
        presentation: DisplayPresentation,
        permit: &dyn ExactHostAllocationPermit,
    ) -> Result<Self, ExactHostNumericAllocationError> {
        let claim = permit.reserve_exact_claim(Self::admitted_requested_bytes())?;
        let owner = ExactShared::try_new(AdmittedDisplayFormat {
            presentation: Cell::new(presentation),
            _claim: claim,
        })
        .map_err(|_| ExactHostNumericAllocationError::AllocationFailed)?;
        Ok(Self(DisplayFormatBacking::Admitted(owner)))
    }

    pub fn same_owner(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (DisplayFormatBacking::Ordinary(a), DisplayFormatBacking::Ordinary(b)) => {
                Rc::ptr_eq(a, b)
            }
            (DisplayFormatBacking::Admitted(a), DisplayFormatBacking::Admitted(b)) => a.ptr_eq(b),
            _ => false,
        }
    }

    fn cell(&self) -> &Cell<DisplayPresentation> {
        match &self.0 {
            DisplayFormatBacking::Ordinary(cell) => cell,
            DisplayFormatBacking::Admitted(owner) => &owner.get().presentation,
        }
    }

    pub fn get(&self) -> FormatMode {
        self.cell().get().numeric
    }

    pub fn set(&self, mode: FormatMode) {
        let mut presentation = self.cell().get();
        presentation.numeric = mode;
        self.cell().set(presentation);
    }

    pub fn spacing(&self) -> DisplaySpacing {
        self.cell().get().spacing
    }

    pub fn set_spacing(&self, spacing: DisplaySpacing) {
        let mut presentation = self.cell().get();
        presentation.spacing = spacing;
        self.cell().set(presentation);
    }
}

runmat_thread_local! {
    static SELECTED_OWNER: RefCell<Option<DisplayFormatOwner>> = const { RefCell::new(None) };
    static BARE_FORMAT: Cell<DisplayPresentation> = const { Cell::new(DisplayPresentation::DEFAULT) };
}

/// Restore the previous selection after one synchronous poll or nested call.
#[must_use]
pub struct DisplayFormatSelectionGuard {
    previous: Option<DisplayFormatOwner>,
}

impl Drop for DisplayFormatSelectionGuard {
    fn drop(&mut self) {
        SELECTED_OWNER.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

/// Select the owner itself, not a copied mode. Setters remain visible to every
/// nested invocation sharing that owner and survive suspension of this poll.
pub fn select_display_format_owner(owner: &DisplayFormatOwner) -> DisplayFormatSelectionGuard {
    select_optional_display_format_owner(Some(owner))
}

/// Explicitly select the bare fallback without inheriting a foreign session.
pub fn select_optional_display_format_owner(
    owner: Option<&DisplayFormatOwner>,
) -> DisplayFormatSelectionGuard {
    let previous = SELECTED_OWNER.with(|slot| slot.replace(owner.cloned()));
    DisplayFormatSelectionGuard { previous }
}

pub fn set_display_format(mode: FormatMode) {
    let mut presentation = get_display_presentation();
    presentation.numeric = mode;
    set_display_presentation(presentation);
}

pub fn get_display_format() -> FormatMode {
    get_display_presentation().numeric
}

pub fn set_display_spacing(spacing: DisplaySpacing) {
    let mut presentation = get_display_presentation();
    presentation.spacing = spacing;
    set_display_presentation(presentation);
}

pub fn get_display_presentation() -> DisplayPresentation {
    let selected = SELECTED_OWNER.with(|slot| slot.borrow().clone());
    selected.map_or_else(|| BARE_FORMAT.with(Cell::get), |owner| owner.cell().get())
}

fn set_display_presentation(presentation: DisplayPresentation) {
    let selected = SELECTED_OWNER.with(|slot| slot.borrow().clone());
    if let Some(owner) = selected {
        owner.cell().set(presentation);
    } else {
        BARE_FORMAT.with(|slot| slot.set(presentation));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_selection_updates_owner_and_restores_caller_and_bare_fallback() {
        let prior_bare = get_display_format();
        set_display_format(FormatMode::Short);
        let parent = DisplayFormatOwner::new(FormatMode::Long);
        let child = DisplayFormatOwner::new(FormatMode::Rational);

        let parent_scope = select_display_format_owner(&parent);
        assert_eq!(get_display_format(), FormatMode::Long);
        set_display_format(FormatMode::Hex);
        assert_eq!(parent.get(), FormatMode::Hex);

        let child_scope = select_display_format_owner(&child);
        assert_eq!(get_display_format(), FormatMode::Rational);
        set_display_format(FormatMode::LongG);
        assert_eq!(child.get(), FormatMode::LongG);
        assert_eq!(parent.get(), FormatMode::Hex);
        drop(child_scope);

        assert_eq!(get_display_format(), FormatMode::Hex);
        drop(parent_scope);
        assert_eq!(get_display_format(), FormatMode::Short);
        set_display_format(prior_bare);
    }

    #[test]
    fn alternating_poll_selections_keep_independent_modes() {
        let left = DisplayFormatOwner::new(FormatMode::Short);
        let right = DisplayFormatOwner::new(FormatMode::Long);
        {
            let _poll = select_display_format_owner(&left);
            set_display_format(FormatMode::ShortE);
        }
        {
            let _poll = select_display_format_owner(&right);
            assert_eq!(get_display_format(), FormatMode::Long);
            set_display_format(FormatMode::Rational);
        }
        {
            let _poll = select_display_format_owner(&left);
            assert_eq!(get_display_format(), FormatMode::ShortE);
        }
        assert_eq!(right.get(), FormatMode::Rational);
    }
}
