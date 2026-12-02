//! Catalog entries for the app control, layout and menu constructors.

use crate::*;

mod shared;
mod uilabel;
pub use uilabel::*;
mod uibutton;
pub use uibutton::*;
mod uicheckbox;
pub use uicheckbox::*;
mod uieditfield;
pub use uieditfield::*;
mod uicontrol;
pub use uicontrol::*;
mod uitabgroup;
pub use uitabgroup::*;
mod uitab;
pub use uitab::*;
mod uigridlayout;
pub use uigridlayout::*;
mod uimenu;
pub use uimenu::*;
mod uicontextmenu;
pub use uicontextmenu::*;
mod uipanel;
pub use uipanel::*;
mod uibuttongroup;
pub use uibuttongroup::*;
mod uistyle;
pub use uistyle::*;
mod inspect;
pub use inspect::*;

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &UILABEL_CATALOG_ENTRY,
    &UIBUTTON_CATALOG_ENTRY,
    &UICHECKBOX_CATALOG_ENTRY,
    &UIEDITFIELD_CATALOG_ENTRY,
    &UICONTROL_CATALOG_ENTRY,
    &UITABGROUP_CATALOG_ENTRY,
    &UITAB_CATALOG_ENTRY,
    &UIGRIDLAYOUT_CATALOG_ENTRY,
    &UIMENU_CATALOG_ENTRY,
    &UICONTEXTMENU_CATALOG_ENTRY,
    &UIPANEL_CATALOG_ENTRY,
    &UIBUTTONGROUP_CATALOG_ENTRY,
    &UISTYLE_CATALOG_ENTRY,
    &ADDSTYLE_CATALOG_ENTRY,
    &REMOVESTYLE_CATALOG_ENTRY,
    &INSPECT_CATALOG_ENTRY,
];
