//! Files that hold all of their own data.
//!
//! An HDF5 file can name other files: by a link in a group, a dataset's external storage, or a
//! virtual dataset. The library opens those by itself, past the session's view of its project.
//! A computation-only session therefore reads a file only after every object in it was found to
//! hold its own data. Finding out follows no link: a group lists what kind each link is, and a
//! dataset's creation settings name its other files, before the library opens any of them.

use hdf5::filters::Filter;
use hdf5::plist::dataset_create::Layout;
use hdf5::{Dataset, File, Group, LinkType, Location};
use std::collections::HashMap;

/// How deep groups may be inside each other.
const MAX_DEPTH: usize = 64;

const ELSEWHERE: &str = "takes data from other files or through links, which design values can't read. Save the data itself in one file in this project and read that file";

type Result<T> = std::result::Result<T, String>;

/// Whether the running code may read only files that hold their own data.
pub(super) fn required() -> bool {
    crate::context::computation_only::active()
}

/// Checks every object `file` reaches from its root, when the session asks for it.
pub(super) fn check_file(file: &File) -> Result<()> {
    if required() {
        check_group(file)
    } else {
        Ok(())
    }
}

/// An error once the running code is asked to stop.
pub(super) fn go_on() -> Result<()> {
    if crate::interrupt::is_cancelled() {
        Err("was being read when the calculation was stopped".into())
    } else {
        Ok(())
    }
}

/// Checks `group` and everything below it.
pub(super) fn check_group(group: &Group) -> Result<()> {
    check_group_at(group, 0, &mut Checked::default()).map(|_| ())
}

/// The objects a check came to, by file and place in it. Several hard links can lead to one
/// object, which is checked once. A group has the number of levels below it, or None while the
/// check is still under it.
type Checked = HashMap<(u64, String), Option<usize>>;

fn place(object: &Location) -> Result<(u64, String)> {
    let info = object
        .loc_info()
        .map_err(|error| format!("object can't be read: {error}"))?;
    // The library's token has no hash.
    Ok((info.fileno, format!("{:?}", info.token)))
}

/// Returns how many levels of groups are below `group`.
fn check_group_at(group: &Group, depth: usize, checked: &mut Checked) -> Result<usize> {
    let too_deep = || Err(format!("has groups more than {MAX_DEPTH} deep"));
    if depth > MAX_DEPTH {
        return too_deep();
    }
    let this = place(group)?;
    match checked.get(&this) {
        Some(None) => return Err("has a group that contains itself".into()),
        Some(Some(levels)) if depth + levels > MAX_DEPTH => return too_deep(),
        Some(Some(levels)) => return Ok(*levels),
        None => checked.insert(this.clone(), None),
    };
    let members = group
        .iter_visit_default(Vec::new(), |_, name, link, members| {
            members.push((name.to_owned(), link.link_type));
            true
        })
        .map_err(|error| format!("group can't be listed: {error}"))?;
    // A name with a slash would be looked up in another group, which isn't checked yet.
    if members
        .iter()
        .any(|(name, link)| *link != LinkType::Hard || name.contains('/'))
    {
        return Err(ELSEWHERE.into());
    }
    let mut levels = 0;
    for (name, _) in members {
        go_on()?;
        if let Ok(dataset) = group.dataset(&name) {
            if checked.insert(place(&dataset)?, Some(0)).is_none() {
                check_dataset(&dataset)?;
            }
        } else if let Ok(group) = group.group(&name) {
            levels = levels.max(1 + check_group_at(&group, depth + 1, checked)?);
        }
        // What is left is a stored type, which holds no data.
    }
    checked.insert(this, Some(levels));
    Ok(levels)
}

/// Checks one dataset. A filter the library doesn't have built in would be loaded as a program.
pub(super) fn check_dataset(dataset: &Dataset) -> Result<()> {
    let unreadable = |error: hdf5::Error| format!("dataset can't be read: {error}");
    let settings = dataset.create_plist().map_err(unreadable)?;
    if settings.get_layout().map_err(unreadable)? == Layout::Virtual
        || !settings.get_external().map_err(unreadable)?.is_empty()
    {
        return Err(ELSEWHERE.into());
    }
    if needs_outside_filter(&settings.get_filters().map_err(unreadable)?) {
        return Err("uses a compression that design values can't read. Save it again with gzip compression or none".into());
    }
    Ok(())
}

/// Whether the library would look outside for one of these filters. It does so while it reads or
/// writes the data; its built-in filters are the ones this names. macOS builds have no szip.
fn needs_outside_filter(filters: &[Filter]) -> bool {
    filters.iter().any(|filter| match filter {
        Filter::User(..) => true,
        Filter::SZip(..) => cfg!(target_os = "macos"),
        _ => false,
    })
}

/// Refuses to read or write `dataset` in a run that may not reach outside RunMat, when the library
/// would load a filter for it. The sources of a virtual dataset can need one too.
pub(super) fn admit_filters(
    builtin: &'static str,
    dataset: &Dataset,
) -> std::result::Result<(), crate::RuntimeError> {
    use crate::context::outside_effects::{refuse_outside_filter, refused_here};
    if !refused_here() {
        return Ok(());
    }
    let built_in = || -> hdf5::Result<bool> {
        let settings = dataset.create_plist()?;
        Ok(settings.get_layout()? != Layout::Virtual
            && !needs_outside_filter(&settings.get_filters()?))
    };
    match built_in() {
        Ok(true) => Ok(()),
        // Settings that can't be read don't show that the library has every filter.
        Ok(false) | Err(_) => Err(refuse_outside_filter(builtin)),
    }
}

#[cfg(test)]
#[path = "own_data_tests.rs"]
mod tests;
