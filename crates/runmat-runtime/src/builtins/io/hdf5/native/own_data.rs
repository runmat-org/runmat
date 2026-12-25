//! Files that hold all of their own data.
//!
//! An HDF5 file can name other files: by a link in a group, a dataset's external storage, or a
//! virtual dataset. The library opens those by itself, past the session's view of its project.
//! A computation-only session therefore reads a file only after every object in it was found to
//! hold its own data. Finding out follows no link: a group lists what kind each link is, and a
//! dataset's creation settings name its other files, before the library opens any of them.

use hdf5::filters::Filter;
use hdf5::plist::dataset_create::Layout;
use hdf5::{Dataset, File, Group, LinkType};

/// How deep groups may be inside each other. Hard links can form a circle.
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

/// Checks `group` and everything below it.
pub(super) fn check_group(group: &Group) -> Result<()> {
    check_group_at(group, 0)
}

fn check_group_at(group: &Group, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(format!("has groups more than {MAX_DEPTH} deep"));
    }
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
    for (name, _) in members {
        if let Ok(dataset) = group.dataset(&name) {
            check_dataset(&dataset)?;
        } else if let Ok(group) = group.group(&name) {
            check_group_at(&group, depth + 1)?;
        }
        // What is left is a stored type, which holds no data.
    }
    Ok(())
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
    let filters = settings.get_filters().map_err(unreadable)?;
    if filters
        .iter()
        .any(|filter| matches!(filter, Filter::User(..)))
    {
        return Err("uses a compression that design values can't read. Save it again with gzip compression or none".into());
    }
    Ok(())
}

#[cfg(test)]
#[path = "own_data_tests.rs"]
mod tests;
