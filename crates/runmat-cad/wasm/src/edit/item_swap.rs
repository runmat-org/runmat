//! The replace half of Edit on an item a command adds by name (an assembly envelope, a part's
//! representation): after the reopened command ran, the item it wrote takes the edited item's
//! place in its list.

use super::model;
use runmat_cad::syntax::edit::EditFailure;
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;

/// In `after`, the item the command wrote replaces the one named `name` in `before`: it takes
/// that item's place, keeps what it leaves empty (a list the form doesn't fill), and takes its
/// name unless the form named the new item (`typed`, a rename). With `removed`, the command ran
/// with the old item taken out first, so the written item may carry the old name; otherwise the
/// old item is still there and an item the command changed in place needs nothing.
pub(crate) fn swap_in<T: Serialize + DeserializeOwned>(
    before: &[T],
    after: &mut Vec<T>,
    key: &str,
    name: &str,
    typed: Option<&str>,
    removed: bool,
) -> Result<(), EditFailure> {
    let name_of = |t: &T| -> String {
        match serde_json::to_value(t).unwrap_or_default().get(key) {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => String::new(),
        }
    };
    let Some(at) = before.iter().position(|t| name_of(t) == name) else {
        return Ok(());
    };
    let old_names: Vec<String> = before
        .iter()
        .map(name_of)
        .filter(|n| !removed || n != name)
        .collect();
    let Some(added) = after.iter().position(|t| !old_names.contains(&name_of(t))) else {
        return Ok(());
    };
    let new = after.remove(added);
    let slot = if removed {
        at.min(after.len())
    } else {
        match after.iter().position(|t| name_of(t) == name) {
            Some(slot) => slot,
            None => {
                after.insert(added, new);
                return Ok(());
            }
        }
    };
    let old = serde_json::to_value(&before[at]).map_err(|e| model(e.to_string()))?;
    let mut merged = serde_json::to_value(&new).map_err(|e| model(e.to_string()))?;
    if let (Value::Object(m), Value::Object(o)) = (&mut merged, &old) {
        for (k, v) in o {
            let empty = match m.get(k) {
                None | Some(Value::Null) => true,
                Some(Value::Array(a)) => a.is_empty(),
                Some(Value::Object(x)) => x.is_empty(),
                _ => false,
            };
            if empty {
                m.insert(k.clone(), v.clone());
            }
        }
        let renamed = typed.is_some_and(|t| m.get(key).and_then(Value::as_str) == Some(t));
        if !renamed {
            m.insert(key.into(), old[key].clone());
        }
    }
    let merged: T = serde_json::from_value(merged).map_err(|e| model(e.to_string()))?;
    if removed {
        after.insert(slot, merged);
    } else {
        after[slot] = merged;
    }
    Ok(())
}
