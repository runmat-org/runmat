use super::*;
use crate::execution::value_codec::encode_durable_value;
use runmat_value::Value;

#[test]
fn repeated_defaults_first_wins_and_user_path_is_a_distinct_revision() {
    let document = PreferenceDocument::empty();
    let first = encode_durable_value(&Value::Num(1.0)).unwrap();
    let later = encode_durable_value(&Value::Num(2.0)).unwrap();
    let (updated, result) = apply(
        document,
        DocumentMutation::ReadOrCreate {
            group: "app".into(),
            names: vec!["same".into(), "same".into()],
            defaults: Some(vec![Some(first.clone()), Some(later)]),
        },
    )
    .unwrap();
    assert!(result.changed);
    assert_eq!(result.values, vec![first.clone(), first]);
    let (document, setting) = apply(
        updated,
        DocumentMutation::UserPath(UserPathSetting::Custom("Rel/Exact".into())),
    )
    .unwrap();
    assert_eq!(setting.user_path.unwrap().revision, 1);
    assert_eq!(document.groups["app"].len(), 1);
    assert_eq!(
        document.user_path,
        UserPathSetting::Custom("Rel/Exact".into())
    );
}

#[test]
fn empty_set_does_not_create_a_group_or_require_publication() {
    let (document, prepared) = apply(
        PreferenceDocument::empty(),
        DocumentMutation::Set {
            group: "app".into(),
            entries: Vec::new(),
        },
    )
    .unwrap();
    assert!(document.groups.is_empty());
    assert!(!prepared.changed);
    assert!(prepared.values.is_empty());
    assert!(prepared.user_path.is_none());
}
