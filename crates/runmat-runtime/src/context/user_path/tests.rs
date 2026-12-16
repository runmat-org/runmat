use super::*;

#[test]
fn typed_default_clear_and_exact_custom_text_are_distinct() {
    assert_eq!(
        UserPathMutation::Reset.into_setting().unwrap(),
        UserPathSetting::Default
    );
    assert_eq!(
        UserPathMutation::Clear.into_setting().unwrap(),
        UserPathSetting::Cleared
    );
    assert_eq!(
        UserPathMutation::Set("relative/MiXeD".into())
            .into_setting()
            .unwrap(),
        UserPathSetting::Custom("relative/MiXeD".into())
    );
    assert!(matches!(
        UserPathMutation::Set(String::new()).into_setting(),
        Err(UserPathServiceError::EmptyCustomPath)
    ));
}
