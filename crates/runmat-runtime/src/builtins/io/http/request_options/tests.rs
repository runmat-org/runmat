use super::*;

#[test]
fn direct_api_key_spellings_remain_query_names() {
    assert_eq!(
        RequestOptionName::decode("KeyName"),
        RequestOptionName::Query("KeyName".into())
    );
    assert_eq!(
        RequestOptionName::decode("Timeout"),
        RequestOptionName::Field(WebOptionField::Timeout)
    );
}
