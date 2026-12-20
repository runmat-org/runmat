use super::*;

#[test]
fn relayed_requests_and_replies_decode_to_the_same_values() {
    let name = SecretName::parse("Team/Api").unwrap();
    let requests = [
        SecretVaultRequest::Read(name.clone()),
        SecretVaultRequest::List,
        SecretVaultRequest::Write {
            name: name.clone(),
            value: SecretValue::new("v-1".into()).unwrap(),
            overwrite: true,
        },
        SecretVaultRequest::Rename {
            from: name.clone(),
            to: SecretName::parse("Team/Other").unwrap(),
        },
    ];
    for request in &requests {
        let relayed = parse_request(&request_json(request)).unwrap();
        assert_eq!(request_json(&relayed), request_json(request));
    }
    let read = SecretVaultRequest::Read(name);
    let reply = reply_json(&Ok(SecretVaultReply::Value(
        SecretValue::new("v-1".into()).unwrap(),
    )));
    match parse_reply(&read, &reply).unwrap() {
        SecretVaultReply::Value(value) => assert_eq!(value.expose(), "v-1"),
        other => panic!("unexpected reply {other:?}"),
    }
    for error in [
        SecretVaultError::NotFound,
        SecretVaultError::Unavailable,
        SecretVaultError::HostFailure("keychain locked".into()),
    ] {
        let reply = reply_json(&Err(error.clone()));
        assert_eq!(parse_reply(&read, &reply).unwrap_err(), error);
    }
    assert!(parse_request(&json!({"op": "drop"})).is_err());
}

#[test]
fn requests_and_replies_round_trip_through_json() {
    let name = SecretName::parse("Team/Api").unwrap();
    let metadata = vec![("Owner".to_string(), json!(["ops"]))];
    let request = SecretVaultRequest::WriteMetadata {
        name: name.clone(),
        metadata: metadata.clone(),
    };
    assert_eq!(
        request_json(&request),
        json!({"op": "writeMetadata", "name": "Team/Api", "metadata": [["Owner", ["ops"]]]})
    );
    let read = SecretVaultRequest::ReadMetadata(name.clone());
    match parse_reply(&read, &json!({"metadata": [["Owner", ["ops"]]]})).unwrap() {
        SecretVaultReply::Metadata(parsed) => assert_eq!(parsed, metadata),
        other => panic!("{other:?}"),
    }
    let missing = SecretVaultRequest::Read(name);
    assert_eq!(
        parse_reply(&missing, &json!({"error": "NotFound"})).unwrap_err(),
        SecretVaultError::NotFound
    );
    assert_eq!(
        parse_reply(&missing, &json!({})).unwrap_err(),
        SecretVaultError::InvalidResponse
    );
}

#[test]
fn server_codes_map_to_refusals() {
    let code = |body: &str| server_error_code(body.as_bytes());
    assert_eq!(
        code(r#"{"error":{"code":"secret_vault.not_found","message":"m"}}"#).as_deref(),
        Some("secret_vault.not_found")
    );
    assert_eq!(code("not json"), None);
    for (status, text, expected) in [
        (404, "secret_vault.not_found", SecretVaultError::NotFound),
        (
            409,
            "secret_vault.already_exists",
            SecretVaultError::AlreadyExists,
        ),
        (
            400,
            "secret_vault.invalid_name",
            SecretVaultError::InvalidName,
        ),
        (
            413,
            "secret_vault.value_too_large",
            SecretVaultError::ValueTooLarge,
        ),
        (503, "secret_vault.disabled", SecretVaultError::Unavailable),
        (
            503,
            "secret_vault.key_provider_unavailable",
            SecretVaultError::Unavailable,
        ),
        (410, "secret_vault.deleted", SecretVaultError::Unavailable),
    ] {
        assert_eq!(server_refusal(status, Some(text)), expected, "{text}");
    }
    assert_eq!(
        server_refusal(500, Some("secret_vault.failed")),
        SecretVaultError::HostFailure(
            "the RunMat Server refused the request (HTTP 500, secret_vault.failed)".into()
        )
    );
    assert_eq!(
        server_refusal(401, Some("<script>")),
        SecretVaultError::HostFailure(
            "the RunMat Server refused the request (HTTP 401, unrecognized code)".into()
        )
    );
    assert_eq!(
        server_refusal(502, None),
        SecretVaultError::HostFailure("the RunMat Server refused the request (HTTP 502)".into())
    );
}
