use super::*;
use runmat_value::ObjectInstance;

#[test]
fn visible_class_and_fields_do_not_forge_socket_authority() {
    let detached = Value::Object(ObjectInstance::new(runmat_builtins::TCPCLIENT_CLASS));
    assert!(authority(&detached, runmat_builtins::TCPCLIENT_CLASS).is_none());
    assert!(authority(&detached, runmat_builtins::TCPSERVER_CLASS).is_none());
}
