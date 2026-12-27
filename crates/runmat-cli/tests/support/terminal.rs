//! Runs a command in a terminal of its own and types answers to its questions.
use std::process::{Command, Output};

pub const CTRL_C: &str = "\u{3}";

/// Ends the command itself when it takes longer than its limit, so no test waits for good.
const TERMINAL: &str = r#"
import json, os, pty, select, sys, time
answers, limit, argv = json.loads(sys.argv[1]), float(sys.argv[2]), sys.argv[3:]
pid, screen = pty.fork()
if pid == 0:
    os.execv(argv[0], argv)
shown, asked, end = b"", 0, time.time() + limit
while time.time() < end:
    if select.select([screen], [], [], 0.2)[0]:
        try:
            more = os.read(screen, 65536)
        except OSError:
            break
        if not more:
            break
        shown += more
    if shown.count(b"[y/N]") > asked and asked < len(answers):
        text, wait = answers[asked]
        asked += 1
        time.sleep(wait)
        os.write(screen, text.encode())
        end = time.time() + limit
else:
    os.kill(pid, 9)
    shown += b"\nthe command went on past the limit of this test\n"
status = os.waitpid(pid, 0)[1]
sys.stdout.buffer.write(shown)
sys.exit(0 if status == 0 else 1)
"#;

/// `command` in a terminal, with its folder and environment. Each answer is typed its seconds
/// after a question shows. The command ends within `limit` seconds of the last answer, or is
/// ended.
pub fn run(command: &Command, answers: &[(&str, f64)], limit: u32) -> Output {
    let mut terminal = Command::new("python3");
    terminal
        .args(["-c", TERMINAL, &serde_json::to_string(answers).unwrap()])
        .arg(limit.to_string())
        .arg(command.get_program())
        .args(command.get_args());
    if let Some(folder) = command.get_current_dir() {
        terminal.current_dir(folder);
    }
    for (name, value) in command.get_envs() {
        match value {
            Some(value) => terminal.env(name, value),
            None => terminal.env_remove(name),
        };
    }
    terminal.output().unwrap()
}
