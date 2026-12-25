//! The agents people run, as installed on this host, each through a turn with a tool against the real
//! server playing written replies (`tt-serve-scripted`): no card. Each has a home of its own under the
//! target directory, so nobody's settings are read or written.
//!
//! `cargo test -p tt-serve --test clients -- --ignored --nocapture`

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use serde_json::json;

/// What the file holds; no prompt says it before a client has read the file.
const MARK: &str = "MARK-7431";

struct Server {
    child: Child,
    port: u16,
    log: mpsc::Receiver<String>,
}

impl Server {
    fn start(model: &str, script: &Path, port: u16) -> Server {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tt-serve-scripted"))
            .args(["--model", model, "--bind", &format!("127.0.0.1:{port}")])
            .arg("--script")
            .arg(script)
            .arg("--record")
            .arg(script.with_file_name("record"))
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let (tx, log) = mpsc::channel();
        std::thread::spawn(move || lines.map_while(Result::ok).try_for_each(|l| tx.send(l)));
        let first = log.recv_timeout(Duration::from_secs(60)).unwrap();
        assert!(first.contains("listening"), "{first}");
        Server { child, port, log }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// `client` asked for what a.txt holds, in `dir`.
fn client(client: &str, model: &str, port: u16, dir: &Path) -> Command {
    let ask = format!("Read a.txt with {client}");
    let home = dir.join(client);
    std::fs::create_dir_all(&home).unwrap();
    // `timeout` ends a client that hangs, whatever it has started.
    let mut c = Command::new("timeout");
    c.arg("120").current_dir(dir).stdin(Stdio::null());
    // A client that believes the shell's word for where it is.
    c.env("PWD", dir);
    match client {
        "codex" => {
            let config = format!(
                "model = \"{model}\"\nmodel_provider = \"tt\"\nmodel_context_window = 131072\n\
                 [model_providers.tt]\nname = \"tt\"\nbase_url = \"http://127.0.0.1:{port}/v1\"\n\
                 wire_api = \"responses\"\nenv_key = \"TT_KEY\"\n"
            );
            std::fs::write(home.join("config.toml"), config).unwrap();
            c.args(["codex", "exec", "--skip-git-repo-check", &ask]);
            c.env("CODEX_HOME", &home).env("TT_KEY", "none");
        }
        "claude" => {
            c.args(["claude", "-p", &ask]);
            c.env_remove("CLAUDECODE")
                .env_remove("CLAUDE_CODE_ENTRYPOINT")
                .env_remove("ANTHROPIC_API_KEY")
                .env("CLAUDE_CONFIG_DIR", &home)
                .env("ANTHROPIC_BASE_URL", format!("http://127.0.0.1:{port}"))
                .env("ANTHROPIC_AUTH_TOKEN", "none")
                .env("ANTHROPIC_MODEL", model)
                .env("CLAUDE_CODE_MAX_CONTEXT_TOKENS", "131072")
                .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1");
        }
        "opencode" => {
            let config = json!({
                "model": format!("tt/{model}"),
                "provider": {"tt": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "tt",
                    "options": {"baseURL": format!("http://127.0.0.1:{port}/v1"), "apiKey": "none"},
                    "models": {model: {"name": model,
                        "limit": {"context": 131_072, "output": 16_384}}},
                }},
            });
            let file = home.join("opencode.json");
            std::fs::write(&file, config.to_string()).unwrap();
            // Named outright: without its configuration it would ask a model of its maker's.
            c.args(["opencode", "run", "--model", &format!("tt/{model}"), &ask])
                .env("OPENCODE_CONFIG", &file)
                .env("XDG_CONFIG_HOME", home.join("config"))
                .env("XDG_DATA_HOME", home.join("data"))
                .env("XDG_STATE_HOME", home.join("state"));
        }
        other => panic!("{other}"),
    }
    c
}

fn installed(client: &str) -> bool {
    let v = Command::new(client).arg("--version").output();
    v.is_ok_and(|o| o.status.success())
}

#[test]
#[ignore = "runs the codex, claude and opencode installed here; reads three models' text files"]
fn agents_read_a_file_through_the_server() {
    let clients: Vec<&str> = ["codex", "claude", "opencode"]
        .into_iter()
        .filter(|c| {
            let there = installed(c);
            if !there {
                println!("{c}: not installed, not run");
            }
            there
        })
        .collect();
    assert!(!clients.is_empty(), "no client is installed");
    let models = ["qwen4-35b-a3b", "inkling-2-mini", "muse-glimmer-1.5"];
    for (i, model) in models.into_iter().enumerate() {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("clients-{model}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), format!("{MARK}\n")).unwrap();
        // A repository of its own: the clients look for one above.
        let mut git = Command::new("git");
        let git = git.args(["init", "-q"]).current_dir(&dir).status();
        assert!(git.unwrap().success());
        let file = dir.join("a.txt");
        let reads = |client: &str, tool: &str, arguments: serde_json::Value| {
            json!({"when": [format!("Read a.txt with {client}")],
                "reasoning": "It has to be read.", "content": "I'll read it.",
                "calls": [{"name": tool, "arguments": arguments}]})
        };
        let script = json!([
            {"when": ["title generator"], "content": "A file"},
            {"when": [MARK, "It has to be read."], "reasoning": "It has been read.",
                "content": format!("It says {MARK}.")},
            {"when": [MARK], "content": "The reasoning before the call was not sent back."},
            reads("codex", "exec_command", json!({"cmd": "cat a.txt"})),
            reads("claude", "Read", json!({"file_path": file})),
            reads("opencode", "read", json!({"filePath": file})),
            {"content": "No reply was written for this."},
        ]);
        let path = dir.join("script.json");
        std::fs::write(&path, script.to_string()).unwrap();
        let server = Server::start(model, &path, 18_480 + i as u16);
        for c in &clients {
            let out = client(c, model, server.port, &dir).output().unwrap();
            let said = String::from_utf8_lossy(&out.stdout);
            let errors = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.success() && said.contains(&format!("It says {MARK}.")),
                "{model}, {c}: {}\n{said}\n{errors}",
                out.status
            );
            for l in server.log.try_iter() {
                println!("{model}, {c}: {l}");
            }
        }
        // What was recorded of the sessions scores as they went, and asked again the replies are the same.
        let replay = Command::new(env!("CARGO_BIN_EXE_tt-serve-replay"))
            .arg("--record")
            .arg(dir.join("record"))
            .args(["--at", &format!("127.0.0.1:{}", server.port)])
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&replay.stdout);
        println!("{said}");
        let n = std::fs::read_dir(dir.join("record")).unwrap().count() / 2;
        assert!(
            replay.status.success(),
            "{}",
            String::from_utf8_lossy(&replay.stderr)
        );
        for want in [
            format!("recorded: {n} of {n} replies good"),
            format!("again: {n} of {n} replies good"),
            format!("as recorded: {n} of {n}"),
        ] {
            assert!(said.contains(&want), "{model}: {want}\n{said}");
        }
    }
}
