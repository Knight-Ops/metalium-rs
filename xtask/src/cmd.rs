//! Running other programs: one way to start them, and one error for those that fail.
//!
//! An error names the program, how it ended and what it wrote to stderr, where that was not already on the terminal. The
//! caller adds what it wanted of it.

use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};

/// The cargo that built this program, so a nested build uses the same toolchain.
pub fn cargo() -> Command {
    Command::new(env!("CARGO"))
}

/// Run `cmd` to its end, its output on this program's.
pub fn run(cmd: &mut Command) -> Result<(), String> {
    let status = cmd.status().map_err(|e| not_started(cmd, &e))?;
    succeeded(cmd, status, &[])
}

/// What `cmd` writes to stdout. Its stderr is kept for the error, unless the caller sent it elsewhere.
pub fn bytes(cmd: &mut Command) -> Result<Vec<u8>, String> {
    let out = cmd.output().map_err(|e| not_started(cmd, &e))?;
    succeeded(cmd, out.status, &out.stderr)?;
    Ok(out.stdout)
}

/// [`bytes`] as text.
pub fn text(cmd: &mut Command) -> Result<String, String> {
    bytes(cmd).map(|b| String::from_utf8_lossy(&b).into_owned())
}

/// What `cmd` writes to stdout when `input` is its stdin. For programs that read all of it before they write, as a hash
/// or a formatter does: one that did not could fill its pipe and wait forever.
pub fn filter(cmd: &mut Command, input: &[u8]) -> Result<String, String> {
    use std::io::Write as _;

    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|e| not_started(cmd, &e))?;
    let written = child
        .stdin
        .take()
        .expect("stdin was piped")
        .write_all(input);
    let out = child
        .wait_with_output()
        .map_err(|e| format!("waiting for {}: {e}", name(cmd)))?;
    // A program that failed early closed its stdin: how it ended says more than the broken pipe.
    succeeded(cmd, out.status, &[])?;
    written.map_err(|e| format!("writing to {}: {e}", name(cmd)))?;
    String::from_utf8(out.stdout).map_err(|e| format!("{} wrote invalid UTF-8: {e}", name(cmd)))
}

fn succeeded(cmd: &Command, status: ExitStatus, stderr: &[u8]) -> Result<(), String> {
    if status.success() {
        return Ok(());
    }
    let why = String::from_utf8_lossy(stderr);
    let why = match why.trim() {
        "" => String::new(),
        why => format!(": {why}"),
    };
    Err(format!("{} failed ({status}){why}", name(cmd)))
}

fn not_started(cmd: &Command, e: &std::io::Error) -> String {
    format!("could not run {}: {e}", name(cmd))
}

fn name(cmd: &Command) -> String {
    let program = Path::new(cmd.get_program());
    let name = program.file_name().unwrap_or(program.as_os_str());
    name.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sh(script: &str) -> Command {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", script]);
        cmd
    }

    #[test]
    fn a_failure_names_the_program_its_end_and_what_it_said() {
        assert_eq!(text(&mut sh("echo out; echo err >&2")).unwrap(), "out\n");
        let e = text(&mut sh("echo out; echo err >&2; exit 3")).unwrap_err();
        assert_eq!(e, "sh failed (exit status: 3): err");
        assert_eq!(
            run(&mut sh("exit 4")).unwrap_err(),
            "sh failed (exit status: 4)"
        );
        let e = run(&mut Command::new("/no/such/program")).unwrap_err();
        assert!(e.starts_with("could not run program: "), "{e}");
    }

    #[test]
    fn a_filter_is_given_its_input() {
        assert_eq!(filter(&mut Command::new("cat"), b"in").unwrap(), "in");
        // More than a pipe holds, to a program that reads none of it.
        let e = filter(&mut sh("exit 5"), &[0; 1 << 20]).unwrap_err();
        assert_eq!(e, "sh failed (exit status: 5)");
    }
}
