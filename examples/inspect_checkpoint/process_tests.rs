// SPDX-License-Identifier: MIT OR Apache-2.0
//! Run by Cargo's custom example test harness. A marked child invokes the CLI
//! entry point in this exact executable, with the same Cargo feature flags.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const CHILD_ENV: &str = "ENGRAM_INSPECT_CHECKPOINT_TEST_CHILD";
const TOTAL_ROWS: usize = 34;
const DEFAULT_ROWS: usize = 32;
// 33 scalar F32 tensors and one two-element F32 tensor. GGUF padding is
// deliberately excluded from this expected total.
const PAYLOAD_BYTES: usize = 140;

pub(super) fn run() {
    let exe = env::current_exe().expect("resolve the example executable");
    check_fixture(&exe, "gguf", &gguf());
    #[cfg(feature = "safetensors")]
    check_fixture(&exe, "safetensors", &safetensors());
}

fn tensor_name(index: usize) -> String {
    format!("fixture_tensor_{index:02}")
}

fn tensor_elements(index: usize) -> usize {
    if index == TOTAL_ROWS - 1 { 2 } else { 1 }
}

fn gguf() -> Vec<u8> {
    const ALIGNMENT: usize = 32;
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3_u32.to_le_bytes()); // GGUF version
    bytes.extend((TOTAL_ROWS as u64).to_le_bytes());
    bytes.extend(0_u64.to_le_bytes()); // no metadata, default alignment
    for index in 0..TOTAL_ROWS {
        let name = tensor_name(index);
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.bytes());
        bytes.extend(1_u32.to_le_bytes()); // one axis
        bytes.extend((tensor_elements(index) as u64).to_le_bytes());
        bytes.extend(0_u32.to_le_bytes()); // GGML F32
        bytes.extend(((index * ALIGNMENT) as u64).to_le_bytes());
    }
    let data_start = bytes.len().next_multiple_of(ALIGNMENT);
    bytes.resize(data_start + (TOTAL_ROWS - 1) * ALIGNMENT + 8, 0);
    bytes
}

#[cfg(feature = "safetensors")]
fn safetensors() -> Vec<u8> {
    use std::fmt::Write;

    let mut header = String::from("{");
    let mut offset = 0;
    for index in 0..TOTAL_ROWS {
        if index > 0 {
            header.push(',');
        }
        let name = tensor_name(index);
        let elements = tensor_elements(index);
        let end = offset + elements * 4;
        write!(
            header,
            r#""{name}":{{"dtype":"F32","shape":[{elements}],"data_offsets":[{offset},{end}]}}"#
        )
        .unwrap();
        offset = end;
    }
    header.push('}');
    let header_end = header.len().next_multiple_of(8);
    let mut bytes = (header_end as u64).to_le_bytes().to_vec();
    bytes.extend(header.bytes());
    bytes.resize(8 + header_end, b' ');
    bytes.resize(8 + header_end + offset, 0);
    bytes
}

struct Fixture(PathBuf);

impl Fixture {
    fn new(extension: &str, bytes: &[u8]) -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = env::temp_dir().join(format!("engram-inspect-{}-{nonce}", process::id()));
        fs::create_dir(&directory).expect("create a private fixture directory");
        let fixture = Self(directory.join(format!("checkpoint.{extension}")));
        fs::write(&fixture.0, bytes).expect("write the synthetic checkpoint");
        fixture
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
        let _ = fs::remove_dir(self.0.parent().unwrap());
    }
}

fn invoke(exe: &Path, path: &Path, flags: &[&str]) -> Output {
    Command::new(exe)
        .env(CHILD_ENV, "1")
        .args(flags)
        .arg(path)
        .output()
        .expect("run inspect_checkpoint as a subprocess")
}

fn report(exe: &Path, path: &Path, flags: &[&str]) -> String {
    let output = invoke(exe, path, flags);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{path:?} {flags:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty(), "{path:?} {flags:?}: {output:?}");
    String::from_utf8(output.stdout).expect("UTF-8 inventory report")
}

fn check_report(stdout: &str, extension: &str, rows: usize) {
    let fields: Vec<_> = stdout
        .lines()
        .filter_map(|line| line.split_once(':'))
        .map(|(field, value)| (field, value.trim()))
        .collect();
    assert!(
        fields.contains(&("format", &format!("{extension} (single_file)"))),
        "{stdout}"
    );
    assert!(
        fields.contains(&("tensors", &TOTAL_ROWS.to_string())),
        "{stdout}"
    );
    assert!(
        fields.contains(&("payload bytes", &PAYLOAD_BYTES.to_string())),
        "{stdout}"
    );

    let names: Vec<_> = stdout
        .lines()
        .filter(|line| line.starts_with("fixture_tensor_"))
        .map(|line| line.split_whitespace().next().unwrap())
        .collect();
    assert_eq!(names, (0..rows).map(tensor_name).collect::<Vec<_>>());
    let notices: Vec<_> = stdout
        .lines()
        .filter(|line| line.contains("more (use --all)"))
        .collect();
    if rows == DEFAULT_ROWS {
        assert_eq!(notices, ["… 2 more (use --all)"]);
    } else {
        assert!(notices.is_empty(), "{stdout}");
    }
}

fn check_error(output: Output, code: i32, diagnostic: &str, usage: bool) {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(code), "{stderr}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(stderr.contains(diagnostic), "{stderr}");
    assert_eq!(stderr.contains("usage:"), usage, "{stderr}");
}

fn check_fixture(exe: &Path, extension: &str, bytes: &[u8]) {
    let fixture = Fixture::new(extension, bytes);
    let path = &fixture.0;
    let limited = report(exe, path, &[]);
    let all = report(exe, path, &["--all"]);
    check_report(&limited, extension, DEFAULT_ROWS);
    check_report(&all, extension, TOTAL_ROWS);

    #[cfg(feature = "mmap")]
    {
        assert_eq!(report(exe, path, &["--mmap"]), limited);
        assert_eq!(report(exe, path, &["--mmap", "--all"]), all);
    }
    #[cfg(not(feature = "mmap"))]
    check_error(
        invoke(exe, path, &["--mmap"]),
        1,
        "requires the `mmap` cargo feature",
        false,
    );

    check_error(
        invoke(exe, path, &["--invalid-flag"]),
        2,
        "unknown flag --invalid-flag",
        true,
    );
    fs::write(path, &bytes[..4]).expect("truncate the synthetic checkpoint header");
    check_error(invoke(exe, path, &[]), 1, "error:", false);
    #[cfg(feature = "mmap")]
    check_error(invoke(exe, path, &["--mmap"]), 1, "error:", false);
    println!("inspect_checkpoint {extension} subprocess checks passed");
}
