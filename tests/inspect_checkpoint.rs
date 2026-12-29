// SPDX-License-Identifier: MIT OR Apache-2.0
//! Re-execute this test binary to give the inspection CLI its own argv,
//! stdout, stderr and exit status without a nested Cargo invocation.

#[path = "../examples/inspect_checkpoint.rs"]
mod cli;

use engram_parser::AnyCheckpoint;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

const CHILD_ENV: &str = "ENGRAM_INSPECT_CHECKPOINT_TEST_CHILD";
const TOTAL_ROWS: usize = 34;
const DEFAULT_ROWS: usize = 32;
// 33 scalar F32 tensors and one two-element F32 tensor. GGUF padding is
// deliberately excluded from this expected total.
const PAYLOAD_BYTES: usize = 140;

#[test]
fn inspect_gguf() {
    check_fixture("gguf", gguf);
}

#[cfg(feature = "safetensors")]
#[test]
fn inspect_safetensors() {
    check_fixture("safetensors", safetensors);
}

// The child runs exactly one of the tests above with output capture disabled.
// Delimit stdout so the parent can discard libtest's preamble without relying
// on its formatting. Exit directly with the CLI's status before libtest adds
// its own summary or translates a nonzero status into a test failure.
const OUTPUT_START: &str = "BEGIN INSPECT CHECKPOINT OUTPUT";

fn run_child(expected: &str) -> ! {
    let args = env::args().skip_while(|arg| arg != "--").skip(2);
    println!("{OUTPUT_START}");
    let status = cli::run(args, |checkpoint, rows| {
        let actual = match checkpoint {
            AnyCheckpoint::Gguf(_) => "gguf",
            #[cfg(feature = "mmap")]
            AnyCheckpoint::GgufMmap(_) => "gguf-mmap",
            #[cfg(feature = "safetensors")]
            AnyCheckpoint::Safetensors(_) => "safetensors",
            #[cfg(all(feature = "mmap", feature = "safetensors"))]
            AnyCheckpoint::SafetensorsMmap(_) => "safetensors-mmap",
            _ => panic!("unexpected checkpoint backend"),
        };
        assert_eq!(actual, expected, "inspection backend");
        cli::report(checkpoint, rows)
    });
    process::exit(i32::from(status));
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

fn invoke(exe: &Path, path: &Path, flags: &[&str], expected: &str) -> Output {
    // After `--`, libtest accepts the CLI arguments as additional exact
    // filters. Only the current test name can match.
    let mut output = Command::new(exe)
        .env(CHILD_ENV, expected)
        .args(["--exact", "--nocapture", "--"])
        .arg(std::thread::current().name().expect("libtest test name"))
        .args(flags)
        .arg(path)
        .output()
        .expect("run inspect_checkpoint as a subprocess");
    let stdout = std::str::from_utf8(&output.stdout).unwrap();
    let (_, report) = stdout
        .split_once(OUTPUT_START)
        .unwrap_or_else(|| panic!("CLI child did not start: {output:?}"));
    output.stdout = report
        .strip_prefix('\n')
        .expect("output marker newline")
        .as_bytes()
        .to_vec();
    output
}

fn report(exe: &Path, path: &Path, flags: &[&str], expected: &str) -> String {
    let output = invoke(exe, path, flags, expected);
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

fn check_fixture(extension: &str, bytes: fn() -> Vec<u8>) {
    if let Ok(expected) = env::var(CHILD_ENV) {
        run_child(&expected);
    }
    let exe = &env::current_exe().expect("resolve the test executable");
    let bytes = bytes();
    let fixture = Fixture::new(extension, &bytes);
    let path = &fixture.0;
    let limited = report(exe, path, &[], extension);
    let all = report(exe, path, &["--all"], extension);
    check_report(&limited, extension, DEFAULT_ROWS);
    check_report(&all, extension, TOTAL_ROWS);

    #[cfg(feature = "mmap")]
    {
        let mapped = format!("{extension}-mmap");
        assert_eq!(report(exe, path, &["--mmap"], &mapped), limited);
        assert_eq!(report(exe, path, &["--mmap", "--all"], &mapped), all);
    }
    #[cfg(not(feature = "mmap"))]
    check_error(
        invoke(exe, path, &["--mmap"], "error"),
        1,
        "requires the `mmap` cargo feature",
        false,
    );

    check_error(
        invoke(exe, path, &["--invalid-flag"], "error"),
        2,
        "unknown flag --invalid-flag",
        true,
    );
    fs::write(path, &bytes[..4]).expect("truncate the synthetic checkpoint header");
    check_error(invoke(exe, path, &[], "error"), 1, "error:", false);
    #[cfg(feature = "mmap")]
    check_error(invoke(exe, path, &["--mmap"], "error"), 1, "error:", false);
    println!("inspect_checkpoint {extension} subprocess checks passed");
}
