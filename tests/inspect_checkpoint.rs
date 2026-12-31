// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exercise the standalone example and check the selected backend separately.

#[path = "../examples/inspect_checkpoint.rs"]
mod cli;

use engram_parser::AnyCheckpoint;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{self, Command, Output, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const TOTAL_ROWS: usize = 34;
const DEFAULT_ROWS: usize = 32;
// 33 scalar F32 tensors and one two-element F32 tensor. GGUF padding is
// deliberately excluded from this expected total.
const PAYLOAD_BYTES: usize = 140;

#[test]
fn inspect_gguf() {
    check_fixture("gguf", &gguf());
}

#[cfg(feature = "safetensors")]
#[test]
fn inspect_safetensors() {
    check_fixture("safetensors", &safetensors());
}

fn example_build() -> Command {
    let mut build = Command::new(env!("CARGO"));
    // A runner can start this test binary outside the checkout.
    build.current_dir(env!("CARGO_MANIFEST_DIR")).arg("build");
    // Direct launches lack Cargo's rustup environment. Without it, rustc
    // proxies in dependency directories can select a different toolchain.
    if let Some(toolchain) = option_env!("RUSTUP_TOOLCHAIN") {
        build.env("RUSTUP_TOOLCHAIN", toolchain);
    }
    build
}

#[test]
fn example_build_uses_manifest_directory() {
    assert_eq!(
        example_build().get_current_dir(),
        Some(Path::new(env!("CARGO_MANIFEST_DIR")))
    );
}

// Cargo does not provide CARGO_BIN_EXE for examples. Build once per test
// process in a separate target directory so the outer Cargo lock is never
// needed and a binary from a different feature set cannot be picked up.
fn example() -> &'static Path {
    static EXE: OnceLock<PathBuf> = OnceLock::new();
    EXE.get_or_init(|| {
        let mut features = Vec::new();
        if cfg!(feature = "mmap") {
            features.push("mmap");
        }
        if cfg!(feature = "safetensors") {
            features.push("safetensors");
        }
        let target = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("inspect-cli")
            .join(if features.is_empty() {
                "default".to_owned()
            } else {
                features.join("-")
            });
        let build = example_build()
            .args([
                "--message-format=json-render-diagnostics",
                "--quiet",
                "--locked",
                "--offline",
                "--jobs",
                "1",
                "--example",
                "inspect_checkpoint",
            ])
            .args(["--no-default-features", "--features", &features.join(",")])
            .arg("--target-dir")
            .arg(target)
            .stderr(Stdio::inherit())
            .output()
            .expect("build inspect_checkpoint");
        assert!(
            build.status.success(),
            "inspect_checkpoint build failed: {}",
            build.status
        );
        example_executable(&build.stdout)
    })
}

// An explicit target adds another directory even for the host triple.
// Cargo reports the executable path for both fresh and rebuilt artifacts.
fn example_executable(stdout: &[u8]) -> PathBuf {
    for line in stdout.split(|&byte| byte == b'\n') {
        // Build tools can interleave plain text with Cargo's JSON lines.
        let Ok(message) = serde_json::from_slice::<serde_json::Value>(line) else {
            continue;
        };
        if message["reason"] == "compiler-artifact"
            && message["target"]["name"] == "inspect_checkpoint"
            && message["target"]["kind"][0] == "example"
            && let Some(executable) = message["executable"].as_str()
        {
            return PathBuf::from(executable);
        }
    }
    panic!("Cargo reported no executable for the inspect_checkpoint example");
}

#[test]
fn finds_example_among_unrelated_build_output() {
    let output = br#"build tool banner
{"reason":"compiler-artifact","target":{"kind":["bin"],"name":"inspect_checkpoint"},"executable":"wrong-kind"}
{"reason":"compiler-artifact","target":{"kind":["example"],"name":"other"},"executable":"wrong-name"}
{"reason":"compiler-artifact","target":{"kind":["example"],"name":"inspect_checkpoint"},"executable":"host\\example.exe"}
"#;
    assert_eq!(example_executable(output), Path::new(r"host\example.exe"));
}

// The two modes deliberately have identical reports. Check the concrete
// variant independently before relying on the black-box CLI comparisons.
fn check_backend(path: &Path, flags: &[&str], expected: &str) {
    let args = flags
        .iter()
        .copied()
        .chain([path.to_str().unwrap()])
        .map(str::to_owned);
    let status = cli::run(args, |checkpoint, _| {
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
        Ok(())
    });
    assert_eq!(status, 0, "open {expected}");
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
    fn new(root: &Path, extension: &str, bytes: &[u8]) -> Self {
        Self::new_at(root, extension, bytes, SystemTime::now())
    }

    fn new_at(root: &Path, extension: &str, bytes: &[u8], now: SystemTime) -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nonce = now.duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let directory = root.join(format!("engram-inspect-{}-{nonce}-{id}", process::id()));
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

#[test]
fn fixtures_created_at_the_same_instant_are_independent() {
    let root = Path::new(env!("CARGO_TARGET_TMPDIR"));
    let now = SystemTime::now();
    let first = Fixture::new_at(root, "gguf", b"first", now);
    let second = Fixture::new_at(root, "gguf", b"second", now);
    assert_ne!(first.0.parent(), second.0.parent());
    drop(first);
    assert_eq!(fs::read(&second.0).unwrap(), b"second");
}

fn invoke(path: &Path, flags: &[&str]) -> Output {
    // A Unix temp directory can contain arbitrary bytes. Keep it out of argv
    // and out of the report, which only needs the ASCII fixture name.
    Command::new(example())
        .current_dir(path.parent().unwrap())
        .args(flags)
        .arg(path.file_name().unwrap())
        .output()
        .expect("launch inspect_checkpoint directly (the Cargo target must run on this host)")
}

fn report(path: &Path, flags: &[&str]) -> String {
    let output = invoke(path, flags);
    assert_eq!(
        output.status.code(),
        Some(0),
        "{flags:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty(), "{flags:?}: {output:?}");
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
        fields.contains(&("path", &format!("checkpoint.{extension}"))),
        "the report must use the fixture basename"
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

fn check_fixture(extension: &str, bytes: &[u8]) {
    // Use Cargo's UTF-8 test scratch path for the in-process API, keeping
    // the process-wide working directory independent of concurrent tests.
    let probe = Fixture::new(Path::new(env!("CARGO_TARGET_TMPDIR")), extension, bytes);
    check_backend(&probe.0, &[], extension);
    #[cfg(feature = "mmap")]
    check_backend(&probe.0, &["--mmap"], &format!("{extension}-mmap"));

    let fixture = Fixture::new(&env::temp_dir(), extension, bytes);
    let path = &fixture.0;
    let limited = report(path, &[]);
    let all = report(path, &["--all"]);
    check_report(&limited, extension, DEFAULT_ROWS);
    check_report(&all, extension, TOTAL_ROWS);

    #[cfg(feature = "mmap")]
    {
        assert_eq!(report(path, &["--mmap"]), limited);
        assert_eq!(report(path, &["--mmap", "--all"]), all);
    }
    #[cfg(not(feature = "mmap"))]
    check_error(
        invoke(path, &["--mmap"]),
        1,
        "requires the `mmap` cargo feature",
        false,
    );

    check_error(
        invoke(path, &["--invalid-flag"]),
        2,
        "unknown flag --invalid-flag",
        true,
    );
    fs::write(path, &bytes[..4]).expect("truncate the synthetic checkpoint header");
    check_error(invoke(path, &[]), 1, "error:", false);
    #[cfg(feature = "mmap")]
    check_error(invoke(path, &["--mmap"]), 1, "error:", false);
    println!("inspect_checkpoint {extension} subprocess checks passed");
}
