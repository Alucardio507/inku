//! Stamps the build with its git commit (`INKU_GIT`, e.g. `4cb5e3c-dirty`), so a benchmark
//! report says exactly which code produced it. "unknown" outside a git checkout.

fn main() {
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let rev = git(&["describe", "--always", "--dirty", "--abbrev=10", "--exclude=*"]).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=INKU_GIT={rev}");
    // Again when the commit moves or the sources change (that is what "-dirty" follows).
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=build.rs");
    if let Some(dir) = git(&["rev-parse", "--git-dir"]) {
        // Not `index`: git rewrites it on `add` and even `status`, which never changes the stamp
        // (src/ already covers "-dirty") but would recompile the whole crate every time.
        for f in ["HEAD", "packed-refs", "refs/heads"] {
            println!("cargo:rerun-if-changed={dir}/{f}");
        }
    }
}
