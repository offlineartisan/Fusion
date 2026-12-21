use std::{env, fs, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_RATTLE");
    if env::var_os("CARGO_FEATURE_RATTLE").is_none() {
        return;
    }
    assert_eq!(env::var("TARGET").unwrap(), "x86_64-unknown-linux-gnu");
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../prototypes");
    for path in [
        "fusion_ahrs",
        "MODULE.bazel",
        ".bazelrc",
        "../rattle/build/rattle",
    ] {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }
    // Build BOTH the proof library target and the joined shared object.
    let status = Command::new("bazel")
        .current_dir(&root)
        .args([
            "build",
            "//fusion_ahrs:fusion_bridge",
            "//fusion_ahrs:libfusion_ahrs_rattle.so",
        ])
        .status()
        .expect("could not start Bazel in the Rattle prototypes workspace");
    assert!(status.success(), "Rattle build or proof check failed");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let lib = "libfusion_ahrs_rattle.so";
    let staged = out.join("rattle.tmp");
    fs::copy(root.join("bazel-bin/fusion_ahrs").join(lib), &staged).unwrap();
    fs::rename(staged, out.join(lib)).unwrap();
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=dylib=fusion_ahrs_rattle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", out.display());
}
