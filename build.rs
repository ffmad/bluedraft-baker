//! Compile Apple Metal shaders (`src/metal_ao.metal` -> embedded `.metallib`) and the
//! Objective-C Metal AO bridge (`src/metal_ao.m`) on macOS with zero extra Cargo deps.
//! No-op on Linux/Windows.

use std::{env, fs, io::Write, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/metal_ao.metal");
    println!("cargo:rerun-if-changed=src/metal_ao.h");
    println!("cargo:rerun-if-changed=src/metal_ao.m");
    println!("cargo:rustc-check-cfg=cfg(has_metal_ao)");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    // Verify `xcrun metal` and `xcrun metallib` are available; if not (e.g. headless CI without
    // Metal toolchain), skip cleanly and fall back to CPU NEON at compile time.
    let metal_ok = Command::new("xcrun")
        .args(["--find", "metal"])
        .output()
        .is_ok_and(|o| o.status.success());
    let metallib_ok = Command::new("xcrun")
        .args(["--find", "metallib"])
        .output()
        .is_ok_and(|o| o.status.success());
    if !metal_ok || !metallib_ok {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let air = out_dir.join("metal_ao.air");
    let metallib = out_dir.join("metal_ao.metallib");
    let inc = out_dir.join("metal_ao_lib.inc");
    let obj = out_dir.join("metal_ao.o");
    let lib = out_dir.join("libbd_baker_metal_ao.a");

    let st = Command::new("xcrun")
        .args(["-sdk", "macosx", "metal", "-O2", "-c", "src/metal_ao.metal", "-o"])
        .arg(&air)
        .status()
        .expect("failed to invoke xcrun metal");
    assert!(st.success(), "xcrun metal failed compiling src/metal_ao.metal");

    let st = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air)
        .arg("-o")
        .arg(&metallib)
        .status()
        .expect("failed to invoke xcrun metallib");
    assert!(st.success(), "xcrun metallib failed linking metal_ao.metallib");

    let bytes = fs::read(&metallib).expect("failed to read compiled metal_ao.metallib");
    {
        let mut f = fs::File::create(&inc).expect("failed to create metal_ao_lib.inc");
        writeln!(f, "static const unsigned char BD_METAL_AO_LIB[] = {{").unwrap();
        for chunk in bytes.chunks(16) {
            write!(f, "    ").unwrap();
            for b in chunk {
                write!(f, "0x{b:02x},").unwrap();
            }
            writeln!(f).unwrap();
        }
        writeln!(f, "}};").unwrap();
        writeln!(f, "static const size_t BD_METAL_AO_LIB_LEN = {};", bytes.len()).unwrap();
    }

    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("aarch64") => Some("arm64"),
        Ok("x86_64") => Some("x86_64"),
        _ => None,
    };
    let mut cc = Command::new("clang");
    cc.args(["-O3", "-fobjc-arc", "-fPIC", "-Wall", "-Wextra", "-I"])
        .arg(&out_dir);
    if let Some(a) = arch {
        cc.args(["-arch", a]);
    }
    let st = cc
        .args(["-c", "src/metal_ao.m", "-o"])
        .arg(&obj)
        .status()
        .expect("failed to invoke clang for src/metal_ao.m");
    assert!(st.success(), "clang failed compiling src/metal_ao.m");

    let st = Command::new("ar")
        .args(["crus"])
        .arg(&lib)
        .arg(&obj)
        .status()
        .expect("failed to invoke ar for libbd_baker_metal_ao.a");
    assert!(st.success(), "ar failed archiving libbd_baker_metal_ao.a");

    println!("cargo:rustc-cfg=has_metal_ao");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bd_baker_metal_ao");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=Metal");
}
