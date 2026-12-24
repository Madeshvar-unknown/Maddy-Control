use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=CACTUS_ANDROID_DIR");
    println!("cargo:rerun-if-env-changed=ANDROID_NDK_HOME");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if target_os != "android" || target_arch != "aarch64" {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let cactus_dir = env::var("CACTUS_ANDROID_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.join("../cactus_android"));

    let lib_path = cactus_dir.join("libcactus.a");
    if !lib_path.is_file() {
        panic!(
            "Missing {} for android-arm64 build. Run `cactus build --platform android-arm64 --out cactus_android` \
             or set CACTUS_ANDROID_DIR to the folder containing libcactus.a and cactus.h.",
            lib_path.display()
        );
    }

    println!("cargo:rerun-if-changed={}", lib_path.display());
    println!("cargo:rustc-link-search=native={}", cactus_dir.display());
    println!("cargo:rustc-link-lib=static=cactus");

    // Pass full archive paths instead of `-L <sysroot>/usr/lib/aarch64-linux-android`:
    // adding that unversioned directory to the link search path shadows the API-level
    // dynamic stubs (`libc.so`, `libm.so`, `libdl.so`) with `libc.a`.
    let sysroot_lib = find_ndk_aarch64_lib_dir().expect(
        "Could not locate NDK sysroot/usr/lib/aarch64-linux-android/libc++_static.a. \
         Ensure ANDROID_NDK_HOME is set.",
    );
    let cxx_static = sysroot_lib.join("libc++_static.a");
    let cxx_abi = sysroot_lib.join("libc++abi.a");
    println!("cargo:rustc-link-arg-cdylib={}", cxx_static.display());
    println!("cargo:rustc-link-arg-cdylib={}", cxx_abi.display());
}

fn find_ndk_aarch64_lib_dir() -> Option<PathBuf> {
    let ndk_home = env::var("ANDROID_NDK_HOME").ok()?;
    let prebuilt = Path::new(&ndk_home).join("toolchains/llvm/prebuilt");
    let entries = fs::read_dir(prebuilt).ok()?;
    for entry in entries.flatten() {
        let candidate = entry
            .path()
            .join("sysroot/usr/lib/aarch64-linux-android");
        if candidate.join("libc++_static.a").is_file() {
            return Some(candidate);
        }
    }
    None
}
