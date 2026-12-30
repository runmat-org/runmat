//! Package the isolated classic C Matrix adapter with the executable.
//! No compiler or writable installation directory is needed at invocation.
use std::{env, path::PathBuf};
fn main() {
    println!("cargo:rerun-if-changed=src-c");
    println!("cargo:rerun-if-changed=include");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("gnu")
        || env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64")
    {
        return;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let tool = cc::Build::new().get_compiler();
    for (soname, file, dep) in [
        ("libmx.so", "matrix.c", None),
        ("libmex.so", "gateway.c", Some("-lmx")),
        ("libeng.so", "engine.c", None),
        ("libmat.so", "module.c", Some("-lmex")),
    ] {
        let mut cmd = tool.to_command();
        cmd.args([
            "-std=gnu11",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            "-Iinclude",
            "-Wl,-z,defs",
            "-Wl,-z,now",
            "-Wl,--disable-new-dtags,-rpath,$ORIGIN",
        ])
        .arg(format!("-Wl,-soname,{soname}"))
        .arg(format!("src-c/linux/{file}"))
        .arg("-L")
        .arg(&out);
        if let Some(link) = dep {
            cmd.arg(link);
        } else if soname == "libmx.so" {
            cmd.arg("-Wl,--version-script=src-c/linux/matrix.map");
        }
        if soname == "libmat.so" {
            // Keep the dependency in the same private loader namespace.
            cmd.args(["-Wl,--no-as-needed", "-leng", "-Wl,--as-needed"]);
        }
        let status = cmd
            .args(["-lm", "-ldl", "-o"])
            .arg(out.join(soname))
            .status()
            .expect("compile C Matrix adapter");
        assert!(status.success(), "could not build {soname}");
    }
}
