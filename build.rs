use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/pw_capture.c");
    if std::env::var_os("CARGO_FEATURE_PIPEWIRE_NATIVE").is_none() {
        return;
    }

    let cflags_out = Command::new("pkg-config")
        .args(["--cflags", "libpipewire-0.3"])
        .output();

    let mut build = cc::Build::new();
    build.file("src/pw_capture.c").warnings(false);

    if let Ok(out) = cflags_out
        && out.status.success()
    {
        let flags = String::from_utf8_lossy(&out.stdout);
        for flag in flags.split_whitespace() {
            if let Some(inc) = flag.strip_prefix("-I") {
                build.include(inc);
            } else {
                build.flag(flag);
            }
        }
    }

    build.compile("rscaling_pw");
    println!("cargo:rustc-link-lib=pipewire-0.3");
}
