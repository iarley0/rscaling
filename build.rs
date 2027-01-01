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
    build.file("src/pw_capture.c").warnings(true);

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

    let mut linked_pw = false;
    if let Ok(out) = Command::new("pkg-config")
        .args(["--libs", "libpipewire-0.3"])
        .output()
        && out.status.success()
    {
        for flag in String::from_utf8_lossy(&out.stdout).split_whitespace() {
            if let Some(dir) = flag.strip_prefix("-L") {
                println!("cargo:rustc-link-search=native={dir}");
            } else if let Some(lib) = flag.strip_prefix("-l") {
                println!("cargo:rustc-link-lib={lib}");
                if lib == "pipewire-0.3" {
                    linked_pw = true;
                }
            }
        }
    }
    if !linked_pw {
        println!("cargo:rustc-link-lib=pipewire-0.3");
    }
}
