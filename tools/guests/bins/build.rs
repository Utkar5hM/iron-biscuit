//! Link arguments of the guest executables: no C runtime, our own entry point, relocatable image.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        return;
    }
    for bin in ["guest1", "guest1-trap", "guest2", "guest3"] {
        for arg in ["/NODEFAULTLIB", "/SUBSYSTEM:CONSOLE", "/ENTRY:guest_entry", "/DYNAMICBASE", "/FIXED:NO", "/MANIFEST:NO"] {
            println!("cargo:rustc-link-arg-bin={bin}={arg}");
        }
    }
}
