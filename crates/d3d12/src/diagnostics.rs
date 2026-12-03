//! Fail-loud diagnostics for unimplemented PC COM slots (spec 19 §5 C2).

use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};

static TRAPS: AtomicU64 = AtomicU64::new(0);

/// Logs a counted COM trap to stderr and exits with the Slice 6 `TRAP_EXIT` status.
///
/// The runner can capture `biscuit-com-trap n=<count> interface=<name> slot=<index>`
/// from its child process. COM calls bypass the PE import trampoline and its counters.
#[cold]
pub fn unimplemented_slot(interface: &'static str, slot: u16) -> ! {
    let seq = TRAPS.fetch_add(1, Ordering::Relaxed) + 1;
    {
        let mut stderr = io::stderr().lock();
        let _ = writeln!(stderr, "biscuit-com-trap n={seq} interface={interface} slot={slot}");
        let _ = stderr.flush();
    }
    std::process::exit(biscuit_os::TRAP_EXIT as i32);
}
