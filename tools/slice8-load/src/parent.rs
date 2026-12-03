//! One device, one child process, one at a time: the child runs under the validation layer when asked, the parent
//! counts its reports and decides; a clean run also invokes the MSAA parity of `slice4-load` for that device.

use crate::cli::{Args, Plant};
use crate::{CHILD, Outcome, Res, device_uuid};
use biscuit_gpu::Candidate;
use std::collections::BTreeMap;
use std::process::Command;

/// What the validation layer reported.
struct Layer {
    loaded: u32,
    vuid: u32,
    hazard: u32,
    other: u32,
    ids: BTreeMap<String, u32>,
}

/// Prints the child's output (the first report of each validation id in full, the rest counted) and counts reports.
fn read(text: &str) -> Layer {
    let mut l = Layer { loaded: 0, vuid: 0, hazard: 0, other: 0, ids: BTreeMap::new() };
    for line in text.lines() {
        if line.contains("Insert instance layer") && line.contains("VK_LAYER_KHRONOS_validation") {
            l.loaded += 1;
            continue;
        }
        if line.contains("[Vulkan Loader]") || line.starts_with("LAYER:") || line.starts_with("INFO:") || line.starts_with("DEBUG:") {
            continue;
        }
        let id = line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_')).find(|w| w.starts_with("VUID-") || w.starts_with("SYNC-HAZARD"));
        if let Some(id) = id {
            if id.starts_with("SYNC") {
                l.hazard += 1;
            } else {
                l.vuid += 1;
            }
            let n = l.ids.entry(id.to_owned()).or_default();
            *n += 1;
            if *n > 1 {
                continue;
            }
        } else if line.contains("Validation Error") || line.contains("Validation Warning") {
            l.other += 1;
        }
        println!("{}", line.chars().take(1200).collect::<String>());
    }
    l
}

/// Runs this command for the selected device in a child process and gives the verdict.
pub fn device(args: &Args, c: &Candidate) -> Res<Outcome> {
    let uuid = device_uuid(c);
    let mut cmd = Command::new(std::env::current_exe()?);
    if let Some(guest) = &args.guest {
        cmd.arg("--guest").arg(guest);
    }
    if let Some(p) = args.plant {
        cmd.arg("--plant").arg(p.name());
    }
    if args.validate {
        cmd.arg("--validate");
    }
    if args.draws != 0 {
        cmd.args(["--draws", &args.draws.to_string()]);
    }
    if args.gate_r1 {
        cmd.arg("--gate-r1");
    }
    if args.profile {
        cmd.arg("--profile");
    }
    cmd.args(["--device", &uuid]).env(CHILD, "1").env("VK_LOADER_LAYERS_DISABLE", "~implicit~");
    if args.validate {
        cmd.env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
            .env("VK_KHRONOS_VALIDATION_VALIDATE_SYNC", "true")
            .env("VK_KHRONOS_VALIDATION_REPORT_FLAGS", "error,warn")
            .env("VK_KHRONOS_VALIDATION_DEBUG_ACTION", "VK_DBG_LAYER_ACTION_LOG_MSG")
            .env("VK_KHRONOS_VALIDATION_ENABLE_MESSAGE_LIMIT", "false")
            .env("VK_LOADER_DEBUG", "layer");
    }
    let out = cmd.output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let l = read(&text);
    if args.validate {
        println!("validation: layer instances={} VUID={} SYNC-HAZARD={} other={} {:?}", l.loaded, l.vuid, l.hazard, l.other, l.ids);
    }
    let status = out.status.code();
    let clean = !args.validate || (l.loaded >= 1 && l.vuid + l.hazard + l.other == 0);
    Ok(match args.plant {
        None => {
            let msaa = parity8(args, &uuid)?;
            if status == Some(0) && clean && msaa { Outcome::Pass } else { Outcome::Fail }
        }
        Some(p @ Plant::QfotDropRelease) => {
            let dropped = text
                .lines()
                .filter_map(|line| line.strip_prefix("plant-qfot-drop-release: ")?.strip_suffix(" release halves dropped")?.parse::<u64>().ok())
                .any(|n| n > 0);
            // Only the unmatched-acquire report counts for a dropped release (spec 19 §9).
            let unmatched: u32 = l.ids.iter().filter(|(k, _)| k.starts_with("VUID-vkQueueSubmit2-") && k.ends_with("-03879")).map(|(_, n)| *n).sum();
            let seen = dropped && l.loaded >= 1 && unmatched > 0;
            let verdict = if !dropped {
                "PLANT NOT EXERCISED"
            } else if seen {
                "PLANT DETECTED"
            } else {
                "PLANT NOT DETECTED"
            };
            println!("{}: {unmatched} unmatched-acquire reports (VUID-vkQueueSubmit2-commandBuffer-03879), child exit {status:?}: {verdict}", p.name());
            if seen { Outcome::Detected } else { Outcome::NotDetected }
        }
        Some(p) => {
            let seen = status == Some(1) && text.lines().any(|line| line.starts_with(p.name()) && line.ends_with("PLANT DETECTED"));
            // The planted fault is a data fault: the run must stay free of validation reports like its clean twin.
            let witnessed = seen && clean;
            let why = if seen && !clean { " (validation reports or no layer)" } else { "" };
            println!("{}: child exit {status:?}: {}{why}", p.name(), if witnessed { "PLANT DETECTED" } else { "PLANT NOT DETECTED" });
            if witnessed { Outcome::Detected } else { Outcome::NotDetected }
        }
    })
}

/// `slice4-load --mode parity8` on the same device: the MSAA rows, which have no guest-visible image (spec 21 §10 B4).
fn parity8(args: &Args, uuid: &str) -> Res<bool> {
    let exe = std::env::current_exe()?.with_file_name("slice4-load.exe");
    if !exe.is_file() {
        println!("msaa (slice4-load --mode parity8): FAIL | {} is not built: cargo build --release -p biscuit-slice4-load", exe.display());
        return Ok(false);
    }
    let mut cmd = Command::new(exe);
    cmd.args(["--mode", "parity8", "--device", uuid]).env("VK_LOADER_LAYERS_DISABLE", "~implicit~").env_remove(CHILD);
    if args.validate {
        cmd.arg("--validate");
    }
    let out = cmd.output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let ok = out.status.success() && text.lines().any(parity8_coverage);
    let lines: Vec<&str> = text.lines().filter(|l| l.starts_with("parity8") || l.starts_with("validation:")).collect();
    println!("msaa (slice4-load --mode parity8 --device {uuid}{}): {}", if args.validate { " --validate" } else { "" }, if ok { "PASS" } else { "FAIL" });
    for line in lines {
        println!("  {line}");
    }
    Ok(ok)
}

fn parity8_coverage(line: &str) -> bool {
    let Some((surfaces, rest)) = line.strip_prefix("parity8 (T1, spec 21 rows): ").and_then(|s| s.split_once(" surfaces, ")) else {
        return false;
    };
    let Some((dispatches, rest)) = rest.split_once(" dispatches (") else {
        return false;
    };
    let Some((tags, _)) = rest.split_once(" MSAA sample tags ").and_then(|(_, s)| s.split_once(" ok 0 wrong,")) else {
        return false;
    };
    line.ends_with(" -> PASS") && [surfaces, dispatches, tags].into_iter().all(|n| n.parse::<u64>().is_ok_and(|n| n > 0))
}

#[cfg(test)]
mod tests {
    use super::parity8_coverage;

    #[test]
    fn parity8_requires_report_with_coverage() {
        let report = "parity8 (T1, spec 21 rows): 1 surfaces, 2 dispatches (2 ext, 0 1 B / 2 B), 1.0 MiB, mismatches 0, MSAA sample tags 3 ok 0 wrong, planted 0 detected 0 -> PASS";
        assert!(parity8_coverage(report));
        assert!(!parity8_coverage("device done: PASS"));
        for (from, to) in [("1 surfaces", "0 surfaces"), ("2 dispatches", "0 dispatches"), ("3 ok", "0 ok"), ("0 wrong", "1 wrong"), ("PASS", "FAIL")] {
            assert!(!parity8_coverage(&report.replace(from, to)));
        }
    }
}
