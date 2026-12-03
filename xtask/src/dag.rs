//! Crate dependency DAG guardrail (Slice 4.5; audit section 4.2): core crates only ever depend downward.
//!
//! Every `crates/*/Cargo.toml` is read with a small line parser (every `[*dependencies]` table, target-specific
//! ones included, `[dependencies.<name>]` headers and dotted keys). A dependency is checked under its effective
//! package name and path: `package = "..."` renames are resolved, and an inherited `foo.workspace = true` (or
//! `foo = { workspace = true }`) takes the `package` / `path` of `foo` in the root manifest's
//! `[workspace.dependencies]` (an inherited name the root does not declare is an error). Rules:
//! - `biscuit-isa`, `biscuit-mem`: no workspace crate;
//! - `biscuit-lift`: only `biscuit-isa`; `biscuit-frame`, `biscuit-stream`: only `biscuit-mem`;
//! - `biscuit-gpu`: only `biscuit-mem` and `biscuit-frame`;
//! - `biscuit-bind`: no dependency of any kind (the crate stays empty);
//! - `biscuit-loader`: no workspace crate; `biscuit-os`: only `biscuit-mem` and `biscuit-loader`;
//!   `biscuit-svc`: only `biscuit-os` (spec 17 §1);
//! - `biscuit-d3d12`: only `biscuit-mem`, `biscuit-frame`, `biscuit-gpu`, `biscuit-lift`, and `biscuit-os` (spec 19 §1);
//! - `biscuit-storage`: only `biscuit-mem`, `biscuit-stream`, `biscuit-gpu` and `biscuit-os` (spec 21 §1);
//! - no crate in `crates/` depends on `biscuit-bind`, on anything under `tools/`, or on `xtask`.
//!
//! Crates not listed above (future upper crates) get only the last rule.

use std::path::Path;

/// Allowed workspace dependencies of each core crate.
const ALLOWED: &[(&str, &[&str])] = &[
    ("biscuit-isa", &[]),
    ("biscuit-mem", &[]),
    ("biscuit-lift", &["biscuit-isa"]),
    ("biscuit-frame", &["biscuit-mem"]),
    ("biscuit-stream", &["biscuit-mem"]),
    ("biscuit-gpu", &["biscuit-mem", "biscuit-frame"]),
    ("biscuit-bind", &[]),
    ("biscuit-loader", &[]),
    ("biscuit-os", &["biscuit-mem", "biscuit-loader"]),
    ("biscuit-svc", &["biscuit-os"]),
    ("biscuit-d3d12", &["biscuit-mem", "biscuit-frame", "biscuit-gpu", "biscuit-lift", "biscuit-os"]),
    ("biscuit-storage", &["biscuit-mem", "biscuit-stream", "biscuit-gpu", "biscuit-os"]),
];

/// One dependency entry: its key, its effective package name and its `path`, when it has one.
#[derive(Debug, PartialEq, Eq)]
pub struct Dep {
    /// The table the entry is in (`dependencies`, `workspace.dependencies`, `target.'cfg(..)'.dev-dependencies`...).
    pub table: String,
    /// The key it is declared under.
    pub key: String,
    /// Dependency name (the key, or the `package` it renames).
    pub name: String,
    /// `path = "..."`, when present.
    pub path: Option<String>,
    /// `workspace = true`: inherited from the root's `[workspace.dependencies]`.
    pub workspace: bool,
}

impl Dep {
    fn new(table: &str, key: &str) -> Self {
        Self { table: table.to_owned(), key: key.to_owned(), name: key.to_owned(), path: None, workspace: false }
    }

    /// Applies one `field = value` of the entry (inline table member, dotted key or header-table line).
    fn set(&mut self, field: &str, value: &str) {
        match field {
            "path" => self.path = Some(unquote(value)),
            "package" => self.name = unquote(value),
            "workspace" => self.workspace = value.trim() == "true",
            _ => {}
        }
    }
}

/// Package name and every dependency of one manifest.
pub fn parse(manifest: &str) -> (Option<String>, Vec<Dep>) {
    let (mut package, mut deps) = (None, Vec::<Dep>::new());
    let mut section = String::new();
    let mut header_dep: Option<usize> = None;
    for raw in manifest.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') {
            section = line.trim_matches(|c| c == '[' || c == ']').trim().to_owned();
            header_dep = None;
            // `[dependencies.foo]` / `[target.'cfg(..)'.dev-dependencies.foo]`
            if let Some((table, name)) = dep_table_key(&section) {
                deps.push(Dep::new(&table, &name));
                header_dep = Some(deps.len() - 1);
            }
            continue;
        }
        let Some((key, value)) = line.split_once('=') else { continue };
        let (key, value) = (key.trim(), value.trim());
        if section == "package" && key == "name" {
            package = Some(unquote(value));
        } else if let Some(i) = header_dep {
            deps[i].set(key, value);
        } else if is_dep_table(&section) {
            // `foo = ...`, or a dotted `foo.path = ...` / `foo.workspace = true` (merged into one entry per key).
            let (name, sub) = match key.split_once('.') {
                Some((n, f)) => (n.trim().trim_matches('"'), Some(f.trim())),
                None => (key.trim_matches('"'), None),
            };
            let i = match deps.iter().position(|d| d.table == section && d.key == name) {
                Some(i) => i,
                None => {
                    deps.push(Dep::new(&section, name));
                    deps.len() - 1
                }
            };
            match sub {
                Some(f) => deps[i].set(f, value),
                None => {
                    for f in ["path", "package", "workspace"] {
                        if let Some(v) = field(value, f) {
                            deps[i].set(f, &v);
                        }
                    }
                }
            }
        }
    }
    (package, deps)
}

/// The root manifest's `[workspace.dependencies]`: what inherited entries resolve to.
pub fn workspace_deps(root_manifest: &str) -> Vec<Dep> {
    parse(root_manifest).1.into_iter().filter(|d| d.table == "workspace.dependencies").collect()
}

fn is_dep_table(section: &str) -> bool {
    let last = section.rsplit('.').next().unwrap_or(section);
    matches!(last, "dependencies" | "dev-dependencies" | "build-dependencies")
}

/// The table and the dependency named by a `[<table>.<name>]` header, when `<table>` is a dependency table.
fn dep_table_key(section: &str) -> Option<(String, String)> {
    let (table, name) = section.rsplit_once('.')?;
    is_dep_table(table).then(|| (table.to_owned(), name.trim_matches('"').to_owned()))
}

fn unquote(v: &str) -> String {
    v.trim().trim_matches('"').trim_matches('\'').to_owned()
}

/// `key = "value"` inside an inline table `{ ... }`.
fn field(inline: &str, key: &str) -> Option<String> {
    let body = inline.trim().strip_prefix('{')?.strip_suffix('}')?;
    body.split(',').find_map(|kv| {
        let (k, v) = kv.split_once('=')?;
        (k.trim() == key).then(|| unquote(v))
    })
}

/// The violations of one core manifest at `shown`; `workspace` is the root's `[workspace.dependencies]`
/// ([`workspace_deps`]), which inherited entries resolve through.
pub fn violations(shown: &str, manifest: &str, workspace: &[Dep]) -> Vec<String> {
    let (package, deps) = parse(manifest);
    let Some(package) = package else {
        return vec![format!("{shown}: no [package] name; the crate DAG check cannot classify it")];
    };
    let allowed = ALLOWED.iter().find(|(p, _)| *p == package).map(|(_, a)| *a);
    let mut out = Vec::new();
    for d in &deps {
        let d = if d.workspace {
            let Some(w) = workspace.iter().find(|w| w.key == d.key) else {
                out.push(format!("{shown}: `{}` inherits a workspace dependency the root manifest does not declare", d.key));
                continue;
            };
            w
        } else {
            d
        };
        let to_tools = d.path.as_deref().is_some_and(|p| p.replace('\\', "/").split('/').any(|c| c == "tools" || c == "xtask"));
        let workspace = d.name.starts_with("biscuit-") || d.name == "xtask" || d.path.is_some();
        let edge = format!("{shown}: forbidden crate edge `{package}` -> `{}`", d.name);
        if package == "biscuit-bind" {
            out.push(format!("{edge}: `biscuit-bind` stays dependency-free"));
        } else if to_tools || d.name == "xtask" {
            out.push(format!("{edge}: crates/ never depend on tools/ or xtask"));
        } else if d.name == "biscuit-bind" {
            out.push(format!("{edge}: nothing depends on `biscuit-bind`"));
        } else if let Some(allowed) = allowed.filter(|_| workspace) {
            if !allowed.contains(&d.name.as_str()) {
                let list = if allowed.is_empty() { "none".to_owned() } else { allowed.join(", ") };
                out.push(format!("{edge}: `{package}` may depend only on [{list}] (downward-only DAG)"));
            }
        }
    }
    out
}

/// Checks every `crates/*/Cargo.toml` under `root`, resolving inherited entries through `root/Cargo.toml`.
pub fn check(root: &Path, errors: &mut Vec<String>) {
    let workspace = match std::fs::read_to_string(root.join("Cargo.toml")) {
        Ok(text) => workspace_deps(&text),
        Err(e) => {
            errors.push(format!("crate DAG: cannot read the root Cargo.toml: {e}"));
            return;
        }
    };
    let dir = root.join("crates");
    let entries = match std::fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) => {
            errors.push(format!("crate DAG: cannot read {}: {e}", dir.display()));
            return;
        }
    };
    let mut manifests: Vec<_> = entries.flatten().map(|e| e.path().join("Cargo.toml")).filter(|p| p.is_file()).collect();
    manifests.sort();
    for m in manifests {
        let shown = m.strip_prefix(root).unwrap_or(&m).display().to_string().replace('\\', "/");
        match std::fs::read_to_string(&m) {
            Ok(text) => errors.extend(violations(&shown, &text, &workspace)),
            Err(e) => errors.push(format!("{shown}: unreadable: {e}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPU: &str = "[package]\nname = \"biscuit-gpu\"\n\n[dependencies]\nash.workspace = true\nbiscuit-frame = { path = \"../frame\" }\nbiscuit-mem = { path = \"../mem\" }\n";

    /// A root manifest declaring registry crates, a workspace crate, a renamed one and a tool.
    const ROOT: &str = "[workspace]\nmembers = [\"crates/*\"]\n\n[workspace.dependencies]\nash = { version = \"0.38\" }\n\
        windows-sys = \"0.61\"\nbiscuit-gpu = { path = \"crates/gpu\" }\ngfx = { path = \"crates/gpu\", package = \"biscuit-gpu\" }\n\
        [workspace.dependencies.probe]\npath = \"tools/oracle\"\npackage = \"biscuit-oracle\"\n";

    fn check(manifest: &str) -> Vec<String> {
        violations("m", manifest, &workspace_deps(ROOT))
    }

    #[test]
    fn allowed_edges_pass() {
        assert!(check(GPU).is_empty());
        let mem = "[package]\nname = \"biscuit-mem\"\n[target.'cfg(windows)'.dependencies]\nwindows-sys.workspace = true\n";
        assert!(check(mem).is_empty());
    }

    #[test]
    fn forbidden_edges_fail() {
        let up = format!("{GPU}biscuit-stream = {{ path = \"../stream\" }}\n");
        assert_eq!(check(&up).len(), 1);
        let tools = "[package]\nname = \"biscuit-os\"\n[dev-dependencies.oracle]\npath = \"../../tools/oracle\"\n";
        assert_eq!(check(tools).len(), 1);
        let bind = "[package]\nname = \"biscuit-isa\"\n[dependencies]\nbiscuit-bind = { path = \"../bind\" }\n";
        assert_eq!(check(bind).len(), 1);
        let bind_dep = "[package]\nname = \"biscuit-bind\"\n[dependencies]\nserde = \"1\"\n";
        assert_eq!(check(bind_dep).len(), 1);
    }

    /// Inherited (`foo.workspace = true`, `{ workspace = true }`, a `[dependencies.foo]` header) and renamed
    /// (`package = ...`, inline or dotted) forbidden edges are caught under their effective package and path.
    #[test]
    fn inherited_and_renamed_edges_fail() {
        let mem = |deps: &str| format!("[package]\nname = \"biscuit-mem\"\n{deps}");
        for deps in [
            "[dependencies]\nbiscuit-gpu.workspace = true\n",
            "[dependencies]\ngfx = { workspace = true, features = [] }\n",
            "[dev-dependencies.gfx]\nworkspace = true\n",
            "[dependencies]\nprobe.workspace = true\n",
            "[dependencies]\ng = { package = \"biscuit-gpu\", path = \"../gpu\" }\n",
            "[dependencies]\ng.package = \"biscuit-gpu\"\ng.path = \"../gpu\"\n",
            "[dependencies]\nmissing.workspace = true\n",
        ] {
            assert_eq!(check(&mem(deps)).len(), 1, "{deps}");
        }
        assert!(check(&mem("[dependencies]\nash.workspace = true\n")).is_empty(), "a registry crate");
        let gpu = "[package]\nname = \"biscuit-gpu\"\n[dependencies]\nprobe = { workspace = true }\n";
        assert!(check(gpu)[0].contains("tools/"), "an inherited path under tools/");
    }

    /// A manifest of `package` with one path dependency per name in `deps`.
    fn crate_with(package: &str, deps: &[&str]) -> String {
        let mut m = format!("[package]\nname = \"{package}\"\n[dependencies]\nwindows-sys.workspace = true\n");
        for d in deps {
            m += &format!("{d} = {{ path = \"../{}\" }}\n", d.trim_start_matches("biscuit-"));
        }
        m
    }

    #[test]
    fn loader_row() {
        assert!(check(&crate_with("biscuit-loader", &[])).is_empty());
        assert_eq!(check(&crate_with("biscuit-loader", &["biscuit-mem"])).len(), 1);
        assert_eq!(check(&crate_with("biscuit-loader", &["biscuit-os"])).len(), 1);
    }

    #[test]
    fn os_row() {
        assert!(check(&crate_with("biscuit-os", &["biscuit-mem", "biscuit-loader"])).is_empty());
        assert_eq!(check(&crate_with("biscuit-os", &["biscuit-svc"])).len(), 1);
    }

    #[test]
    fn svc_row() {
        assert!(check(&crate_with("biscuit-svc", &["biscuit-os"])).is_empty());
        let direct = check(&crate_with("biscuit-svc", &["biscuit-os", "biscuit-loader", "biscuit-mem"]));
        assert_eq!(direct.len(), 2, "loader types come through biscuit-os only: {direct:?}");
    }

    #[test]
    fn d3d12_row() {
        let allowed = ["biscuit-mem", "biscuit-frame", "biscuit-gpu", "biscuit-lift", "biscuit-os"];
        assert!(check(&crate_with("biscuit-d3d12", &allowed)).is_empty());
        for forbidden in ["biscuit-svc", "biscuit-loader", "biscuit-stream"] {
            assert_eq!(check(&crate_with("biscuit-d3d12", &[forbidden])).len(), 1, "{forbidden}");
        }
    }

    #[test]
    fn storage_row() {
        let allowed = ["biscuit-mem", "biscuit-stream", "biscuit-gpu", "biscuit-os"];
        assert!(check(&crate_with("biscuit-storage", &allowed)).is_empty());
        for forbidden in ["biscuit-d3d12", "biscuit-frame", "biscuit-lift", "biscuit-loader", "biscuit-svc"] {
            assert_eq!(check(&crate_with("biscuit-storage", &[forbidden])).len(), 1, "{forbidden}");
        }
    }
}
