//! Exercise the installed-style entry point through real line-delimited pipes.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdout, Command, Stdio},
    sync::atomic::{AtomicU32, Ordering},
};
struct Client {
    child: Child,
    out: BufReader<ChildStdout>,
    root: PathBuf,
    id: u64,
}
impl Drop for Client {
    fn drop(&mut self) {
        self.child.stdin.take();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.root);
    }
}
impl Client {
    fn start() -> Self {
        static ID: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join(format!(
            "bd-material-mcp-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        let mut child = Command::new(env!("CARGO_BIN_EXE_bluedraft-material"))
            .args(["mcp", "--max-res", "128", "--max-samples", "4", "--root"])
            .arg(&root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let out = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            out,
            root,
            id: 0,
        }
    }
    fn send(&mut self, line: &str) {
        writeln!(self.child.stdin.as_mut().unwrap(), "{line}").unwrap();
    }
    fn read(&mut self) -> Value {
        let mut s = String::new();
        assert_ne!(self.out.read_line(&mut s).unwrap(), 0);
        let m: Value = serde_json::from_str(&s).unwrap();
        assert_eq!(m["jsonrpc"], "2.0");
        m
    }
    fn request(&mut self, method: &str, params: Value) -> Value {
        self.id += 1;
        self.send(
            &json!({"jsonrpc":"2.0","id":self.id,"method":method,"params":params}).to_string(),
        );
        let result = self.read();
        assert_eq!(result["id"], self.id);
        result
    }
    fn initialize(&mut self, version: &str) -> Value {
        let r=self.request("initialize",json!({"protocolVersion":version,"capabilities":{},"clientInfo":{"name":"material-integration","version":"1"}}));
        self.send(&json!({"jsonrpc":"2.0","method":"notifications/initialized"}).to_string());
        assert_eq!(
            r["result"]["serverInfo"]["version"],
            env!("CARGO_PKG_VERSION")
        );
        r["result"].clone()
    }
    fn call(&mut self, tool: &str, args: Value) -> Value {
        let m = self.request("tools/call", json!({"name":tool,"arguments":args}));
        assert!(m["error"].is_null(), "{m}");
        m["result"].clone()
    }
    fn ok(&mut self, tool: &str, args: Value) -> Value {
        let r = self.call(tool, args);
        assert_eq!(r["isError"], false, "{r}");
        let plain: Value = serde_json::from_str(r["content"][0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(r["structuredContent"], plain);
        plain
    }
}
#[test]
fn edit_validate_render_all_channels_inspect_and_reproduce() {
    let mut c = Client::start();
    assert_eq!(c.initialize("2025-11-25")["protocolVersion"], "2025-11-25");
    let tools = c.request("tools/list", json!({}));
    assert!(tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .all(|t| t["inputSchema"]["type"] == "object"));
    let catalog = c.ok("material_catalog", json!({}));
    for name in catalog["presets"].as_array().unwrap() {
        let r = c.ok("material_recipe", json!({"preset":name}));
        assert_eq!(r["recipe"]["name"], *name);
        c.ok("material_check", json!({"recipe":r["recipe"],"res":32}));
    }
    let mut r = c.ok("material_recipe", json!({"preset":"ink-velvet"}))["recipe"].take();
    r["base"]["albedo"] = json!("#345534");
    let plan = c.ok("material_check", json!({"recipe":r,"res":96,"samples":4}));
    assert_eq!(plan["resolution"], 96);
    let receipt = c.ok(
        "material_render",
        json!({"recipe":r,"res":96,"samples":4,"seed":66,"output":"green"}),
    );
    assert!(c.root.join("green/manifest.json").is_file());
    let verified = c.ok(
        "material_verify",
        json!({"bundle":"green","reproduce":true}),
    );
    assert_eq!(verified["reproduced"], true);
    assert_eq!(verified["recipe_sha256"], receipt["recipe_sha256"]);
    let audit = c.ok("material_audit", json!({"bundle":"green"}));
    assert_eq!(audit["consistent"], true, "{audit}");
    assert_eq!(audit["masks"]["weft"]["active"], true);
    let plan =
        json!({"bundle":"green","output":"swatch","segments":16,"window_mm":[10.,1.,40.,10.]});
    let model = c.ok("material_specimen", plan.clone());
    assert_eq!(model["geometry_grid"], json!([16, 4]));
    assert_eq!(c.call("material_specimen", plan)["isError"], true);
    let stored = c.ok("material_recipe", json!({"bundle":"green"}));
    assert_eq!(stored["recipe"]["seed"], 66);
    assert_eq!(stored["recipe"]["base"]["albedo"], "#345534");
    for key in ["albedo", "roughness", "orm", "normal", "height", "weft"] {
        let arg = if key == "weft" {
            json!({"bundle":"green","mask":key,"size":37})
        } else {
            json!({"bundle":"green","channel":key,"size":37})
        };
        let reply = c.call("material_view", arg);
        assert_eq!(reply["isError"], false);
        let img = &reply["content"][1];
        assert_eq!(img["mimeType"], "image/png");
        let bytes = STANDARD.decode(img["data"].as_str().unwrap()).unwrap();
        let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes))
            .read_info()
            .unwrap();
        assert_eq!((decoder.info().width, decoder.info().height), (37, 37));
        let mut raw = vec![0; decoder.output_buffer_size().unwrap()];
        decoder.next_frame(&mut raw).unwrap();
        decoder.finish().unwrap();
        assert!(raw.windows(2).any(|a| a[0] != a[1]), "blank {key}");
    }
    c.ok(
        "material_inspect",
        json!({"bundle":"green","output":"green-report","size":40}),
    );
    assert!(c.root.join("green-report.html").is_file());
}
#[test]
fn malformed_lines_errors_and_legacy_client_recover() {
    let mut c = Client::start();
    assert_eq!(c.request("tools/list", json!({}))["error"]["code"], -32002);
    c.send("{");
    assert_eq!(c.read()["error"]["code"], -32700);
    c.send(&"0".repeat(1024 * 1024 + 20));
    assert_eq!(c.read()["error"]["code"], -32600);
    assert_eq!(c.initialize("2024-11-05")["protocolVersion"], "2024-11-05");
    let r = c.call("material_catalog", json!({}));
    assert!(r.get("structuredContent").is_none());
    assert_eq!(r["content"][0]["type"], "text");
    assert_eq!(
        c.request("tools/call", json!({"name":"bad"}))["error"]["code"],
        -32602
    );
    assert_eq!(
        c.request("not-a-method", json!({}))["error"]["code"],
        -32601
    );
    c.send(r#"{"jsonrpc":"2.0","id":"as-string","method":"ping"}"#);
    assert_eq!(c.read()["id"], "as-string");
    assert_eq!(c.request("ping", json!({}))["result"], json!({}));
}
#[test]
fn invalid_paths_conflicts_and_budgets_leave_work_unchanged() {
    let mut c = Client::start();
    assert_eq!(c.initialize("future")["protocolVersion"], "2025-11-25");
    for id in [
        "absolute/path",
        "../../outside",
        ".",
        "..",
        "C:\\other",
        "",
        "nul",
    ] {
        let r = c.call(
            "material_render",
            json!({"preset":"ash-glaze","res":16,"output":id}),
        );
        assert_eq!(r["isError"], true);
    }
    for bad in [
        json!({"preset":"ash-glaze","res":129,"output":"a"}),
        json!({"preset":"ash-glaze","res":64,"samples":16,"output":"a"}),
        json!({"preset":"ash-glaze","res":16,"throuhg":"pinholes","output":"a"}),
        json!({"preset":"ash-glaze","res":16,"through":"pinholes","only":"pinholes","output":"a"}),
    ] {
        assert_eq!(c.call("material_render", bad)["isError"], true);
    }
    assert_eq!(fs::read_dir(&c.root).unwrap().count(), 0);
    let p = json!({"preset":"ash-glaze","res":32,"output":"a"});
    let old = c.ok("material_render", p.clone());
    assert_eq!(c.call("material_render", p)["isError"], true);
    let now = c.ok("material_verify", json!({"bundle":"a"}));
    assert_eq!(now["recipe_sha256"], old["recipe_sha256"]);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(c.root.join("a"), c.root.join("pointer")).unwrap();
        assert_eq!(
            c.call("material_verify", json!({"bundle":"pointer"}))["isError"],
            true
        );
        assert_eq!(
            c.call("material_view", json!({"bundle":"pointer"}))["isError"],
            true
        );
    }
    fs::write(c.root.join("a/albedo.png"), b"altered").unwrap();
    assert_eq!(
        c.call("material_view", json!({"bundle":"a"}))["isError"],
        true
    );
    assert_eq!(
        c.call("material_verify", json!({"bundle":"a"}))["isError"],
        true
    );
}

#[test]
fn loom_swatch_needs_the_structural_fields_and_never_overwrites() {
    let mut c = Client::start();
    c.initialize("2025-11-25");
    c.ok(
        "material_render",
        json!({"preset":"selvedge","res":96,"samples":4,"output":"thread"}),
    );
    let arg = json!({"bundle":"thread","output":"structure","threads":4});
    let result = c.ok("material_loom", arg.clone());
    assert_eq!(result["threads_per_side"], 4);
    assert_eq!(result["dye_samples"], 4);
    assert_eq!(result["omitted_relief_layers"], json!(["fuzz"]));
    let bytes = fs::read(c.root.join("structure.glb")).unwrap();
    assert_eq!(&bytes[..4], b"glTF");
    assert_eq!(c.call("material_loom", arg)["isError"], true);
    assert_eq!(
        c.call(
            "material_loom",
            json!({"bundle":"thread","output":"oversize","threads":17})
        )["isError"],
        true
    );
    assert_eq!(
        c.call(
            "material_loom",
            json!({"bundle":"thread","output":"../out"})
        )["isError"],
        true
    );
    assert_eq!(fs::read(c.root.join("structure.glb")).unwrap(), bytes);
}
