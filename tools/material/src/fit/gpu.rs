//! Bounded JSON-lines bridge. All 3D frames, including search probes, come
//! from the same WebGPU renderer. Only this embedded code enters the browser.
use anyhow::{ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdout, Command, Stdio},
};

pub struct Stage {
    child: Child,
    stdout: BufReader<ChildStdout>,
    pub info: Value,
}
impl Stage {
    pub fn open() -> Result<Self> {
        let mut child = Command::new("node")
            .arg("-e")
            .arg(include_str!("worker.cjs"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .context("start the WebGPU worker with Node")?;
        let stdout = BufReader::new(child.stdout.take().context("worker stdout")?);
        let mut stage = Self {
            child,
            stdout,
            info: Value::Null,
        };
        stage.info = stage.send(json!({"kind":"start","source":concat!(include_str!("../../web/object-plan.mjs"),"\n",include_str!("stage.js"))}))?;
        ensure!(
            stage.info["backend"] == "WebGPU",
            "a hardware WebGPU renderer is required"
        );
        Ok(stage)
    }
    pub fn send(&mut self, msg: Value) -> Result<Value> {
        let stdin = self.child.stdin.as_mut().context("worker stdin")?;
        serde_json::to_writer(&mut *stdin, &msg)?;
        stdin.write_all(b"\n")?;
        stdin.flush()?;
        let mut line = String::new();
        ensure!(
            self.stdout.read_line(&mut line)? > 0,
            "WebGPU worker stopped unexpectedly"
        );
        let mut reply: Value = serde_json::from_str(&line)?;
        if let Some(error) = reply["error"].as_str() {
            anyhow::bail!("WebGPU worker: {error}")
        }
        ensure!(reply["ok"].is_object(), "bad WebGPU response");
        Ok(reply["ok"].take())
    }
}
impl Drop for Stage {
    fn drop(&mut self) {
        if let Some(mut stdin) = self.child.stdin.take() {
            let _ = stdin.write_all(b"{\"kind\":\"quit\"}\n");
        }
        let _ = self.child.wait();
    }
}
pub fn png(v: &Value) -> Result<Vec<u8>> {
    Ok(STANDARD.decode(v.as_str().context("worker returned no image")?)?)
}
