//! Read a bounded, data-only portable study. No extraction and no path fields.
use super::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::io::Read;

const HEAD: usize = 44;
const LIMIT: usize = HEAD + 34 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Study {
    format: String,
    version: u32,
    setup: Value,
    view: Value,
}

pub struct Source {
    pub setup: Vec<u8>,
    pub model: Vec<u8>,
    pub view: Value,
}
pub fn open(path: &Path) -> Result<Source> {
    let m = fs::symlink_metadata(path)?;
    ensure!(
        m.is_file() && m.len() <= LIMIT as u64,
        "expected a local material study up to 34 MiB"
    );
    let mut bytes = Vec::with_capacity(m.len() as usize);
    fs::File::open(path)?
        .take((LIMIT + 1) as u64)
        .read_to_end(&mut bytes)?;
    parse(bytes)
}
fn parse(mut bytes: Vec<u8>) -> Result<Source> {
    ensure!(
        (HEAD..=LIMIT).contains(&bytes.len()) && &bytes[..8] == b"BDMAT1\r\n",
        "expected a .bdmaterial study or use --input for a setup file"
    );
    let n = u32::from_le_bytes(bytes[8..12].try_into()?) as usize;
    ensure!(
        (1..=2 * 1024 * 1024).contains(&n)
            && bytes.len() > HEAD + n
            && bytes.len() - HEAD - n <= 32 * 1024 * 1024,
        "invalid study lengths"
    );
    let raw = &bytes[HEAD..HEAD + n];
    ensure!(
        Sha256::digest(raw)[..] == bytes[12..HEAD],
        "study metadata hash mismatch"
    );
    let doc: Study = serde_json::from_slice(raw)?;
    ensure!(
        doc.format == "bluedraft.material-study" && doc.version == 1,
        "unknown study format or version"
    );
    // Camera and playhead are for the interactive viewer only.
    ensure!(
        doc.view.is_null() || doc.view.is_object(),
        "invalid study view"
    );
    ensure!(
        doc.setup["input_sha256"] == sha(&bytes[HEAD + n..]),
        "study model hash mismatch"
    );
    let setup = serde_json::to_vec(&doc.setup)?;
    ensure!(setup.len() <= 2 * 1024 * 1024, "setup size limit exceeded");
    bytes.drain(..HEAD + n);
    Ok(Source {
        setup,
        model: bytes,
        view: doc.view,
    })
}

/// Prepare the header once. The original GLB is appended verbatim, even
/// when the editor selected a single part of the source.
pub(crate) fn header(setup: &Value, view: &Value) -> Result<Vec<u8>> {
    let data = serde_json::to_vec(
        &json!({"format":"bluedraft.material-study","version":1,"view":view,"setup":setup}),
    )?;
    ensure!(
        data.len() <= 2 * 1024 * 1024,
        "study metadata exceeds two MiB"
    );
    let mut out = b"BDMAT1\r\n".to_vec();
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&Sha256::digest(&data));
    out.extend_from_slice(&data);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    pub fn encode(setup: &Value, model: &[u8]) -> Vec<u8> {
        let meta = serde_json::to_vec(
            &json!({"format":"bluedraft.material-study","version":1,"view":null,"setup":setup}),
        )
        .unwrap();
        let mut buf = b"BDMAT1\r\n".to_vec();
        buf.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        buf.extend_from_slice(&Sha256::digest(&meta));
        buf.extend_from_slice(&meta);
        buf.extend_from_slice(model);
        buf
    }
    #[test]
    fn envelope_rejects_bad_lengths_truncations_and_corruption() {
        let model = b"opaque bytes with spaces";
        let bytes = encode(&json!({"input_sha256":sha(model)}), model);
        assert_eq!(parse(bytes.clone()).unwrap().model, model);
        for i in 0..bytes.len() {
            assert!(parse(bytes[..i].to_vec()).is_err());
            let mut bad = bytes.clone();
            bad[i] ^= 128;
            assert!(parse(bad).is_err());
        }
        let mut extra = bytes;
        extra.push(0);
        assert!(parse(extra).is_err());
    }
}
