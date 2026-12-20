//! stricklandd — Content-addressed FLAC stem vault server for blackbox (10.10.69.3).
//!
//! Stores 2-stem default (`vocals.flac`, `instrumental.flac`) and optional on-demand
//! karaoke splits (`lead.flac`, `backing.flac`) under `<root>/blobs/<ab>/<sha256>/`,
//! indexed in `<root>/stems.db` (SQLite WAL mode) with SHA-256 + perceptual audio fingerprint lookup.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

const ALLOWED_STEMS: &[&str] = &[
    "vocals.flac",
    "instrumental.flac",
    "lead.flac",
    "backing.flac",
];

#[derive(Clone)]
struct VaultState {
    root: PathBuf,
    db: Arc<Mutex<Connection>>,
}

#[derive(Serialize)]
struct HealthResp {
    ok: bool,
    vault: String,
    tracks: i64,
    total_bytes: i64,
}

#[derive(Serialize)]
struct TrackSummary {
    sha256: String,
    title: String,
    model: String,
    duration_ms: i64,
    sample_rate: i64,
    fp_hex: String,
    stems: Vec<String>,
    total_bytes: i64,
}

#[derive(Serialize)]
struct StatsResp {
    vault: String,
    tracks: i64,
    total_bytes: i64,
    recent: Vec<TrackSummary>,
}

#[derive(Deserialize)]
struct RegisterTrackReq {
    sha256: String,
    title: String,
    model: String,
    duration_ms: i64,
    sample_rate: i64,
    #[serde(default)]
    fp_hex: String,
}

#[derive(Serialize)]
struct LookupResp {
    hit: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    match_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hamming: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    duration_ms: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sample_rate: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stems: Option<HashMap<String, String>>,
}

fn is_valid_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn blob_dir(root: &Path, sha256: &str) -> PathBuf {
    root.join("blobs").join(&sha256[..2]).join(sha256)
}

fn existing_stems(root: &Path, sha256: &str) -> (HashMap<String, String>, i64) {
    let dir = blob_dir(root, sha256);
    let mut map = HashMap::new();
    let mut bytes = 0i64;
    for &fname in ALLOWED_STEMS {
        let p = dir.join(fname);
        if let Ok(md) = fs::metadata(&p) {
            if md.is_file() && md.len() > 0 {
                let key = fname.trim_end_matches(".flac").to_string();
                map.insert(key, format!("/v1/blobs/{sha256}/{fname}"));
                bytes += md.len() as i64;
            }
        }
    }
    (map, bytes)
}

fn init_db(root: &Path) -> rusqlite::Result<Connection> {
    fs::create_dir_all(root.join("blobs")).expect("create blobs dir");
    let conn = Connection::open(root.join("stems.db"))?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         CREATE TABLE IF NOT EXISTS tracks (
             sha256 TEXT PRIMARY KEY,
             title TEXT NOT NULL,
             model TEXT NOT NULL,
             duration_ms INTEGER NOT NULL,
             sample_rate INTEGER NOT NULL,
             fp_hex TEXT NOT NULL DEFAULT '',
             total_bytes INTEGER NOT NULL DEFAULT 0,
             created_at INTEGER NOT NULL
         );
         CREATE INDEX IF NOT EXISTS idx_tracks_dur ON tracks(duration_ms);",
    )?;
    Ok(conn)
}

fn json_resp<T: Serialize>(status: u16, body: &T) -> Response<io::Cursor<Vec<u8>>> {
    let data = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let hdr = Header::from_bytes(&b"Content-Type"[..], &b"application/json"[..]).unwrap();
    Response::from_data(data)
        .with_status_code(StatusCode(status))
        .with_header(hdr)
}

fn err_resp(status: u16, msg: &str) -> Response<io::Cursor<Vec<u8>>> {
    let body = serde_json::json!({ "error": msg });
    json_resp(status, &body)
}

fn parse_query(url: &str) -> (&str, HashMap<String, String>) {
    let mut q = HashMap::new();
    let (path, qs) = match url.split_once('?') {
        Some((p, s)) => (p, s),
        None => (url, ""),
    };
    for pair in qs.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            q.insert(k.to_string(), url_decode(v));
        }
    }
    (path, q)
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3]) {
                if let Ok(val) = u8::from_str_radix(hex, 16) {
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn handle_request(state: &VaultState, mut req: Request) {
    let method = req.method().clone();
    let raw_url = req.url().to_string();
    let (path, query) = parse_query(&raw_url);

    // GET /v1/health
    if method == Method::Get && path == "/v1/health" {
        let db = state.db.lock().unwrap();
        let (tracks, total_bytes): (i64, i64) = db
            .query_row(
                "SELECT COUNT(*), COALESCE(SUM(total_bytes), 0) FROM tracks",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap_or((0, 0));
        let _ = req.respond(json_resp(
            200,
            &HealthResp {
                ok: true,
                vault: state.root.display().to_string(),
                tracks,
                total_bytes,
            },
        ));
        return;
    }

    // GET /v1/stats
    if method == Method::Get && path == "/v1/stats" {
        let db = state.db.lock().unwrap();
        let (tracks, total_bytes): (i64, i64) = db
            .query_row(
                "SELECT COUNT(*), COALESCE(SUM(total_bytes), 0) FROM tracks",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap_or((0, 0));
        let mut recent = Vec::new();
        if let Ok(mut stmt) = db.prepare(
            "SELECT sha256, title, model, duration_ms, sample_rate, fp_hex, total_bytes
             FROM tracks ORDER BY created_at DESC LIMIT 25",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i64>(3)?,
                    r.get::<_, i64>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, i64>(6)?,
                ))
            }) {
                for row in rows.flatten() {
                    let (stems_map, _) = existing_stems(&state.root, &row.0);
                    let mut stems: Vec<String> = stems_map.keys().cloned().collect();
                    stems.sort();
                    recent.push(TrackSummary {
                        sha256: row.0,
                        title: row.1,
                        model: row.2,
                        duration_ms: row.3,
                        sample_rate: row.4,
                        fp_hex: row.5,
                        stems,
                        total_bytes: row.6,
                    });
                }
            }
        }
        let _ = req.respond(json_resp(
            200,
            &StatsResp {
                vault: state.root.display().to_string(),
                tracks,
                total_bytes,
                recent,
            },
        ));
        return;
    }

    // GET /v1/lookup?sha256=...&fp=...&dur_ms=...
    if method == Method::Get && path == "/v1/lookup" {
        let sha_q = query.get("sha256").map(|s| s.to_lowercase());
        let fp_q = query
            .get("fp")
            .and_then(|s| u64::from_str_radix(s.trim(), 16).ok());
        let dur_q = query.get("dur_ms").and_then(|s| s.parse::<i64>().ok());

        let db = state.db.lock().unwrap();
        // 1. Exact SHA-256 lookup
        if let Some(ref sha) = sha_q {
            if is_valid_sha256(sha) {
                let row = db.query_row(
                    "SELECT sha256, title, model, duration_ms, sample_rate FROM tracks WHERE sha256 = ?1",
                    params![sha],
                    |r| {
                        Ok((
                            r.get::<_, String>(0)?,
                            r.get::<_, String>(1)?,
                            r.get::<_, String>(2)?,
                            r.get::<_, i64>(3)?,
                            r.get::<_, i64>(4)?,
                        ))
                    },
                );
                if let Ok((s, title, model, duration_ms, sample_rate)) = row {
                    let (stems, _) = existing_stems(&state.root, &s);
                    if stems.contains_key("vocals") && stems.contains_key("instrumental") {
                        let _ = req.respond(json_resp(
                            200,
                            &LookupResp {
                                hit: true,
                                match_kind: Some("sha256".into()),
                                hamming: Some(0),
                                sha256: Some(s),
                                title: Some(title),
                                model: Some(model),
                                duration_ms: Some(duration_ms),
                                sample_rate: Some(sample_rate),
                                stems: Some(stems),
                            },
                        ));
                        return;
                    }
                }
            }
        }

        // 2. Perceptual audio fingerprint fallback (within +-1500 ms duration guard)
        if let (Some(fp_want), Some(dur_want)) = (fp_q, dur_q) {
            if let Ok(mut stmt) = db.prepare(
                "SELECT sha256, title, model, duration_ms, sample_rate, fp_hex
                 FROM tracks WHERE ABS(duration_ms - ?1) <= 1500 AND fp_hex != ''",
            ) {
                let mut best: Option<(u32, String, String, String, i64, i64)> = None;
                if let Ok(rows) = stmt.query_map(params![dur_want], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, i64>(3)?,
                        r.get::<_, i64>(4)?,
                        r.get::<_, String>(5)?,
                    ))
                }) {
                    for row in rows.flatten() {
                        if let Ok(fp_have) = u64::from_str_radix(&row.5, 16) {
                            let dist = (fp_want ^ fp_have).count_ones();
                            if dist <= 6 && best.as_ref().map_or(true, |b| dist < b.0) {
                                best = Some((dist, row.0, row.1, row.2, row.3, row.4));
                            }
                        }
                    }
                }
                if let Some((dist, s, title, model, duration_ms, sample_rate)) = best {
                    let (stems, _) = existing_stems(&state.root, &s);
                    if stems.contains_key("vocals") && stems.contains_key("instrumental") {
                        let _ = req.respond(json_resp(
                            200,
                            &LookupResp {
                                hit: true,
                                match_kind: Some("fingerprint".into()),
                                hamming: Some(dist),
                                sha256: Some(s),
                                title: Some(title),
                                model: Some(model),
                                duration_ms: Some(duration_ms),
                                sample_rate: Some(sample_rate),
                                stems: Some(stems),
                            },
                        ));
                        return;
                    }
                }
            }
        }

        let _ = req.respond(json_resp(
            200,
            &LookupResp {
                hit: false,
                match_kind: None,
                hamming: None,
                sha256: None,
                title: None,
                model: None,
                duration_ms: None,
                sample_rate: None,
                stems: None,
            },
        ));
        return;
    }

    // POST /v1/tracks
    if method == Method::Post && path == "/v1/tracks" {
        let mut buf = String::new();
        if req.as_reader().read_to_string(&mut buf).is_err() {
            let _ = req.respond(err_resp(400, "failed reading body"));
            return;
        }
        let body: RegisterTrackReq = match serde_json::from_str(&buf) {
            Ok(v) => v,
            Err(e) => {
                let _ = req.respond(err_resp(400, &format!("invalid json: {e}")));
                return;
            }
        };
        let sha = body.sha256.to_lowercase();
        if !is_valid_sha256(&sha) {
            let _ = req.respond(err_resp(400, "invalid sha256"));
            return;
        }
        let (stems, total_bytes) = existing_stems(&state.root, &sha);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let dir = blob_dir(&state.root, &sha);
        let _ = fs::create_dir_all(&dir);
        let meta = serde_json::json!({
            "sha256": sha,
            "title": body.title,
            "model": body.model,
            "duration_ms": body.duration_ms,
            "sample_rate": body.sample_rate,
            "fp_hex": body.fp_hex,
            "stems": stems,
            "total_bytes": total_bytes,
            "updated_at": now,
        });
        let _ = fs::write(
            dir.join("meta.json"),
            serde_json::to_vec_pretty(&meta).unwrap_or_default(),
        );
        let db = state.db.lock().unwrap();
        let res = db.execute(
            "INSERT INTO tracks (sha256, title, model, duration_ms, sample_rate, fp_hex, total_bytes, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
             ON CONFLICT(sha256) DO UPDATE SET
               title = excluded.title,
               model = excluded.model,
               duration_ms = excluded.duration_ms,
               sample_rate = excluded.sample_rate,
               fp_hex = CASE WHEN excluded.fp_hex != '' THEN excluded.fp_hex ELSE tracks.fp_hex END,
               total_bytes = excluded.total_bytes",
            params![
                sha,
                body.title,
                body.model,
                body.duration_ms,
                body.sample_rate,
                body.fp_hex,
                total_bytes,
                now
            ],
        );
        match res {
            Ok(_) => {
                let _ = req.respond(json_resp(200, &meta));
            }
            Err(e) => {
                let _ = req.respond(err_resp(500, &format!("db error: {e}")));
            }
        }
        return;
    }

    // PUT /v1/blobs/<sha256>/<stem>  or  GET /v1/blobs/<sha256>/<stem>
    if let Some(rest) = path.strip_prefix("/v1/blobs/") {
        let parts: Vec<&str> = rest.split('/').collect();
        if parts.len() == 2 && is_valid_sha256(parts[0]) && ALLOWED_STEMS.contains(&parts[1]) {
            let sha = parts[0].to_lowercase();
            let fname = parts[1];
            let dir = blob_dir(&state.root, &sha);
            let target = dir.join(fname);

            if method == Method::Put {
                if let Err(e) = fs::create_dir_all(&dir) {
                    let _ = req.respond(err_resp(500, &format!("mkdir failed: {e}")));
                    return;
                }
                let tmp = dir.join(format!(".{fname}.tmp"));
                let mut f = match File::create(&tmp) {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = req.respond(err_resp(500, &format!("create failed: {e}")));
                        return;
                    }
                };
                match io::copy(req.as_reader(), &mut f) {
                    Ok(written) => {
                        drop(f);
                        if let Err(e) = fs::rename(&tmp, &target) {
                            let _ = fs::remove_file(&tmp);
                            let _ = req.respond(err_resp(500, &format!("rename failed: {e}")));
                            return;
                        }
                        let _ = req.respond(json_resp(
                            200,
                            &serde_json::json!({
                                "ok": true,
                                "sha256": sha,
                                "file": fname,
                                "bytes": written
                            }),
                        ));
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&tmp);
                        let _ = req.respond(err_resp(500, &format!("upload write failed: {e}")));
                    }
                }
                return;
            }

            if method == Method::Get {
                match File::open(&target) {
                    Ok(file) => {
                        let len = file.metadata().map(|m| m.len() as usize).ok();
                        let hdr = Header::from_bytes(&b"Content-Type"[..], &b"audio/flac"[..]).unwrap();
                        let resp = Response::new(StatusCode(200), vec![hdr], file, len, None);
                        let _ = req.respond(resp);
                    }
                    Err(_) => {
                        let _ = req.respond(err_resp(404, "blob not found"));
                    }
                }
                return;
            }
        }
    }

    let _ = req.respond(err_resp(404, "not found"));
}

fn main() {
    let mut root = PathBuf::from("/new-pool/stems");
    let mut bind = String::from("0.0.0.0:8765");
    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--root" if i + 1 < args.len() => {
                root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--bind" if i + 1 < args.len() => {
                bind = args[i + 1].clone();
                i += 2;
            }
            "--help" | "-h" => {
                eprintln!("Usage: stricklandd [--root /new-pool/stems] [--bind 0.0.0.0:8765]");
                return;
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
    }

    let conn = init_db(&root).expect("initialize stems.db");
    let state = VaultState {
        root: root.clone(),
        db: Arc::new(Mutex::new(conn)),
    };

    let server = Server::http(&bind).expect("bind HTTP server");
    eprintln!(
        "stricklandd: serving stem vault at {} on http://{}",
        root.display(),
        bind
    );

    for req in server.incoming_requests() {
        let st = state.clone();
        thread::spawn(move || handle_request(&st, req));
    }
}
