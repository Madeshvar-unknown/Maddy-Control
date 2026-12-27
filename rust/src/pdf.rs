//! Content-indexed, deduplicated "Bring Me This PDF" store backed by SQLite FTS5.
//!
//! `index_pdfs` reuses Step 1's safe personal-folder allowlist and system
//! blocklist from `file_tools`, skips unchanged PDFs (`path + mtime + size`),
//! extracts text from the first 3 pages with `pdf-extract` (capped at 4,000
//! chars), computes a `blake3` hash, and flags empty/image-only PDFs with
//! `needs_ocr = 1` so Kotlin can fill them offline via ML Kit.

use crate::file_tools::{
    folder_priority, full_hash, is_blocked_dir, relative_posix, ALLOWED_USER_DIRS, STORAGE_ROOT,
};
use rusqlite::{params, Connection, OptionalExtension};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Maximum characters returned by `read_pdf_text` for the 2B model context.
pub const DEFAULT_PDF_MAX_CHARS: usize = 6000;

/// Maximum characters stored per PDF in the FTS5 content index.
pub const INDEX_TEXT_MAX_CHARS: usize = 4000;

/// Maximum pages extracted during background indexing.
const INDEX_MAX_PAGES: usize = 3;

/// PDFs with fewer than this many extracted characters are flagged for offline OCR.
pub const OCR_MIN_CHARS: usize = 20;

/// Bump when the SQLite table/FTS5 schema changes so old DBs rebuild cleanly.
const SCHEMA_VERSION: &str = "3";

/// Stop words stripped from spoken PDF queries before FTS5 matching.
const QUERY_STOP_WORDS: &[&str] = &[
    "give", "bring", "get", "find", "show", "open", "share", "send", "fetch", "me", "my", "the",
    "a", "an", "please", "hey", "maddy", "file", "files", "copy", "of", "for", "pdf", "pdfs",
];

/// Marker returned for image-only / scanned PDFs with no extractable text.
pub const SCANNED_OR_EMPTY_PDF: &str = "SCANNED_OR_EMPTY_PDF";

/// Prefix for errors returned by `read_pdf_text`.
pub const PDF_READ_ERROR_PREFIX: &str = "PDF_READ_ERROR:";

#[derive(Debug, Serialize)]
pub struct PdfIndexReport {
    pub ok: bool,
    pub indexed: usize,
    pub skipped: usize,
    pub removed: usize,
    pub needs_ocr: usize,
    pub db_path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct PdfOpenReport {
    pub ok: bool,
    pub found: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub folder: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub relative_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snippet: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PdfMatch {
    pub path: String,
    pub filename: String,
    pub folder: String,
    pub relative_path: String,
    pub snippet: String,
    pub blake3_hash: String,
}

#[derive(Debug, Serialize)]
pub struct PdfSearchReport {
    pub ok: bool,
    pub query: String,
    pub matches: Vec<PdfMatch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Serialize)]
struct UpsertOcrReport {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct PdfIndexStats {
    pub ok: bool,
    pub total: usize,
    pub ocr_pending: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// JNI bridge entrypoint: incrementally indexes PDFs in allowed user folders.
pub fn index_pdfs_json(db_path: &str) -> String {
    let report = index_pdfs(Path::new(STORAGE_ROOT), db_path);
    serialize_or_error(&report)
}

/// JNI bridge entrypoint: returns the best deduplicated PDF match.
pub fn open_pdf_json(db_path: &str, query: &str) -> String {
    let report = open_pdf(db_path, query);
    serialize_or_error(&report)
}

/// JNI bridge entrypoint: returns up to 5 deduplicated ranked PDF matches with snippets.
pub fn search_pdfs_json(db_path: &str, query: &str) -> String {
    let report = search_pdfs(db_path, query, 5);
    serialize_or_error(&report)
}

/// JNI bridge entrypoint: returns total indexed PDF count and pending OCR count.
pub fn pdf_index_stats_json(db_path: &str) -> String {
    let stats = pdf_index_stats(db_path);
    serialize_or_error(&stats)
}

/// JNI bridge entrypoint: returns a JSON array of PDF paths where `needs_ocr = 1`.
pub fn list_pdfs_needing_ocr_json(db_path: &str, limit: usize) -> String {
    let paths = list_pdfs_needing_ocr(db_path, limit);
    serde_json::to_string(&paths).unwrap_or_else(|_| "[]".to_string())
}

/// JNI bridge entrypoint: stores offline OCR text, updates FTS5, clears `needs_ocr`.
pub fn upsert_pdf_ocr_text_json(db_path: &str, path: &str, ocr_text: &str) -> String {
    let report = match upsert_pdf_ocr_text(db_path, path, ocr_text) {
        Ok(()) => UpsertOcrReport {
            ok: true,
            error: None,
        },
        Err(error) => UpsertOcrReport {
            ok: false,
            error: Some(error),
        },
    };
    serialize_or_error(&report)
}

/// JNI bridge entrypoint: extracts clean plain text from a PDF path.
pub fn read_pdf_text_jni(path: &str) -> String {
    read_pdf_text(path, DEFAULT_PDF_MAX_CHARS)
}

/// Extracts plain text from a PDF, collapses excessive whitespace, and safely
/// truncates to at most `max_chars` characters. Returns `SCANNED_OR_EMPTY_PDF`
/// when no text can be extracted.
pub fn read_pdf_text(path: &str, max_chars: usize) -> String {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return format!("{PDF_READ_ERROR_PREFIX} empty PDF path");
    }
    let file = Path::new(trimmed);
    if !file.is_file() {
        return format!("{PDF_READ_ERROR_PREFIX} PDF not found: {trimmed}");
    }
    let raw = match std::panic::catch_unwind(|| pdf_extract::extract_text(file)) {
        Ok(Ok(text)) => text,
        Ok(Err(error)) => return format!("{PDF_READ_ERROR_PREFIX} {error}"),
        Err(_) => return format!("{PDF_READ_ERROR_PREFIX} PDF parser panicked"),
    };
    let cleaned = clean_pdf_text(&raw);
    if cleaned.is_empty() {
        return SCANNED_OR_EMPTY_PDF.to_string();
    }
    truncate_chars(&cleaned, max_chars)
}

/// Extracts text from the first `max_pages` pages (capped at `max_chars`).
fn extract_first_pages_text(path: &Path, max_pages: usize, max_chars: usize) -> String {
    let pages_result = std::panic::catch_unwind(|| pdf_extract::extract_text_by_pages(path));
    let raw = match pages_result {
        Ok(Ok(pages)) => pages
            .into_iter()
            .take(max_pages)
            .collect::<Vec<_>>()
            .join("\n"),
        _ => match std::panic::catch_unwind(|| pdf_extract::extract_text(path)) {
            Ok(Ok(text)) => text,
            _ => String::new(),
        },
    };
    let cleaned = clean_pdf_text(&raw);
    truncate_chars(&cleaned, max_chars)
}

fn clean_pdf_text(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<String> = Vec::new();
    for line in normalized.split('\n') {
        let cleaned: String = line
            .chars()
            .filter(|c| *c == '\t' || !c.is_control())
            .collect();
        let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
        let trimmed = collapsed.trim();
        if trimmed.is_empty() {
            if !lines.last().map(|l| l.is_empty()).unwrap_or(true) {
                lines.push(String::new());
            }
        } else {
            lines.push(trimmed.to_string());
        }
    }
    while lines.last().map(|l| l.is_empty()).unwrap_or(false) {
        lines.pop();
    }
    lines.join("\n").trim().to_string()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let suffix = "\n…[truncated]";
    let suffix_len = suffix.chars().count();
    if max_chars <= suffix_len {
        return text.chars().take(max_chars).collect();
    }
    let keep = max_chars - suffix_len;
    let mut out: String = text.chars().take(keep).collect();
    out.push_str(suffix);
    out
}

fn serialize_or_error<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value)
        .unwrap_or_else(|_| r#"{"ok":false,"error":"Serialization failed."}"#.to_string())
}

fn open_db(db_path: &str) -> Result<Connection, String> {
    if db_path.trim().is_empty() {
        return Err("database path is empty".to_string());
    }
    let path = Path::new(db_path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create database folder: {e}"))?;
        }
    }

    let conn = Connection::open(path).map_err(|e| format!("cannot open database: {e}"))?;
    conn.busy_timeout(Duration::from_secs(5))
        .map_err(|e| format!("cannot configure database timeout: {e}"))?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         CREATE TABLE IF NOT EXISTS pdf_meta (
             key TEXT PRIMARY KEY,
             value TEXT NOT NULL
         );",
    )
    .map_err(|e| format!("cannot prepare PDF meta schema: {e}"))?;

    let existing_version: Option<String> = conn
        .query_row(
            "SELECT value FROM pdf_meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )
        .optional()
        .map_err(|e| format!("cannot read schema version: {e}"))?;

    if existing_version.as_deref() != Some(SCHEMA_VERSION) {
        conn.execute_batch(
            "DROP TABLE IF EXISTS pdf_fts;
             DROP TABLE IF EXISTS pdf_files;
             CREATE TABLE pdf_files (
                 path TEXT PRIMARY KEY,
                 filename TEXT NOT NULL,
                 folder TEXT NOT NULL,
                 relative_path TEXT NOT NULL,
                 mtime INTEGER NOT NULL,
                 size INTEGER NOT NULL,
                 blake3_hash TEXT NOT NULL,
                 content_text TEXT NOT NULL,
                 needs_ocr INTEGER NOT NULL DEFAULT 0
             );
             CREATE VIRTUAL TABLE pdf_fts USING fts5(
                 filename,
                 content_text,
                 path UNINDEXED,
                 folder UNINDEXED,
                 tokenize = 'porter unicode61 remove_diacritics 2'
             );
             INSERT INTO pdf_meta(key, value) VALUES ('schema_version', '3')
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value;",
        )
        .map_err(|e| format!("cannot migrate PDF index schema: {e}"))?;
    }

    Ok(conn)
}

fn file_mtime_secs(meta: &fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

struct ScannedPdf {
    path: PathBuf,
    path_str: String,
    filename: String,
    folder: String,
    relative_path: String,
    mtime: i64,
    size: i64,
}

fn collect_allowed_pdfs(root: &Path) -> Vec<ScannedPdf> {
    let mut out = Vec::new();
    for rel in ALLOWED_USER_DIRS {
        let scan_root = root.join(rel);
        if scan_root.is_dir() {
            collect_pdfs_in_dir(root, &scan_root, &mut out);
        }
    }
    out.sort_by(|a, b| a.path_str.cmp(&b.path_str));
    out
}

fn collect_pdfs_in_dir(root: &Path, dir: &Path, out: &mut Vec<ScannedPdf>) {
    let dir_rel = relative_posix(root, dir);
    if is_blocked_dir(&dir_rel) {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else { continue };
        if file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            collect_pdfs_in_dir(root, &path, out);
        } else if file_type.is_file() {
            let is_pdf = path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("pdf"))
                .unwrap_or(false);
            if !is_pdf {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            let filename = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let folder = path
                .parent()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            let relative_path = relative_posix(root, &path);
            let path_str = path.to_string_lossy().into_owned();
            out.push(ScannedPdf {
                path,
                path_str,
                filename,
                folder,
                relative_path,
                mtime: file_mtime_secs(&meta),
                size: meta.len() as i64,
            });
        }
    }
}

/// Incrementally indexes PDFs inside the Step 1 safe personal-folder allowlist.
pub fn index_pdfs(root: &Path, db_path: &str) -> PdfIndexReport {
    if !root.is_dir() {
        return PdfIndexReport {
            ok: false,
            indexed: 0,
            skipped: 0,
            removed: 0,
            needs_ocr: 0,
            db_path: db_path.to_string(),
            error: Some(format!("storage root not found: {}", root.display())),
        };
    }

    let mut conn = match open_db(db_path) {
        Ok(c) => c,
        Err(error) => {
            return PdfIndexReport {
                ok: false,
                indexed: 0,
                skipped: 0,
                removed: 0,
                needs_ocr: 0,
                db_path: db_path.to_string(),
                error: Some(error),
            }
        }
    };

    let existing: HashMap<String, (i64, i64)> = {
        let mut map = HashMap::new();
        if let Ok(mut stmt) = conn.prepare("SELECT path, mtime, size FROM pdf_files") {
            if let Ok(rows) = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, i64>(2)?,
                ))
            }) {
                for row in rows.flatten() {
                    map.insert(row.0, (row.1, row.2));
                }
            }
        }
        map
    };

    let pdfs = collect_allowed_pdfs(root);
    let seen_paths: HashSet<&str> = pdfs.iter().map(|p| p.path_str.as_str()).collect();
    let stale_paths: Vec<String> = existing
        .keys()
        .filter(|path| !seen_paths.contains(path.as_str()))
        .cloned()
        .collect();

    let mut indexed = 0usize;
    let mut skipped = 0usize;
    let mut needs_ocr_count = 0usize;

    let tx = match conn.transaction() {
        Ok(t) => t,
        Err(error) => {
            return PdfIndexReport {
                ok: false,
                indexed: 0,
                skipped: 0,
                removed: 0,
                needs_ocr: 0,
                db_path: db_path.to_string(),
                error: Some(format!("cannot start index transaction: {error}")),
            }
        }
    };

    for stale in &stale_paths {
        let _ = tx.execute("DELETE FROM pdf_fts WHERE path = ?1", params![stale]);
        let _ = tx.execute("DELETE FROM pdf_files WHERE path = ?1", params![stale]);
    }

    for pdf in &pdfs {
        if let Some(&(prev_mtime, prev_size)) = existing.get(&pdf.path_str) {
            if prev_mtime == pdf.mtime && prev_size == pdf.size {
                skipped += 1;
                continue;
            }
        }

        let content_text = extract_first_pages_text(&pdf.path, INDEX_MAX_PAGES, INDEX_TEXT_MAX_CHARS);
        let blake3_hash = full_hash(&pdf.path)
            .map(|h| h.to_hex().to_string())
            .unwrap_or_default();
        let needs_ocr: i64 = if content_text.chars().count() < OCR_MIN_CHARS {
            needs_ocr_count += 1;
            1
        } else {
            0
        };

        if tx
            .execute(
                "INSERT INTO pdf_files(path, filename, folder, relative_path, mtime, size, blake3_hash, content_text, needs_ocr)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(path) DO UPDATE SET
                     filename = excluded.filename,
                     folder = excluded.folder,
                     relative_path = excluded.relative_path,
                     mtime = excluded.mtime,
                     size = excluded.size,
                     blake3_hash = excluded.blake3_hash,
                     content_text = excluded.content_text,
                     needs_ocr = excluded.needs_ocr",
                params![
                    pdf.path_str,
                    pdf.filename,
                    pdf.folder,
                    pdf.relative_path,
                    pdf.mtime,
                    pdf.size,
                    blake3_hash,
                    content_text,
                    needs_ocr
                ],
            )
            .is_ok()
        {
            let _ = tx.execute("DELETE FROM pdf_fts WHERE path = ?1", params![pdf.path_str]);
            let _ = tx.execute(
                "INSERT INTO pdf_fts(filename, content_text, path, folder) VALUES (?1, ?2, ?3, ?4)",
                params![pdf.filename, content_text, pdf.path_str, pdf.folder],
            );
            indexed += 1;
        }
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    for (key, value) in [
        ("root", root.to_string_lossy().into_owned()),
        ("indexed_at", now.to_string()),
        ("count", pdfs.len().to_string()),
    ] {
        let _ = tx.execute(
            "INSERT INTO pdf_meta(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        );
    }

    if let Err(error) = tx.commit() {
        return PdfIndexReport {
            ok: false,
            indexed: 0,
            skipped: 0,
            removed: 0,
            needs_ocr: 0,
            db_path: db_path.to_string(),
            error: Some(format!("cannot commit PDF index: {error}")),
        };
    }

    PdfIndexReport {
        ok: true,
        indexed,
        skipped,
        removed: stale_paths.len(),
        needs_ocr: needs_ocr_count,
        db_path: db_path.to_string(),
        error: None,
    }
}

/// Returns total indexed PDFs and how many still have `needs_ocr = 1`.
pub fn pdf_index_stats(db_path: &str) -> PdfIndexStats {
    let conn = match open_db(db_path) {
        Ok(c) => c,
        Err(error) => {
            return PdfIndexStats {
                ok: false,
                total: 0,
                ocr_pending: 0,
                error: Some(error),
            }
        }
    };
    let total: i64 = conn
        .query_row("SELECT COUNT(*) FROM pdf_files", [], |row| row.get(0))
        .unwrap_or(0);
    let ocr_pending: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM pdf_files WHERE needs_ocr = 1",
            [],
            |row| row.get(0),
        )
        .unwrap_or(0);
    PdfIndexStats {
        ok: true,
        total: total.max(0) as usize,
        ocr_pending: ocr_pending.max(0) as usize,
        error: None,
    }
}

/// Returns up to `limit` paths currently flagged with `needs_ocr = 1`.
pub fn list_pdfs_needing_ocr(db_path: &str, limit: usize) -> Vec<String> {
    let Ok(conn) = open_db(db_path) else {
        return Vec::new();
    };
    let cap = limit.max(1) as i64;
    let Ok(mut stmt) = conn.prepare(
        "SELECT path FROM pdf_files WHERE needs_ocr = 1 ORDER BY mtime DESC LIMIT ?1",
    ) else {
        return Vec::new();
    };
    let Ok(rows) = stmt.query_map(params![cap], |row| row.get::<_, String>(0)) else {
        return Vec::new();
    };
    rows.flatten()
        .filter(|path| Path::new(path).is_file())
        .collect()
}

/// Saves OCR text for `path`, refreshes its FTS5 entry, and clears `needs_ocr = 0`.
pub fn upsert_pdf_ocr_text(db_path: &str, path: &str, ocr_text: &str) -> Result<(), String> {
    let trimmed_path = path.trim();
    if trimmed_path.is_empty() {
        return Err("PDF path is empty".to_string());
    }
    let cleaned = truncate_chars(&clean_pdf_text(ocr_text), INDEX_TEXT_MAX_CHARS);
    let mut conn = open_db(db_path)?;
    let tx = conn
        .transaction()
        .map_err(|e| format!("cannot start OCR update transaction: {e}"))?;

    let row: Option<(String, String)> = tx
        .query_row(
            "SELECT filename, folder FROM pdf_files WHERE path = ?1",
            params![trimmed_path],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()
        .map_err(|e| format!("cannot look up PDF row: {e}"))?;

    let Some((filename, folder)) = row else {
        return Err(format!("PDF not found in index: {trimmed_path}"));
    };

    tx.execute(
        "UPDATE pdf_files SET content_text = ?1, needs_ocr = 0 WHERE path = ?2",
        params![cleaned, trimmed_path],
    )
    .map_err(|e| format!("cannot update OCR text: {e}"))?;
    tx.execute("DELETE FROM pdf_fts WHERE path = ?1", params![trimmed_path])
        .map_err(|e| format!("cannot clear old FTS row: {e}"))?;
    tx.execute(
        "INSERT INTO pdf_fts(filename, content_text, path, folder) VALUES (?1, ?2, ?3, ?4)",
        params![filename, cleaned, trimmed_path, folder],
    )
    .map_err(|e| format!("cannot insert updated FTS row: {e}"))?;

    tx.commit()
        .map_err(|e| format!("cannot commit OCR update: {e}"))
}

#[derive(Debug)]
struct SearchRow {
    path: String,
    filename: String,
    folder: String,
    relative_path: String,
    blake3_hash: String,
    snippet: String,
    rank: f64,
}

fn is_better_duplicate_copy(candidate: &SearchRow, existing: &SearchRow) -> bool {
    let cand_prio = folder_priority(&candidate.relative_path);
    let exist_prio = folder_priority(&existing.relative_path);
    if cand_prio != exist_prio {
        return cand_prio < exist_prio;
    }
    if candidate.relative_path.len() != existing.relative_path.len() {
        return candidate.relative_path.len() < existing.relative_path.len();
    }
    candidate.relative_path < existing.relative_path
}

fn deduplicate_matches(rows: Vec<SearchRow>, max_results: usize) -> Vec<PdfMatch> {
    let mut best_by_hash: HashMap<String, SearchRow> = HashMap::new();
    let mut unhashed: Vec<SearchRow> = Vec::new();

    for row in rows {
        if !Path::new(&row.path).is_file() {
            continue;
        }
        if row.blake3_hash.is_empty() {
            unhashed.push(row);
            continue;
        }
        match best_by_hash.get(&row.blake3_hash) {
            Some(existing) if !is_better_duplicate_copy(&row, existing) => {
                // Keep existing cleaner/preferred copy, but carry its better rank if needed.
                let _ = existing;
            }
            _ => {
                let rank = best_by_hash
                    .get(&row.blake3_hash)
                    .map(|e| e.rank.min(row.rank))
                    .unwrap_or(row.rank);
                let mut chosen = row;
                chosen.rank = rank;
                best_by_hash.insert(chosen.blake3_hash.clone(), chosen);
            }
        }
    }

    let mut combined: Vec<SearchRow> = best_by_hash.into_values().collect();
    combined.extend(unhashed);
    combined.sort_by(|a, b| {
        a.rank
            .partial_cmp(&b.rank)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.relative_path.cmp(&b.relative_path))
    });
    combined.truncate(max_results);

    combined
        .into_iter()
        .map(|row| PdfMatch {
            path: row.path,
            filename: row.filename,
            folder: row.folder,
            relative_path: row.relative_path,
            snippet: row.snippet,
            blake3_hash: row.blake3_hash,
        })
        .collect()
}

pub fn search_pdfs(db_path: &str, query: &str, limit: usize) -> PdfSearchReport {
    let trimmed = query.trim().trim_matches('"').trim_matches('\'').trim();
    if trimmed.is_empty() {
        return PdfSearchReport {
            ok: false,
            query: String::new(),
            matches: Vec::new(),
            error: Some("empty PDF query".to_string()),
        };
    }

    let terms = search_terms(trimmed);
    if terms.is_empty() {
        return PdfSearchReport {
            ok: true,
            query: trimmed.to_string(),
            matches: Vec::new(),
            error: None,
        };
    }

    let conn = match open_db(db_path) {
        Ok(conn) => conn,
        Err(error) => {
            return PdfSearchReport {
                ok: false,
                query: trimmed.to_string(),
                matches: Vec::new(),
                error: Some(error),
            }
        }
    };

    let max_results = limit.max(1);
    let mut matches = Vec::new();
    for op in ["AND", "OR"] {
        let expression = fts_match_expression(&terms, op);
        match run_search(&conn, &expression) {
            Ok(rows) => {
                let deduped = deduplicate_matches(rows, max_results);
                if !deduped.is_empty() {
                    matches = deduped;
                    break;
                }
            }
            Err(error) => {
                return PdfSearchReport {
                    ok: false,
                    query: trimmed.to_string(),
                    matches: Vec::new(),
                    error: Some(error),
                }
            }
        }
    }

    PdfSearchReport {
        ok: true,
        query: trimmed.to_string(),
        matches,
        error: None,
    }
}

pub fn open_pdf(db_path: &str, query: &str) -> PdfOpenReport {
    let search = search_pdfs(db_path, query, 1);
    if !search.ok {
        return PdfOpenReport {
            ok: false,
            found: false,
            path: None,
            filename: None,
            folder: None,
            relative_path: None,
            snippet: None,
            error: search.error,
        };
    }
    if let Some(first) = search.matches.into_iter().next() {
        PdfOpenReport {
            ok: true,
            found: true,
            path: Some(first.path),
            filename: Some(first.filename),
            folder: Some(first.folder),
            relative_path: Some(first.relative_path),
            snippet: Some(first.snippet),
            error: None,
        }
    } else {
        PdfOpenReport {
            ok: true,
            found: false,
            path: None,
            filename: None,
            folder: None,
            relative_path: None,
            snippet: None,
            error: None,
        }
    }
}

fn search_terms(query: &str) -> Vec<String> {
    let raw_terms: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(|token| token.to_lowercase())
        .collect();

    let filtered: Vec<String> = raw_terms
        .iter()
        .filter(|token| !QUERY_STOP_WORDS.contains(&token.as_str()))
        .cloned()
        .collect();

    let terms = if filtered.is_empty() {
        raw_terms
    } else {
        filtered
    };

    let mut seen = Vec::new();
    for term in terms {
        if !seen.iter().any(|existing: &String| existing == &term) {
            seen.push(term);
        }
    }
    seen
}

fn fts_match_expression(terms: &[String], operator: &str) -> String {
    terms
        .iter()
        .map(|term| format!("\"{}\"*", term.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(&format!(" {operator} "))
}

fn run_search(conn: &Connection, match_expression: &str) -> Result<Vec<SearchRow>, String> {
    // BM25 weights: filename (3.0) over content_text (1.0); unindexed columns are 0.0.
    let mut statement = conn
        .prepare(
            "SELECT
                 f.path,
                 f.filename,
                 f.folder,
                 p.relative_path,
                 p.blake3_hash,
                 snippet(pdf_fts, 1, '', '', '…', 14),
                 snippet(pdf_fts, 0, '', '', '…', 10),
                 bm25(pdf_fts, 3.0, 1.0, 0.0, 0.0) AS rank
             FROM pdf_fts AS f
             INNER JOIN pdf_files AS p ON p.path = f.path
             WHERE pdf_fts MATCH ?1
             ORDER BY rank ASC
             LIMIT 40",
        )
        .map_err(|e| format!("cannot prepare PDF query: {e}"))?;
    let rows = statement
        .query_map(params![match_expression], |row| {
            let content_snippet: String = row.get(5)?;
            let name_snippet: String = row.get(6)?;
            let snippet = if content_snippet.trim().is_empty() {
                name_snippet
            } else {
                content_snippet
            };
            Ok(SearchRow {
                path: row.get(0)?,
                filename: row.get(1)?,
                folder: row.get(2)?,
                relative_path: row.get(3)?,
                blake3_hash: row.get(4)?,
                snippet,
                rank: row.get(7)?,
            })
        })
        .map_err(|e| format!("PDF query failed: {e}"))?;

    let mut results = Vec::new();
    for row in rows {
        if let Ok(value) = row {
            results.push(value);
        }
    }
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "maddy_pdf_{label}_{}_{}",
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn build_pdf(content_stream: &str) -> Vec<u8> {
        let objects = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".to_string(),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
            format!("<< /Length {} >>\nstream\n{}\nendstream", content_stream.len(), content_stream),
        ];
        let mut pdf = String::from("%PDF-1.4\n");
        let mut offsets = Vec::new();
        for (index, body) in objects.iter().enumerate() {
            offsets.push(pdf.len());
            pdf.push_str(&format!("{} 0 obj\n{}\nendobj\n", index + 1, body));
        }
        let xref_offset = pdf.len();
        pdf.push_str(&format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1));
        for offset in &offsets {
            pdf.push_str(&format!("{:010} 00000 n \n", offset));
        }
        pdf.push_str(&format!(
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
            objects.len() + 1,
            xref_offset
        ));
        pdf.into_bytes()
    }

    fn write_bytes(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("mkdir");
        }
        fs::write(path, bytes).expect("write pdf");
    }

    #[test]
    fn incremental_content_index_deduplicates_and_returns_snippet() {
        let temp = TempDir::new("content");
        let root = temp.path().join("storage");
        let db_path = temp.path().join("files/pdf_index.db");
        let db = db_path.to_str().unwrap();

        let cert_bytes = build_pdf("BT /F1 12 Tf 72 720 Td (Certificate of Completion Google Analytics) Tj ET");
        let other_bytes = build_pdf("BT /F1 12 Tf 72 720 Td (Monthly Electricity Bill) Tj ET");
        let scanned_bytes = build_pdf("");

        // Duplicate certificate in Documents and Download (should dedupe to Documents).
        write_bytes(&root.join("Documents/analytics_cert.pdf"), &cert_bytes);
        write_bytes(&root.join("Download/analytics_cert (1).pdf"), &cert_bytes);
        write_bytes(&root.join("Download/bill.pdf"), &other_bytes);
        write_bytes(&root.join("Download/scanned.pdf"), &scanned_bytes);
        // Blocked Android/data PDF must never be indexed.
        write_bytes(&root.join("Android/data/com.foo/secret.pdf"), &cert_bytes);

        let first = index_pdfs(&root, db);
        assert!(first.ok, "error: {:?}", first.error);
        assert_eq!(first.indexed, 4);
        assert_eq!(first.skipped, 0);
        assert_eq!(first.needs_ocr, 1);

        // Second run skips all unchanged files.
        let second = index_pdfs(&root, db);
        assert!(second.ok);
        assert_eq!(second.indexed, 0);
        assert_eq!(second.skipped, 4);

        // Content search matches inside PDF body and deduplicates to Documents copy.
        let search = search_pdfs(db, "Google Analytics", 5);
        assert!(search.ok, "error: {:?}", search.error);
        assert_eq!(search.matches.len(), 1);
        let hit = &search.matches[0];
        assert_eq!(hit.relative_path, "Documents/analytics_cert.pdf");
        assert!(
            hit.snippet.contains("Google Analytics"),
            "missing snippet: {:?}",
            hit.snippet
        );

        // OCR workflow: list scanned PDF, upsert OCR text, then search finds it.
        let pending = list_pdfs_needing_ocr(db, 20);
        assert_eq!(pending.len(), 1);
        assert!(pending[0].ends_with("scanned.pdf"));

        upsert_pdf_ocr_text(db, &pending[0], "AWS Certified Cloud Practitioner")
            .expect("upsert OCR");
        assert!(list_pdfs_needing_ocr(db, 20).is_empty());

        let ocr_hit = search_pdfs(db, "Cloud Practitioner", 5);
        assert!(ocr_hit.ok);
        assert_eq!(ocr_hit.matches.len(), 1);
        assert_eq!(ocr_hit.matches[0].filename, "scanned.pdf");
        assert!(ocr_hit.matches[0].snippet.contains("Cloud Practitioner"));
    }

    #[test]
    fn or_fallback_handles_voice_typos_and_stats_counts_ocr() {
        let temp = TempDir::new("typo");
        let root = temp.path().join("storage");
        let db_path = temp.path().join("files/pdf_index.db");
        let db = db_path.to_str().unwrap();

        let java_cert = build_pdf(
            "BT /F1 12 Tf 72 720 Td (Java Completion Certificate Honors) Tj ET",
        );
        let bill = build_pdf("BT /F1 12 Tf 72 720 Td (Monthly Water Utility Bill Receipt) Tj ET");
        let scanned = build_pdf("");

        write_bytes(&root.join("Documents/java_cert.pdf"), &java_cert);
        write_bytes(&root.join("Download/water_bill.pdf"), &bill);
        write_bytes(&root.join("Download/scan_id.pdf"), &scanned);

        assert!(index_pdfs(&root, db).ok);

        // Voice typo: "compilation" instead of "completion" still surfaces Java cert #1 via OR fallback.
        let hit = search_pdfs(db, "give me Java compilation certificate", 5);
        assert!(hit.ok, "error: {:?}", hit.error);
        assert!(!hit.matches.is_empty(), "expected OR fallback hit");
        assert_eq!(hit.matches[0].filename, "java_cert.pdf");

        let stats = pdf_index_stats(db);
        assert!(stats.ok);
        assert_eq!(stats.total, 3);
        assert_eq!(stats.ocr_pending, 1);
    }

    #[test]
    fn ignores_pdfs_deleted_after_indexing() {
        let temp = TempDir::new("stale");
        let root = temp.path().join("storage");
        let db_path = temp.path().join("pdf_index.db");
        let pdf = root.join("Documents/gone.pdf");
        write_bytes(&pdf, &build_pdf("BT /F1 12 Tf 72 720 Td (Gone File) Tj ET"));

        assert!(index_pdfs(&root, db_path.to_str().unwrap()).ok);
        fs::remove_file(&pdf).expect("remove pdf");

        let result = open_pdf(db_path.to_str().unwrap(), "gone");
        assert!(result.ok);
        assert!(!result.found);
    }

    #[test]
    fn reads_pdf_text_cleans_whitespace_and_truncates() {
        let temp = TempDir::new("read");
        let path = temp.path().join("doc.pdf");
        let stream = "BT /F1 12 Tf 72 720 Td (Hello   Maddy   PDF) Tj ET";
        write_bytes(&path, &build_pdf(stream));

        let text = read_pdf_text(path.to_str().unwrap(), DEFAULT_PDF_MAX_CHARS);
        assert!(text.contains("Hello Maddy PDF"), "got: {text:?}");
        assert!(!text.contains("  "), "whitespace not cleaned: {text:?}");

        let short = read_pdf_text(path.to_str().unwrap(), 8);
        assert!(short.chars().count() <= 8);
        assert_eq!(short, "Hello Ma");
    }

    #[test]
    fn empty_pdf_returns_scanned_marker_and_missing_reports_error() {
        let temp = TempDir::new("scanned");
        let empty_path = temp.path().join("empty.pdf");
        write_bytes(&empty_path, &build_pdf(""));
        let marker = read_pdf_text(empty_path.to_str().unwrap(), DEFAULT_PDF_MAX_CHARS);
        assert_eq!(marker, SCANNED_OR_EMPTY_PDF);

        let missing = read_pdf_text(temp.path().join("nope.pdf").to_str().unwrap(), 100);
        assert!(missing.starts_with(PDF_READ_ERROR_PREFIX), "got: {missing}");
    }
}
