//! "Bring Me This PDF" index backed by a local SQLite FTS5 table.
//!
//! `index_pdfs` scans `/storage/emulated/0/` for `.pdf` files and stores
//! filename, parent folder, and full path in `<filesDir>/pdf_index.db`.
//! `open_pdf` tokenizes the spoken query into safe FTS5 prefix terms and
//! returns the best-ranked PDF that still exists on disk.

use crate::file_tools::STORAGE_ROOT;
use rusqlite::{params, Connection};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Maximum characters returned by `read_pdf_text` so extracted text fits
/// comfortably inside the 2B model's 2048-token context window.
pub const DEFAULT_PDF_MAX_CHARS: usize = 6000;

/// Marker returned for image-only / scanned PDFs with no extractable text.
pub const SCANNED_OR_EMPTY_PDF: &str = "SCANNED_OR_EMPTY_PDF";

/// Prefix for errors returned by `read_pdf_text`.
pub const PDF_READ_ERROR_PREFIX: &str = "PDF_READ_ERROR:";

#[derive(Debug, Serialize)]
pub struct PdfIndexReport {
    pub ok: bool,
    pub indexed: usize,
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
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PdfMatch {
    pub path: String,
    pub filename: String,
    pub folder: String,
}

#[derive(Debug, Serialize)]
pub struct PdfSearchReport {
    pub ok: bool,
    pub query: String,
    pub matches: Vec<PdfMatch>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// JNI bridge entrypoint: indexes PDFs under the phone's shared storage.
pub fn index_pdfs_json(db_path: &str) -> String {
    let report = index_pdfs(Path::new(STORAGE_ROOT), db_path);
    serialize_or_error(&report)
}

/// JNI bridge entrypoint: returns the best PDF match for a spoken query.
pub fn open_pdf_json(db_path: &str, query: &str) -> String {
    let report = open_pdf(db_path, query);
    serialize_or_error(&report)
}

/// JNI bridge entrypoint: returns up to 10 ranked PDF matches for the 2B agent.
pub fn search_pdfs_json(db_path: &str, query: &str) -> String {
    let report = search_pdfs(db_path, query, 10);
    serialize_or_error(&report)
}

/// JNI bridge entrypoint: extracts clean plain text from a PDF path.
pub fn read_pdf_text_jni(path: &str) -> String {
    read_pdf_text(path, DEFAULT_PDF_MAX_CHARS)
}

/// Extracts plain text from a PDF, collapses excessive whitespace, and safely
/// truncates to at most `max_chars` characters (never splitting a UTF-8 char).
/// Returns `SCANNED_OR_EMPTY_PDF` when no text can be extracted.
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
         );
         CREATE VIRTUAL TABLE IF NOT EXISTS pdf_fts USING fts5(
             filename,
             folder,
             path UNINDEXED,
             tokenize = 'unicode61 remove_diacritics 2'
         );",
    )
    .map_err(|e| format!("cannot prepare PDF index schema: {e}"))?;
    Ok(conn)
}

pub fn index_pdfs(root: &Path, db_path: &str) -> PdfIndexReport {
    if !root.is_dir() {
        return PdfIndexReport {
            ok: false,
            indexed: 0,
            db_path: db_path.to_string(),
            error: Some(format!("storage root not found: {}", root.display())),
        };
    }
    if let Err(error) = fs::read_dir(root) {
        return PdfIndexReport {
            ok: false,
            indexed: 0,
            db_path: db_path.to_string(),
            error: Some(format!("cannot read storage root: {error}")),
        };
    }

    let mut pdfs = Vec::new();
    collect_pdfs(root, &mut pdfs);
    pdfs.sort();

    match write_index(db_path, root, &pdfs) {
        Ok(()) => PdfIndexReport {
            ok: true,
            indexed: pdfs.len(),
            db_path: db_path.to_string(),
            error: None,
        },
        Err(error) => PdfIndexReport {
            ok: false,
            indexed: 0,
            db_path: db_path.to_string(),
            error: Some(error),
        },
    }
}

fn write_index(
    db_path: &str,
    root: &Path,
    pdfs: &[(String, String, String)],
) -> Result<(), String> {
    let mut conn = open_db(db_path)?;
    let transaction = conn
        .transaction()
        .map_err(|e| format!("cannot start index transaction: {e}"))?;
    transaction
        .execute("DELETE FROM pdf_fts", [])
        .map_err(|e| format!("cannot clear PDF index: {e}"))?;

    {
        let mut insert = transaction
            .prepare("INSERT INTO pdf_fts(filename, folder, path) VALUES (?1, ?2, ?3)")
            .map_err(|e| format!("cannot prepare PDF insert: {e}"))?;
        for (filename, folder, full_path) in pdfs {
            insert
                .execute(params![filename, folder, full_path])
                .map_err(|e| format!("cannot insert PDF index row: {e}"))?;
        }
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let root_label = root.to_string_lossy().into_owned();
    for (key, value) in [
        ("root", root_label),
        ("indexed_at", now.to_string()),
        ("count", pdfs.len().to_string()),
    ] {
        transaction
            .execute(
                "INSERT INTO pdf_meta(key, value) VALUES (?1, ?2)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![key, value],
            )
            .map_err(|e| format!("cannot update PDF index metadata: {e}"))?;
    }

    transaction
        .commit()
        .map_err(|e| format!("cannot commit PDF index: {e}"))
}

fn collect_pdfs(dir: &Path, out: &mut Vec<(String, String, String)>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else { continue };
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            collect_pdfs(&path, out);
        } else if file_type.is_file() {
            let is_pdf = path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("pdf"))
                .unwrap_or(false);
            if !is_pdf {
                continue;
            }
            let filename = path
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default();
            let folder = path
                .parent()
                .map(|parent| parent.to_string_lossy().into_owned())
                .unwrap_or_default();
            let full_path = path.to_string_lossy().into_owned();
            out.push((filename, folder, full_path));
        }
    }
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
                for (filename, folder, path) in rows {
                    if !Path::new(&path).is_file() {
                        continue;
                    }
                    if matches.iter().any(|m: &PdfMatch| m.path == path) {
                        continue;
                    }
                    matches.push(PdfMatch {
                        path,
                        filename,
                        folder,
                    });
                    if matches.len() >= max_results {
                        break;
                    }
                }
                if !matches.is_empty() {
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
    let trimmed = query.trim().trim_matches('"').trim_matches('\'').trim();
    if trimmed.is_empty() {
        return PdfOpenReport {
            ok: false,
            found: false,
            path: None,
            filename: None,
            folder: None,
            error: Some("empty PDF query".to_string()),
        };
    }

    let terms = search_terms(trimmed);
    if terms.is_empty() {
        return PdfOpenReport {
            ok: true,
            found: false,
            path: None,
            filename: None,
            folder: None,
            error: None,
        };
    }

    let conn = match open_db(db_path) {
        Ok(conn) => conn,
        Err(error) => {
            return PdfOpenReport {
                ok: false,
                found: false,
                path: None,
                filename: None,
                folder: None,
                error: Some(error),
            }
        }
    };

    // Prefer matches containing every term; fall back to any term so natural
    // spoken phrases still resolve when one word was misheard.
    let mut candidates = Vec::new();
    for op in ["AND", "OR"] {
        let expression = fts_match_expression(&terms, op);
        match run_search(&conn, &expression) {
            Ok(rows) => {
                candidates = rows;
                if candidates
                    .iter()
                    .any(|(_, _, full_path)| Path::new(full_path).is_file())
                {
                    break;
                }
            }
            Err(error) => {
                return PdfOpenReport {
                    ok: false,
                    found: false,
                    path: None,
                    filename: None,
                    folder: None,
                    error: Some(error),
                }
            }
        }
    }

    if let Some((filename, folder, path)) = candidates
        .into_iter()
        .find(|(_, _, full_path)| Path::new(full_path).is_file())
    {
        return PdfOpenReport {
            ok: true,
            found: true,
            path: Some(path),
            filename: Some(filename),
            folder: Some(folder),
            error: None,
        };
    }

    PdfOpenReport {
        ok: true,
        found: false,
        path: None,
        filename: None,
        folder: None,
        error: None,
    }
}

fn search_terms(query: &str) -> Vec<String> {
    let mut terms: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(str::to_string)
        .collect();
    if terms.len() > 1 {
        let without_extension: Vec<String> = terms
            .iter()
            .filter(|token| !token.eq_ignore_ascii_case("pdf"))
            .cloned()
            .collect();
        if !without_extension.is_empty() {
            terms = without_extension;
        }
    }

    let mut seen = Vec::new();
    for term in terms {
        let key = term.to_lowercase();
        if !seen.iter().any(|existing: &String| existing == &key) {
            seen.push(key);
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

fn run_search(
    conn: &Connection,
    match_expression: &str,
) -> Result<Vec<(String, String, String)>, String> {
    let mut statement = conn
        .prepare(
            "SELECT filename, folder, path
             FROM pdf_fts
             WHERE pdf_fts MATCH ?1
             ORDER BY bm25(pdf_fts, 8.0, 2.0, 0.0)
             LIMIT 25",
        )
        .map_err(|e| format!("cannot prepare PDF query: {e}"))?;
    let rows = statement
        .query_map(params![match_expression], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
            ))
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
    use std::path::PathBuf;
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

    fn write(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("mkdir");
        }
        fs::write(path, b"%PDF-1.4").expect("write pdf");
    }

    #[test]
    fn indexes_pdfs_and_finds_best_match() {
        let temp = TempDir::new("index");
        let root = temp.path().join("storage");
        let db_path = temp.path().join("files/pdf_index.db");

        write(&root.join("Documents/Tax Invoice March.pdf"));
        write(&root.join("Documents/Tax Invoice April.pdf"));
        write(&root.join("Download/Boarding Pass.pdf"));
        write(&root.join("Download/not-a-pdf.txt"));

        let report = index_pdfs(&root, db_path.to_str().unwrap());
        assert!(report.ok, "error: {:?}", report.error);
        assert_eq!(report.indexed, 3);
        assert!(db_path.is_file());

        // Filename terms win over folder terms via bm25 weighting.
        let march = open_pdf(db_path.to_str().unwrap(), "tax invoice march");
        assert!(march.ok && march.found, "error: {:?}", march.error);
        let expected = root
            .join("Documents")
            .join("Tax Invoice March.pdf")
            .to_string_lossy()
            .into_owned();
        assert_eq!(march.path.as_deref(), Some(expected.as_str()));
        assert_eq!(march.filename.as_deref(), Some("Tax Invoice March.pdf"));

        // Parent folder path is indexed too.
        let download = open_pdf(db_path.to_str().unwrap(), "download boarding");
        assert!(download.ok && download.found);
        assert_eq!(download.filename.as_deref(), Some("Boarding Pass.pdf"));

        // Prefix match and quoted/FTS-special punctuation are handled safely.
        let prefix = open_pdf(db_path.to_str().unwrap(), "board\"pass");
        assert!(prefix.ok && prefix.found);
        assert_eq!(prefix.filename.as_deref(), Some("Boarding Pass.pdf"));

        // No match returns ok=true, found=false.
        let missing = open_pdf(db_path.to_str().unwrap(), "insurance");
        assert!(missing.ok);
        assert!(!missing.found);
        assert!(missing.path.is_none());
    }

    #[test]
    fn ignores_pdfs_deleted_after_indexing() {
        let temp = TempDir::new("stale");
        let root = temp.path().join("storage");
        let db_path = temp.path().join("pdf_index.db");
        let pdf = root.join("Docs/gone.pdf");
        write(&pdf);

        assert!(index_pdfs(&root, db_path.to_str().unwrap()).ok);
        fs::remove_file(&pdf).expect("remove pdf");

        let result = open_pdf(db_path.to_str().unwrap(), "gone");
        assert!(result.ok);
        assert!(!result.found);
    }

    #[test]
    fn search_pdfs_returns_multiple_ranked_existing_matches() {
        let temp = TempDir::new("search");
        let root = temp.path().join("storage");
        let db_path = temp.path().join("pdf_index.db");

        write(&root.join("Documents/Tax Invoice March.pdf"));
        write(&root.join("Documents/Tax Invoice April.pdf"));
        let deleted = root.join("Documents/Tax Invoice Deleted.pdf");
        write(&deleted);
        write(&root.join("Download/Boarding Pass.pdf"));

        assert!(index_pdfs(&root, db_path.to_str().unwrap()).ok);
        fs::remove_file(&deleted).expect("remove deleted pdf");

        let report = search_pdfs(db_path.to_str().unwrap(), "tax invoice", 5);
        assert!(report.ok, "error: {:?}", report.error);
        assert_eq!(report.matches.len(), 2);
        assert!(report
            .matches
            .iter()
            .all(|m| m.filename.starts_with("Tax Invoice")));
    }

    #[test]
    fn empty_query_is_rejected() {
        let temp = TempDir::new("empty");
        let db_path = temp.path().join("pdf_index.db");
        let result = open_pdf(db_path.to_str().unwrap(), "   ");
        assert!(!result.ok);
        assert!(!result.found);
        assert!(result.error.is_some());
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

    #[test]
    fn reads_pdf_text_cleans_whitespace_and_truncates() {
        let temp = TempDir::new("read");
        let path = temp.path().join("doc.pdf");
        let stream = "BT /F1 12 Tf 72 720 Td (Hello   Maddy   PDF) Tj ET";
        fs::write(&path, build_pdf(stream)).expect("write pdf");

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
        fs::write(&empty_path, build_pdf("")).expect("write empty pdf");
        let marker = read_pdf_text(empty_path.to_str().unwrap(), DEFAULT_PDF_MAX_CHARS);
        assert_eq!(marker, SCANNED_OR_EMPTY_PDF);

        let missing = read_pdf_text(temp.path().join("nope.pdf").to_str().unwrap(), 100);
        assert!(missing.starts_with(PDF_READ_ERROR_PREFIX), "got: {missing}");
    }
}
