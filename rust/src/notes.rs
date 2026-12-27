//! Offline notes store backed by SQLite FTS5 inside the existing `filesDir`
//! database (`pdf_index.db`).
//!
//! Tables use `CREATE TABLE IF NOT EXISTS` independently of `pdf.rs`'s
//! `pdf_meta` schema versioning so PDF index rebuilds never delete user notes.

use rusqlite::{params, Connection};
use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const NOTE_STOP_WORDS: &[&str] = &[
    "find", "search", "show", "get", "my", "the", "a", "an", "about", "for", "of", "on", "in",
    "note", "notes", "please", "hey", "maddy",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct NoteEntry {
    pub id: i64,
    pub title: String,
    pub body: String,
    pub created_at: i64,
}

#[derive(Debug, Serialize)]
pub struct SaveNoteReport {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<NoteEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct NoteListReport {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    pub notes: Vec<NoteEntry>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub fn save_note_json(db_path: &str, title: &str, body: &str) -> String {
    serialize_or_error(&save_note(db_path, title, body))
}

pub fn search_notes_json(db_path: &str, query: &str, limit: usize) -> String {
    serialize_or_error(&search_notes(db_path, query, limit))
}

pub fn list_notes_json(db_path: &str, limit: usize) -> String {
    serialize_or_error(&list_notes(db_path, limit))
}

fn serialize_or_error<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value)
        .unwrap_or_else(|e| format!(r#"{{"ok":false,"error":"serialization failed: {e}"}}"#))
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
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
         CREATE TABLE IF NOT EXISTS notes (
             id INTEGER PRIMARY KEY AUTOINCREMENT,
             title TEXT NOT NULL,
             body TEXT NOT NULL,
             created_at INTEGER NOT NULL
         );
         CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
             title,
             body,
             note_id UNINDEXED,
             tokenize = 'porter unicode61 remove_diacritics 2'
         );",
    )
    .map_err(|e| format!("cannot prepare notes schema: {e}"))?;
    Ok(conn)
}

fn derive_title(title: &str, body: &str) -> String {
    let clean_title = title.trim();
    if !clean_title.is_empty() {
        return clean_title.to_string();
    }
    let words: Vec<&str> = body.split_whitespace().take(6).collect();
    if words.is_empty() {
        "Note".to_string()
    } else {
        let mut derived = words.join(" ");
        if body.split_whitespace().count() > 6 {
            derived.push('…');
        }
        derived
    }
}

pub fn save_note(db_path: &str, title: &str, body: &str) -> SaveNoteReport {
    let clean_body = body.trim();
    let clean_title = derive_title(title, clean_body);
    if clean_body.is_empty() && title.trim().is_empty() {
        return SaveNoteReport {
            ok: false,
            note: None,
            error: Some("note content is empty".to_string()),
        };
    }

    let final_body = if clean_body.is_empty() {
        clean_title.clone()
    } else {
        clean_body.to_string()
    };

    let conn = match open_db(db_path) {
        Ok(c) => c,
        Err(error) => {
            return SaveNoteReport {
                ok: false,
                note: None,
                error: Some(error),
            }
        }
    };

    let created_at = now_secs();
    if let Err(err) = conn.execute(
        "INSERT INTO notes (title, body, created_at) VALUES (?1, ?2, ?3)",
        params![clean_title, final_body, created_at],
    ) {
        return SaveNoteReport {
            ok: false,
            note: None,
            error: Some(format!("cannot save note: {err}")),
        };
    }
    let id = conn.last_insert_rowid();

    if let Err(err) = conn.execute(
        "INSERT INTO notes_fts (title, body, note_id) VALUES (?1, ?2, ?3)",
        params![clean_title, final_body, id.to_string()],
    ) {
        return SaveNoteReport {
            ok: false,
            note: None,
            error: Some(format!("cannot index note: {err}")),
        };
    }

    SaveNoteReport {
        ok: true,
        note: Some(NoteEntry {
            id,
            title: clean_title,
            body: final_body,
            created_at,
        }),
        error: None,
    }
}

fn search_terms(query: &str) -> Vec<String> {
    let raw: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(|token| token.to_lowercase())
        .collect();
    let filtered: Vec<String> = raw
        .iter()
        .filter(|token| !NOTE_STOP_WORDS.contains(&token.as_str()))
        .cloned()
        .collect();
    let chosen = if filtered.is_empty() { raw } else { filtered };

    let mut seen = Vec::new();
    for term in chosen {
        if !seen.iter().any(|existing: &String| existing == &term) {
            seen.push(term);
        }
    }
    seen
}

fn fts_match_expression(terms: &[String], operator: &str) -> String {
    let joined_op = format!(" {operator} ");
    terms
        .iter()
        .map(|term| format!("\"{term}\"*"))
        .collect::<Vec<_>>()
        .join(&joined_op)
}

fn run_note_search(conn: &Connection, expr: &str, limit: usize) -> Result<Vec<NoteEntry>, String> {
    let mut stmt = conn
        .prepare(
            "SELECT n.id, n.title, n.body, n.created_at
             FROM notes_fts AS f
             INNER JOIN notes AS n ON CAST(f.note_id AS INTEGER) = n.id
             WHERE notes_fts MATCH ?1
             ORDER BY bm25(notes_fts, 3.0, 1.0, 0.0) ASC, n.created_at DESC
             LIMIT ?2",
        )
        .map_err(|e| format!("cannot prepare notes search: {e}"))?;

    let rows = stmt
        .query_map(params![expr, limit as i64], |row| {
            Ok(NoteEntry {
                id: row.get(0)?,
                title: row.get(1)?,
                body: row.get(2)?,
                created_at: row.get(3)?,
            })
        })
        .map_err(|e| format!("cannot run notes search: {e}"))?;

    let mut results = Vec::new();
    for row in rows {
        results.push(row.map_err(|e| format!("cannot read note row: {e}"))?);
    }
    Ok(results)
}

pub fn search_notes(db_path: &str, query: &str, limit: usize) -> NoteListReport {
    let trimmed = query.trim().trim_matches('"').trim_matches('\'').trim();
    if trimmed.is_empty() {
        return list_notes(db_path, limit);
    }

    let terms = search_terms(trimmed);
    if terms.is_empty() {
        return list_notes(db_path, limit);
    }

    let conn = match open_db(db_path) {
        Ok(c) => c,
        Err(error) => {
            return NoteListReport {
                ok: false,
                query: Some(trimmed.to_string()),
                notes: Vec::new(),
                error: Some(error),
            }
        }
    };

    let cap = limit.clamp(1, 50);
    for op in ["AND", "OR"] {
        let expr = fts_match_expression(&terms, op);
        match run_note_search(&conn, &expr, cap) {
            Ok(notes) => {
                if !notes.is_empty() {
                    return NoteListReport {
                        ok: true,
                        query: Some(trimmed.to_string()),
                        notes,
                        error: None,
                    };
                }
            }
            Err(error) => {
                return NoteListReport {
                    ok: false,
                    query: Some(trimmed.to_string()),
                    notes: Vec::new(),
                    error: Some(error),
                }
            }
        }
    }

    NoteListReport {
        ok: true,
        query: Some(trimmed.to_string()),
        notes: Vec::new(),
        error: None,
    }
}

pub fn list_notes(db_path: &str, limit: usize) -> NoteListReport {
    let conn = match open_db(db_path) {
        Ok(c) => c,
        Err(error) => {
            return NoteListReport {
                ok: false,
                query: None,
                notes: Vec::new(),
                error: Some(error),
            }
        }
    };

    let cap = limit.clamp(1, 50) as i64;
    let mut stmt = match conn.prepare(
        "SELECT id, title, body, created_at
         FROM notes
         ORDER BY created_at DESC, id DESC
         LIMIT ?1",
    ) {
        Ok(s) => s,
        Err(err) => {
            return NoteListReport {
                ok: false,
                query: None,
                notes: Vec::new(),
                error: Some(format!("cannot prepare note list: {err}")),
            }
        }
    };

    let notes = stmt
        .query_map(params![cap], |row| {
            Ok(NoteEntry {
                id: row.get(0)?,
                title: row.get(1)?,
                body: row.get(2)?,
                created_at: row.get(3)?,
            })
        })
        .map(|iter| iter.filter_map(Result::ok).collect::<Vec<_>>())
        .unwrap_or_default();

    NoteListReport {
        ok: true,
        query: None,
        notes,
        error: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn temp_db(label: &str) -> (PathBuf, PathBuf) {
        let id = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "maddy_notes_{label}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("temp dir");
        let db = dir.join("pdf_index.db");
        (dir, db)
    }

    #[test]
    fn saves_lists_and_searches_notes_with_or_fallback() {
        let (dir, db_path) = temp_db("crud");
        let db = db_path.to_str().unwrap();

        let first = save_note(db, "", "Buy milk eggs and sourdough bread tomorrow morning");
        assert!(first.ok, "err: {:?}", first.error);
        let note = first.note.expect("saved note");
        assert!(note.title.contains("Buy milk eggs"));

        let second = save_note(db, "Wifi Password", "Office guest network key is sunrise42");
        assert!(second.ok);

        let listed = list_notes(db, 10);
        assert!(listed.ok);
        assert_eq!(listed.notes.len(), 2);

        // Exact match ranks the matching note first.
        let exact = search_notes(db, "find my note about wifi password", 10);
        assert!(exact.ok);
        assert_eq!(exact.notes[0].title, "Wifi Password");

        // OR fallback handles a voice typo ("sourdo" -> "sourdough" still matches "bread").
        let typo = search_notes(db, "milk sourdoxx", 10);
        assert!(typo.ok);
        assert!(!typo.notes.is_empty());
        assert!(typo.notes[0].body.contains("sourdough"));

        // Coexists cleanly with PDF DB initialization/migration.
        let _ = crate::pdf::pdf_index_stats(db);
        let after_pdf = list_notes(db, 10);
        assert!(after_pdf.ok);
        assert_eq!(after_pdf.notes.len(), 2);

        let _ = fs::remove_dir_all(dir);
    }
}
