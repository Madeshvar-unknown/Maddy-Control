//! Bounded, non-destructive file tools used by NeedleRouter:
//! - `find_duplicates`: strict user-files-only staged scan (size -> 4 KB pre-hash -> blake3).
//! - `organize_files`: moves loose top-level files into five type buckets.
//!
//! Duplicate deletion is intentionally NOT implemented here: Rust only reports
//! grouped paths (with index `0` sorted as the protected original), and Kotlin
//! asks the user which copies to delete.

use blake3::Hasher;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

pub const STORAGE_ROOT: &str = "/storage/emulated/0";
const PREHASH_BYTES: usize = 4096;
const HASH_BUFFER_BYTES: usize = 64 * 1024;
/// Ignore 0-byte stubs and tiny app/thumbnail files smaller than 50 KB.
pub const MIN_DUPLICATE_BYTES: u64 = 51_200;

/// Personal user directories scanned when no specific folder (or "all") is requested.
pub(crate) const ALLOWED_USER_DIRS: &[&str] = &[
    "Download",
    "Documents",
    "DCIM/Camera",
    "Pictures",
    "Movies",
    "Music",
    "Recordings",
    "Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Images",
    "Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Video",
    "Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Documents",
];

const WHATSAPP_MEDIA_DIRS: &[&str] = &[
    "Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Images",
    "Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Video",
    "Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Documents",
];

/// Android system directories that must never be descended into.
const BLOCKED_SYSTEM_PREFIXES: &[&str] = &[
    "android/data",
    "android/obb",
    "android/obj",
    "android/sandbox",
];

/// Non-user / app-internal extensions skipped by `find_duplicates`.
const BLOCKED_EXTENSIONS: &[&str] = &[
    "nomedia", "db", "db-wal", "db-shm", "log", "tmp", "dat", "exo", "ini", "cfg", "bak", "obb",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DuplicateGroup {
    pub hash: String,
    pub size: u64,
    pub paths: Vec<String>,
    /// Paths relative to storage root (e.g. `Documents/cert.pdf`), matching `paths` order.
    pub relative_paths: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct DuplicateReport {
    pub ok: bool,
    pub folder: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub scanned: usize,
    pub groups: Vec<DuplicateGroup>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct MovedFile {
    pub from: String,
    pub to: String,
    pub bucket: String,
}

#[derive(Debug, Serialize)]
pub struct OrganizeReport {
    pub ok: bool,
    pub folder: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub moved: usize,
    pub skipped: usize,
    pub counts: BTreeMap<String, usize>,
    pub moved_files: Vec<MovedFile>,
}

/// JNI bridge entrypoint: scans allowed user directories under `STORAGE_ROOT` for exact duplicates.
pub fn find_duplicates_json(folder: &str) -> String {
    let report = find_duplicates(Path::new(STORAGE_ROOT), folder);
    serialize_or_error(&report)
}

/// JNI bridge entrypoint: moves loose files in `STORAGE_ROOT/<folder>` into buckets.
pub fn organize_files_json(folder: &str) -> String {
    let report = organize_files(Path::new(STORAGE_ROOT), folder);
    serialize_or_error(&report)
}

fn serialize_or_error<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value)
        .unwrap_or_else(|_| r#"{"ok":false,"error":"Serialization failed."}"#.to_string())
}

/// Resolves a user-supplied folder name under [root], rejecting traversal.
///
/// Common spoken aliases (for example `Downloads` -> `Download`) are used only
/// as a fallback when the literal folder does not exist.
pub fn resolve_folder(root: &Path, folder: &str) -> Result<PathBuf, String> {
    let trimmed = folder.trim().trim_matches(|c| c == '/' || c == '\\');
    let effective = if trimmed.is_empty() { "Downloads" } else { trimmed };
    let rel = Path::new(effective);
    if rel.is_absolute() {
        return Err(format!("folder must be relative: {folder}"));
    }

    let mut clean = PathBuf::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            _ => return Err(format!("folder contains an invalid path component: {folder}")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err("folder name is empty".to_string());
    }

    let direct = root.join(&clean);
    if direct.exists() {
        return Ok(direct);
    }

    // Standard folder aliases are applied only when the literal path is absent,
    // so /storage/emulated/0/Downloads still wins when it genuinely exists.
    if clean.components().count() == 1 {
        if let Some(name) = clean.to_str() {
            if let Some(alias) = standard_alias(name) {
                let aliased = root.join(alias);
                if !alias.eq_ignore_ascii_case(name) && aliased.exists() {
                    return Ok(aliased);
                }
            }
        }
    }
    Ok(direct)
}

fn standard_alias(name: &str) -> Option<&'static str> {
    match name.to_ascii_lowercase().as_str() {
        "download" | "downloads" => Some("Download"),
        "document" | "documents" | "docs" => Some("Documents"),
        "picture" | "pictures" | "photos" => Some("Pictures"),
        "dcim" | "camera" => Some("DCIM"),
        "music" | "audio" => Some("Music"),
        "movie" | "movies" | "video" | "videos" => Some("Movies"),
        "recording" | "recordings" => Some("Recordings"),
        _ => None,
    }
}

/// Normalizes a path relative to [root] using forward slashes.
pub(crate) fn relative_posix(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .filter_map(|c| match c {
            Component::Normal(part) => Some(part.to_string_lossy().into_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("/")
}

fn is_whatsapp_media_rel(rel_lower: &str) -> bool {
    WHATSAPP_MEDIA_DIRS.iter().any(|allowed| {
        let a = allowed.to_ascii_lowercase();
        rel_lower == a || rel_lower.starts_with(&format!("{a}/"))
    })
}

fn is_whatsapp_media_ancestor(rel_lower: &str) -> bool {
    WHATSAPP_MEDIA_DIRS.iter().any(|allowed| {
        let a = allowed.to_ascii_lowercase();
        a.starts_with(&format!("{rel_lower}/"))
    })
}

/// Returns `true` when [rel] is a blocked system directory, hidden dot-folder,
/// or a `com.*` package directory outside the explicit WhatsApp Media paths.
pub(crate) fn is_blocked_dir(rel: &str) -> bool {
    let rel_lower = rel.to_ascii_lowercase();
    if rel_lower.is_empty() {
        return false;
    }

    if BLOCKED_SYSTEM_PREFIXES.iter().any(|prefix| {
        rel_lower == *prefix || rel_lower.starts_with(&format!("{prefix}/"))
    }) {
        return true;
    }

    // Never descend into WhatsApp Databases or Backups.
    if rel_lower.contains("/com.whatsapp/whatsapp/databases")
        || rel_lower.contains("/com.whatsapp/whatsapp/backups")
    {
        return true;
    }

    let parts: Vec<&str> = rel_lower.split('/').collect();
    if parts.iter().any(|part| part.starts_with('.')) {
        return true;
    }

    // Block any `com.*` package folder unless it is the allowed WhatsApp Media tree
    // or a direct ancestor leading down to it.
    if parts.iter().any(|part| part.starts_with("com.")) {
        if !is_whatsapp_media_rel(&rel_lower) && !is_whatsapp_media_ancestor(&rel_lower) {
            return true;
        }
    }

    false
}

fn is_allowed_user_dir_rel(rel: &str) -> bool {
    let rel_lower = rel.to_ascii_lowercase();
    if is_blocked_dir(rel) {
        return false;
    }
    ALLOWED_USER_DIRS.iter().any(|allowed| {
        let a = allowed.to_ascii_lowercase();
        rel_lower == a || rel_lower.starts_with(&format!("{a}/"))
    }) || rel_lower == "downloads"
        || rel_lower.starts_with("downloads/")
}

fn is_blocked_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(OsStr::to_str) else {
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    BLOCKED_EXTENSIONS.contains(&lower.as_str())
}

fn is_all_storage_request(folder: &str) -> bool {
    let trimmed = folder.trim().trim_matches(|c| c == '/' || c == '\\');
    matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "" | "all" | "storage" | "all storage" | "everything" | "."
    )
}

fn is_whatsapp_request(folder: &str) -> bool {
    matches!(
        folder.trim().to_ascii_lowercase().as_str(),
        "whatsapp" | "whatsapp media" | "wa"
    )
}

#[derive(Debug)]
struct CandidateFile {
    path: PathBuf,
    rel: String,
    size: u64,
    mtime: SystemTime,
}

/// Priority rank for keeping the original (lower is better).
pub(crate) fn folder_priority(rel: &str) -> u8 {
    let lower = rel.to_ascii_lowercase();
    if lower.starts_with("documents/") || lower.starts_with("dcim/camera/") {
        0
    } else if lower.starts_with("pictures/")
        || lower.starts_with("movies/")
        || lower.starts_with("music/")
        || lower.starts_with("recordings/")
    {
        1
    } else if lower.starts_with("download/") || lower.starts_with("downloads/") {
        2
    } else if lower.starts_with("android/media/com.whatsapp/") {
        3
    } else {
        4
    }
}

/// Returns `true` if the filename looks like a duplicate/copy/WhatsApp-renamed file.
fn has_copy_marker(path: &Path) -> bool {
    let stem = path
        .file_stem()
        .and_then(OsStr::to_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    if stem.contains("img-wa") || stem.contains("vid-wa") || stem.contains("doc-wa") {
        return true;
    }
    if stem.contains("copy") {
        return true;
    }
    // Match trailing or embedded `(1)`, `(2)`, etc.
    let bytes = stem.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            let mut j = i + 1;
            let start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > start && j < bytes.len() && bytes[j] == b')' {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Sorts duplicate candidates so index `0` is the protected original:
/// 1. Prefer `Documents` / `DCIM/Camera` over `Download` / `WhatsApp`.
/// 2. Prefer cleaner filenames without `(1)`, `(2)`, `copy`, or `IMG-WA`.
/// 3. Oldest `mtime`.
/// 4. Shortest relative path (then lexicographical tie-breaker).
fn sort_keep_original_first(candidates: &mut [CandidateFile]) {
    candidates.sort_by(|a, b| {
        folder_priority(&a.rel)
            .cmp(&folder_priority(&b.rel))
            .then_with(|| has_copy_marker(&a.path).cmp(&has_copy_marker(&b.path)))
            .then_with(|| a.mtime.cmp(&b.mtime))
            .then_with(|| a.rel.len().cmp(&b.rel.len()))
            .then_with(|| a.rel.cmp(&b.rel))
    });
}

/// Staged user-files-only duplicate scan for [root]:
/// size (>= 50 KB) -> 4 KB pre-hash -> full blake3.
pub fn find_duplicates(root: &Path, folder: &str) -> DuplicateReport {
    let (scan_roots, folder_label): (Vec<PathBuf>, String) = if is_all_storage_request(folder) {
        let existing: Vec<PathBuf> = ALLOWED_USER_DIRS
            .iter()
            .map(|rel| root.join(rel))
            .filter(|path| path.is_dir())
            .collect();
        (existing, "User files".to_string())
    } else if is_whatsapp_request(folder) {
        let existing: Vec<PathBuf> = WHATSAPP_MEDIA_DIRS
            .iter()
            .map(|rel| root.join(rel))
            .filter(|path| path.is_dir())
            .collect();
        (existing, "WhatsApp Media".to_string())
    } else {
        let target = match resolve_folder(root, folder) {
            Ok(path) => path,
            Err(error) => {
                return DuplicateReport {
                    ok: false,
                    folder: root.to_string_lossy().into_owned(),
                    error: Some(error),
                    scanned: 0,
                    groups: Vec::new(),
                }
            }
        };
        let rel = relative_posix(root, &target);
        if is_blocked_dir(&rel) || !is_allowed_user_dir_rel(&rel) {
            // Allow scanning DCIM as shorthand only for DCIM/Camera.
            if rel.eq_ignore_ascii_case("dcim") {
                let cam = target.join("Camera");
                let label = cam.to_string_lossy().into_owned();
                let roots = if cam.is_dir() { vec![cam] } else { Vec::new() };
                (roots, label)
            } else {
                return DuplicateReport {
                    ok: false,
                    folder: target.to_string_lossy().into_owned(),
                    error: Some(format!(
                        "folder is blocked or outside user directories: {rel}"
                    )),
                    scanned: 0,
                    groups: Vec::new(),
                };
            }
        } else {
            let label = target.to_string_lossy().into_owned();
            if !target.is_dir() {
                return DuplicateReport {
                    ok: false,
                    folder: label,
                    error: Some(format!("folder not found: {}", target.display())),
                    scanned: 0,
                    groups: Vec::new(),
                };
            }
            (vec![target], label)
        }
    };

    let mut files = Vec::new();
    for scan_root in &scan_roots {
        collect_user_files(root, scan_root, &mut files);
    }
    let scanned = files.len();

    // Stage 1: group by exact file size (>= 50 KB).
    let mut by_size: HashMap<u64, Vec<CandidateFile>> = HashMap::new();
    for file in files {
        by_size.entry(file.size).or_default().push(file);
    }

    let mut groups = Vec::new();
    for (size, candidates) in by_size {
        if candidates.len() < 2 {
            continue;
        }

        // Stage 2: compare the first 4 KB pre-hash for same-size candidates.
        let mut by_prehash: HashMap<blake3::Hash, Vec<CandidateFile>> = HashMap::new();
        for file in candidates {
            if let Some(hash) = prehash(&file.path, size) {
                by_prehash.entry(hash).or_default().push(file);
            }
        }

        for pre_group in by_prehash.into_values() {
            if pre_group.len() < 2 {
                continue;
            }

            // Stage 3: full blake3 hash for exact duplicate groups.
            let mut by_full: HashMap<blake3::Hash, Vec<CandidateFile>> = HashMap::new();
            for file in pre_group {
                if let Some(hash) = full_hash(&file.path) {
                    by_full.entry(hash).or_default().push(file);
                }
            }
            for (hash, mut dupes) in by_full {
                if dupes.len() < 2 {
                    continue;
                }
                sort_keep_original_first(&mut dupes);
                let paths = dupes
                    .iter()
                    .map(|f| f.path.to_string_lossy().into_owned())
                    .collect();
                let relative_paths = dupes.iter().map(|f| f.rel.clone()).collect();
                groups.push(DuplicateGroup {
                    hash: hash.to_hex().to_string(),
                    size,
                    paths,
                    relative_paths,
                });
            }
        }
    }

    // Show biggest reclaimable space groups first.
    groups.sort_by(|a, b| {
        let a_reclaim = a.size.saturating_mul((a.paths.len().saturating_sub(1)) as u64);
        let b_reclaim = b.size.saturating_mul((b.paths.len().saturating_sub(1)) as u64);
        b_reclaim
            .cmp(&a_reclaim)
            .then_with(|| a.relative_paths[0].cmp(&b.relative_paths[0]))
    });

    DuplicateReport {
        ok: true,
        folder: folder_label,
        error: None,
        scanned,
        groups,
    }
}

fn collect_user_files(root: &Path, dir: &Path, out: &mut Vec<CandidateFile>) {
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
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }

        let path = entry.path();
        if file_type.is_dir() {
            collect_user_files(root, &path, out);
        } else if file_type.is_file() {
            if is_blocked_extension(&path) {
                continue;
            }
            let Ok(meta) = entry.metadata() else { continue };
            let size = meta.len();
            if size < MIN_DUPLICATE_BYTES {
                continue;
            }
            let mtime = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            let rel = relative_posix(root, &path);
            out.push(CandidateFile {
                path,
                rel,
                size,
                mtime,
            });
        }
    }
}

fn prehash(path: &Path, size: u64) -> Option<blake3::Hash> {
    let mut file = File::open(path).ok()?;
    let want = usize::try_from(size).unwrap_or(PREHASH_BYTES).min(PREHASH_BYTES);
    let mut buffer = [0u8; PREHASH_BYTES];
    let mut filled = 0usize;
    while filled < want {
        let read = file.read(&mut buffer[filled..want]).ok()?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    Some(blake3::hash(&buffer[..filled]))
}

pub(crate) fn full_hash(path: &Path) -> Option<blake3::Hash> {
    let mut file = File::open(path).ok()?;
    let mut hasher = Hasher::new();
    let mut buffer = vec![0u8; HASH_BUFFER_BYTES];
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Some(hasher.finalize())
}

/// Moves loose files directly inside [root]/[folder] into `Documents/`,
/// `Images/`, `Videos/`, `Archives/`, and `APKs/` subfolders.
pub fn organize_files(root: &Path, folder: &str) -> OrganizeReport {
    let target = match resolve_folder(root, folder) {
        Ok(path) => path,
        Err(error) => {
            return OrganizeReport {
                ok: false,
                folder: root.to_string_lossy().into_owned(),
                error: Some(error),
                moved: 0,
                skipped: 0,
                counts: BTreeMap::new(),
                moved_files: Vec::new(),
            }
        }
    };
    let folder_label = target.to_string_lossy().into_owned();

    if !target.is_dir() {
        return OrganizeReport {
            ok: false,
            folder: folder_label,
            error: Some(format!("folder not found: {}", target.display())),
            moved: 0,
            skipped: 0,
            counts: BTreeMap::new(),
            moved_files: Vec::new(),
        };
    }

    let read_dir = match fs::read_dir(&target) {
        Ok(entries) => entries,
        Err(error) => {
            return OrganizeReport {
                ok: false,
                folder: folder_label,
                error: Some(format!("cannot read folder: {error}")),
                moved: 0,
                skipped: 0,
                counts: BTreeMap::new(),
                moved_files: Vec::new(),
            }
        }
    };

    let mut loose_files = Vec::new();
    for entry in read_dir.flatten() {
        let Ok(file_type) = entry.file_type() else { continue };
        if file_type.is_file() {
            loose_files.push(entry.path());
        }
    }
    loose_files.sort();

    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut moved_files = Vec::new();
    let mut skipped = 0usize;

    for source in loose_files {
        let bucket = bucket_for(&source);
        let bucket_dir = target.join(bucket);
        if fs::create_dir_all(&bucket_dir).is_err() {
            skipped += 1;
            continue;
        }
        let Some(file_name) = source.file_name() else {
            skipped += 1;
            continue;
        };
        let destination = unique_destination(&bucket_dir, file_name);
        if move_file(&source, &destination) {
            *counts.entry(bucket.to_string()).or_insert(0) += 1;
            moved_files.push(MovedFile {
                from: source.to_string_lossy().into_owned(),
                to: destination.to_string_lossy().into_owned(),
                bucket: bucket.to_string(),
            });
        } else {
            skipped += 1;
        }
    }

    OrganizeReport {
        ok: true,
        folder: folder_label,
        error: None,
        moved: moved_files.len(),
        skipped,
        counts,
        moved_files,
    }
}

fn bucket_for(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(OsStr::to_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "apk" | "xapk" | "apks" | "aab" => "APKs",
        "zip" | "rar" | "7z" | "tar" | "gz" | "gzip" | "bz2" | "xz" | "tgz" | "tbz2" | "txz"
        | "iso" | "cab" | "jar" => "Archives",
        "jpg" | "jpeg" | "png" | "gif" | "webp" | "bmp" | "heic" | "heif" | "tif" | "tiff"
        | "svg" | "avif" | "raw" | "dng" => "Images",
        "mp4" | "mkv" | "mov" | "avi" | "webm" | "3gp" | "m4v" | "flv" | "wmv" | "ts" | "mpeg"
        | "mpg" => "Videos",
        _ => "Documents",
    }
}

fn unique_destination(dir: &Path, name: &OsStr) -> PathBuf {
    let candidate = dir.join(name);
    if !candidate.exists() {
        return candidate;
    }

    let raw = Path::new(name);
    let stem = raw.file_stem().and_then(OsStr::to_str).unwrap_or("file");
    let extension = raw.extension().and_then(OsStr::to_str);
    for index in 1..10_000usize {
        let next_name = match extension {
            Some(ext) => format!("{stem} ({index}).{ext}"),
            None => format!("{stem} ({index})"),
        };
        let next = dir.join(next_name);
        if !next.exists() {
            return next;
        }
    }
    dir.join(format!("{stem} (copy)"))
}

fn move_file(source: &Path, destination: &Path) -> bool {
    if fs::rename(source, destination).is_ok() {
        return true;
    }
    if fs::copy(source, destination).is_ok() {
        if fs::remove_file(source).is_ok() {
            return true;
        }
        let _ = fs::remove_file(destination);
    }
    false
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
                "maddy_core_{label}_{}_{}",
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

    fn write(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("mkdir");
        }
        fs::write(path, bytes).expect("write");
    }

    #[test]
    fn finds_duplicates_after_all_three_stages_and_respects_size_and_ext_floor() {
        let temp = TempDir::new("dups");
        let root = temp.path();
        let bytes = vec![b'A'; 60_000];

        write(&root.join("Download/cert.pdf"), &bytes);
        write(&root.join("Download/cert (1).pdf"), &bytes);
        // Same size, different prefix: filtered by the 4 KB pre-hash.
        let mut different_prefix = bytes.clone();
        different_prefix[10] = b'B';
        write(&root.join("Download/c.pdf"), &different_prefix);
        // Same prefix and size, different tail: filtered by the full hash.
        let mut different_tail = bytes.clone();
        *different_tail.last_mut().unwrap() = b'C';
        write(&root.join("Download/d.pdf"), &different_tail);
        // Blocked extensions and files < 50 KB / 0-byte stubs are ignored.
        write(&root.join("Download/cache1.db"), &bytes);
        write(&root.join("Download/cache2.db"), &bytes);
        write(&root.join("Download/small1.pdf"), &vec![b'Z'; 10_000]);
        write(&root.join("Download/small2.pdf"), &vec![b'Z'; 10_000]);
        write(&root.join("Download/.thumbnails/t1.jpg"), &bytes);
        write(&root.join("Download/.thumbnails/t2.jpg"), &bytes);
        write(&root.join("Download/empty1"), b"");
        write(&root.join("Download/empty2"), b"");

        let report = find_duplicates(root, "Download");
        assert!(report.ok, "error: {:?}", report.error);
        assert_eq!(report.groups.len(), 1);
        let group = &report.groups[0];
        assert_eq!(group.size, 60_000);
        // Clean original `cert.pdf` is placed at index 0 before `cert (1).pdf`.
        assert_eq!(
            group.relative_paths,
            vec!["Download/cert.pdf", "Download/cert (1).pdf"]
        );
    }

    #[test]
    fn all_storage_allowlist_blocks_android_internals_and_keeps_original_first() {
        let temp = TempDir::new("allowlist");
        let root = temp.path();
        let bytes = vec![b'X'; 55_000];

        // User copies across Documents, Download, and WhatsApp Media.
        write(&root.join("Download/cert (1).pdf"), &bytes);
        write(&root.join("Documents/cert.pdf"), &bytes);
        write(
            &root.join("Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Documents/DOC-WA0001.pdf"),
            &bytes,
        );
        // Blocked internals must never appear.
        write(&root.join("Android/data/com.example/files/a.bin"), &bytes);
        write(&root.join("Android/obb/com.example/b.obb"), &bytes);
        write(
            &root.join("Android/media/com.whatsapp/WhatsApp/Databases/msgstore.db"),
            &bytes,
        );
        write(&root.join("Android/media/com.otherapp/cache/x.bin"), &bytes);

        let report = find_duplicates(root, "all");
        assert!(report.ok, "error: {:?}", report.error);
        assert_eq!(report.groups.len(), 1);
        let group = &report.groups[0];
        assert_eq!(group.relative_paths[0], "Documents/cert.pdf");
        assert_eq!(group.relative_paths[1], "Download/cert (1).pdf");
        assert_eq!(
            group.relative_paths[2],
            "Android/media/com.whatsapp/WhatsApp/Media/WhatsApp Documents/DOC-WA0001.pdf"
        );
        assert_eq!(group.paths.len(), 3);
    }

    #[test]
    fn rejects_blocked_system_folders_and_path_traversal() {
        let temp = TempDir::new("blocked");
        let root = temp.path();
        fs::create_dir_all(root.join("Android/data/com.foo")).expect("mkdir");

        let sys_report = find_duplicates(root, "Android/data");
        assert!(!sys_report.ok);
        assert!(sys_report.error.unwrap().contains("blocked"));

        let trav_report = find_duplicates(root, "../outside");
        assert!(!trav_report.ok);
        assert!(trav_report.error.unwrap().contains("invalid"));
    }

    #[test]
    fn resolves_download_alias_only_as_fallback() {
        let temp = TempDir::new("alias");
        let root = temp.path();
        write(&root.join("Download/x.txt"), b"x");
        let resolved = resolve_folder(root, "Downloads").expect("resolve");
        assert_eq!(resolved, root.join("Download"));

        write(&root.join("Downloads/y.txt"), b"y");
        let resolved_literal = resolve_folder(root, "Downloads").expect("resolve literal");
        assert_eq!(resolved_literal, root.join("Downloads"));
    }

    #[test]
    fn organizes_loose_files_into_five_buckets_and_renames_collisions() {
        let temp = TempDir::new("organize");
        let root = temp.path();
        let folder = root.join("Download");
        write(&folder.join("notes.pdf"), b"pdf");
        write(&folder.join("photo.JPG"), b"img");
        write(&folder.join("clip.mp4"), b"vid");
        write(&folder.join("bundle.tar.gz"), b"archive");
        write(&folder.join("app.apk"), b"apk");
        write(&folder.join("Images/photo.JPG"), b"existing");
        write(&folder.join("Videos/already.mp4"), b"keep");

        let report = organize_files(root, "Download");
        assert!(report.ok, "error: {:?}", report.error);
        assert_eq!(report.moved, 5);
        assert_eq!(report.skipped, 0);
        assert_eq!(report.counts.get("Documents"), Some(&1));
        assert_eq!(report.counts.get("Images"), Some(&1));
        assert_eq!(report.counts.get("Videos"), Some(&1));
        assert_eq!(report.counts.get("Archives"), Some(&1));
        assert_eq!(report.counts.get("APKs"), Some(&1));

        assert!(folder.join("Documents/notes.pdf").is_file());
        assert!(folder.join("Images/photo (1).JPG").is_file());
        assert!(folder.join("Images/photo.JPG").is_file());
        assert!(folder.join("Videos/clip.mp4").is_file());
        assert!(folder.join("Videos/already.mp4").is_file());
        assert!(folder.join("Archives/bundle.tar.gz").is_file());
        assert!(folder.join("APKs/app.apk").is_file());
        assert!(!folder.join("notes.pdf").exists());

        let second = organize_files(root, "Download");
        assert!(second.ok);
        assert_eq!(second.moved, 0);
    }
}
