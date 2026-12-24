//! Bounded, non-destructive file tools used by NeedleRouter:
//! - `find_duplicates`: size -> 4 KB pre-hash -> full blake3 staged scan.
//! - `organize_files`: moves loose top-level files into five type buckets.
//!
//! Duplicate deletion is intentionally NOT implemented here: Rust only reports
//! grouped paths, and Kotlin asks the user which copies to delete.

use blake3::Hasher;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

pub const STORAGE_ROOT: &str = "/storage/emulated/0";
const PREHASH_BYTES: usize = 4096;
const HASH_BUFFER_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DuplicateGroup {
    pub hash: String,
    pub size: u64,
    pub paths: Vec<String>,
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

/// JNI bridge entrypoint: scans `STORAGE_ROOT/<folder>` for exact duplicates.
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
        _ => None,
    }
}

/// Two-stage duplicate scan for [root]: exact size, then 4 KB pre-hash, then
/// full blake3 for candidates that still collide. Zero-byte files are ignored.
pub fn find_duplicates(root: &Path, folder: &str) -> DuplicateReport {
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
    let folder_label = target.to_string_lossy().into_owned();

    if !target.is_dir() {
        return DuplicateReport {
            ok: false,
            folder: folder_label,
            error: Some(format!("folder not found: {}", target.display())),
            scanned: 0,
            groups: Vec::new(),
        };
    }

    let mut files = Vec::new();
    collect_files(&target, &mut files);
    let scanned = files.len();

    // Stage 1: group by exact file size.
    let mut by_size: HashMap<u64, Vec<PathBuf>> = HashMap::new();
    for path in files {
        let Ok(meta) = fs::metadata(&path) else { continue };
        let size = meta.len();
        if size == 0 {
            continue;
        }
        by_size.entry(size).or_default().push(path);
    }

    let mut groups = Vec::new();
    for (size, candidates) in by_size {
        if candidates.len() < 2 {
            continue;
        }

        // Stage 2: compare the first 4 KB pre-hash for same-size candidates.
        let mut by_prehash: HashMap<blake3::Hash, Vec<PathBuf>> = HashMap::new();
        for path in candidates {
            if let Some(hash) = prehash(&path, size) {
                by_prehash.entry(hash).or_default().push(path);
            }
        }

        for pre_group in by_prehash.into_values() {
            if pre_group.len() < 2 {
                continue;
            }

            // Stage 3: full blake3 hash for exact duplicate groups.
            let mut by_full: HashMap<blake3::Hash, Vec<PathBuf>> = HashMap::new();
            for path in pre_group {
                if let Some(hash) = full_hash(&path) {
                    by_full.entry(hash).or_default().push(path);
                }
            }
            for (hash, mut paths) in by_full {
                if paths.len() < 2 {
                    continue;
                }
                paths.sort();
                groups.push(DuplicateGroup {
                    hash: hash.to_hex().to_string(),
                    size,
                    paths: paths
                        .into_iter()
                        .map(|p| p.to_string_lossy().into_owned())
                        .collect(),
                });
            }
        }
    }

    groups.sort_by(|a, b| a.paths[0].cmp(&b.paths[0]));
    DuplicateReport {
        ok: true,
        folder: folder_label,
        error: None,
        scanned,
        groups,
    }
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let Ok(file_type) = entry.file_type() else { continue };
        if file_type.is_symlink() {
            continue;
        }
        let path = entry.path();
        if file_type.is_dir() {
            collect_files(&path, out);
        } else if file_type.is_file() {
            out.push(path);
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

fn full_hash(path: &Path) -> Option<blake3::Hash> {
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
    fn finds_duplicates_after_all_three_stages() {
        let temp = TempDir::new("dups");
        let root = temp.path();
        let bytes = vec![b'A'; 5000];

        write(&root.join("Download/a.bin"), &bytes);
        write(&root.join("Download/sub/b.bin"), &bytes);
        // Same size, different prefix: filtered by the 4 KB pre-hash.
        let mut different_prefix = bytes.clone();
        different_prefix[10] = b'B';
        write(&root.join("Download/c.bin"), &different_prefix);
        // Same prefix and size, different tail: filtered by the full hash.
        let mut different_tail = bytes.clone();
        *different_tail.last_mut().unwrap() = b'C';
        write(&root.join("Download/d.bin"), &different_tail);
        // Unique size and empty files are ignored.
        write(&root.join("Download/unique.bin"), b"short");
        write(&root.join("Download/empty1"), b"");
        write(&root.join("Download/empty2"), b"");

        let report = find_duplicates(root, "Download");
        assert!(report.ok, "error: {:?}", report.error);
        assert_eq!(report.scanned, 7);
        assert_eq!(report.groups.len(), 1);
        let group = &report.groups[0];
        assert_eq!(group.size, 5000);
        assert_eq!(group.paths.len(), 2);
        assert!(group.paths.iter().all(|p| p.ends_with(".bin")));
        assert!(group.paths.iter().any(|p| p.ends_with("a.bin")));
        assert!(group.paths.iter().any(|p| p.ends_with("b.bin")));
    }

    #[test]
    fn resolves_download_alias_only_as_fallback() {
        let temp = TempDir::new("alias");
        let root = temp.path();
        write(&root.join("Download/x.txt"), b"x");
        let resolved = resolve_folder(root, "Downloads").expect("resolve");
        assert_eq!(resolved, root.join("Download"));

        // A literal Downloads folder wins when present (and works in host tests).
        write(&root.join("Downloads/y.txt"), b"y");
        let resolved_literal = resolve_folder(root, "Downloads").expect("resolve literal");
        assert_eq!(resolved_literal, root.join("Downloads"));
    }

    #[test]
    fn rejects_path_traversal() {
        let temp = TempDir::new("traversal");
        let report = find_duplicates(temp.path(), "../outside");
        assert!(!report.ok);
        assert!(report.error.unwrap().contains("invalid"));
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
        // Existing destination triggers a collision-safe rename.
        write(&folder.join("Images/photo.JPG"), b"existing");
        // Existing subfolder contents stay untouched.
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

        // Running again with no loose files moves nothing.
        let second = organize_files(root, "Download");
        assert!(second.ok);
        assert_eq!(second.moved, 0);
    }
}
