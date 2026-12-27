//! `maddy_core`: the native half of MaddyControl.
//!
//! Kotlin calls the JNI entry points below through `NeedleRouter`. On Android
//! `arm64-v8a`, `needle.rs` links statically against Cactus `libcactus.a` and
//! mmaps `filesDir/needle3.cact` for offline tool calling.

pub mod file_tools;
pub mod needle;
pub mod notes;
pub mod pdf;

use jni::objects::{JObject, JString};
use jni::sys::{jboolean, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;

fn read_jstring(env: &mut JNIEnv<'_>, value: &JString<'_>) -> String {
    env.get_string(value)
        .map(Into::into)
        .unwrap_or_default()
}

fn to_jstring(env: &JNIEnv<'_>, value: &str) -> jstring {
    env.new_string(value)
        .map(|s| s.into_raw())
        .unwrap_or(std::ptr::null_mut())
}

/// `NeedleRouter.nativeInit(modelPath: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeInit(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    model_path: JString<'_>,
) -> jstring {
    let path = read_jstring(&mut env, &model_path);
    let json = needle::init_engine(&path).to_json();
    to_jstring(&env, &json)
}

/// `NeedleRouter.nativeRoute(command: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeRoute(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    command: JString<'_>,
) -> jstring {
    let text = read_jstring(&mut env, &command);
    let json = needle::route_command(&text).to_json();
    to_jstring(&env, &json)
}

/// `NeedleRouter.nativeIsReady(): Boolean`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeIsReady(
    _env: JNIEnv<'_>,
    _router: JObject<'_>,
) -> jboolean {
    if needle::is_ready() {
        JNI_TRUE
    } else {
        JNI_FALSE
    }
}

/// `NeedleRouter.nativeToolSchemas(): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeToolSchemas(
    env: JNIEnv<'_>,
    _router: JObject<'_>,
) -> jstring {
    to_jstring(&env, needle::tool_schemas_json())
}

/// `NeedleRouter.nativeFindDuplicates(folder: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeFindDuplicates(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    folder: JString<'_>,
) -> jstring {
    let folder = read_jstring(&mut env, &folder);
    to_jstring(&env, &file_tools::find_duplicates_json(&folder))
}

/// `NeedleRouter.nativeOrganizeFiles(folder: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeOrganizeFiles(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    folder: JString<'_>,
) -> jstring {
    let folder = read_jstring(&mut env, &folder);
    to_jstring(&env, &file_tools::organize_files_json(&folder))
}

/// `NeedleRouter.nativeIndexPdfs(dbPath: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeIndexPdfs(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    to_jstring(&env, &pdf::index_pdfs_json(&db_path))
}

/// `NeedleRouter.nativeOpenPdf(dbPath: String, query: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeOpenPdf(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
    query: JString<'_>,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    let query = read_jstring(&mut env, &query);
    to_jstring(&env, &pdf::open_pdf_json(&db_path, &query))
}

/// `NeedleRouter.nativeReadPdfText(path: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeReadPdfText(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    path: JString<'_>,
) -> jstring {
    let path = read_jstring(&mut env, &path);
    to_jstring(&env, &pdf::read_pdf_text_jni(&path))
}

/// `NeedleRouter.nativeSearchPdfs(dbPath: String, query: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeSearchPdfs(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
    query: JString<'_>,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    let query = read_jstring(&mut env, &query);
    to_jstring(&env, &pdf::search_pdfs_json(&db_path, &query))
}

/// `NeedleRouter.nativePdfIndexStats(dbPath: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativePdfIndexStats(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    to_jstring(&env, &pdf::pdf_index_stats_json(&db_path))
}

/// `NeedleRouter.nativeListPdfsNeedingOcr(dbPath: String, limit: Int): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeListPdfsNeedingOcr(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
    limit: jni::sys::jint,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    let cap = if limit > 0 { limit as usize } else { 20 };
    to_jstring(&env, &pdf::list_pdfs_needing_ocr_json(&db_path, cap))
}

/// `NeedleRouter.nativeUpsertPdfOcrText(dbPath: String, path: String, ocrText: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeUpsertPdfOcrText(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
    path: JString<'_>,
    ocr_text: JString<'_>,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    let path = read_jstring(&mut env, &path);
    let ocr_text = read_jstring(&mut env, &ocr_text);
    to_jstring(&env, &pdf::upsert_pdf_ocr_text_json(&db_path, &path, &ocr_text))
}

/// `NeedleRouter.nativeSaveNote(dbPath: String, title: String, body: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeSaveNote(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
    title: JString<'_>,
    body: JString<'_>,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    let title = read_jstring(&mut env, &title);
    let body = read_jstring(&mut env, &body);
    to_jstring(&env, &notes::save_note_json(&db_path, &title, &body))
}

/// `NeedleRouter.nativeSearchNotes(dbPath: String, query: String): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeSearchNotes(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
    query: JString<'_>,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    let query = read_jstring(&mut env, &query);
    to_jstring(&env, &notes::search_notes_json(&db_path, &query, 10))
}

/// `NeedleRouter.nativeListNotes(dbPath: String, limit: Int): String`
#[no_mangle]
pub extern "system" fn Java_com_maddy_control_NeedleRouter_nativeListNotes(
    mut env: JNIEnv<'_>,
    _router: JObject<'_>,
    db_path: JString<'_>,
    limit: jni::sys::jint,
) -> jstring {
    let db_path = read_jstring(&mut env, &db_path);
    let cap = if limit > 0 { limit as usize } else { 10 };
    to_jstring(&env, &notes::list_notes_json(&db_path, cap))
}
