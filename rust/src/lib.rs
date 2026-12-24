//! `maddy_core`: the native half of MaddyControl.
//!
//! Kotlin calls the JNI entry points below through `NeedleRouter`. On Android
//! `arm64-v8a`, `needle.rs` links statically against Cactus `libcactus.a` and
//! mmaps `filesDir/needle3.cact` for offline tool calling.

pub mod needle;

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
