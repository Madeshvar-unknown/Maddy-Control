package com.maddy.control

/**
 * JNI surface of `libmaddy_core.so` (see `rust/src/lib.rs`).
 *
 * Both calls block on HTTP to `127.0.0.1:8080` when the input is not a direct
 * device command, so call them from a background thread.
 */
object MaddyBridge {

    init {
        System.loadLibrary("maddy_core")
    }

    /** Returns `{"action":"…","target":"…","value":"…","reply":"…"}`. */
    external fun processInput(input: String): String

    /** `GET /health` on llama-server, ~2 s timeout. */
    external fun checkServer(): Boolean
}
