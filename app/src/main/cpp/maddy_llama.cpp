#include "llama.h"

#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#define LOG_TAG "MaddyLlama"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

std::mutex g_mutex;
llama_model* g_model = nullptr;
llama_context* g_ctx = nullptr;
bool g_backend_initialized = false;
std::atomic<bool> g_stop_requested{false};

void llama_log_callback(ggml_log_level level, const char* text, void* /*user_data*/) {
    if (!text) return;
    switch (level) {
        case GGML_LOG_LEVEL_ERROR:
            LOGE("%s", text);
            break;
        case GGML_LOG_LEVEL_WARN:
            LOGW("%s", text);
            break;
        case GGML_LOG_LEVEL_INFO:
            LOGI("%s", text);
            break;
        default:
            break;
    }
}

void free_locked() {
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}

// Convert complete UTF-8 sequences into UTF-16 so Android CheckJNI never aborts
// on split multi-byte characters or 4-byte emoji code points.
void emit_complete_utf8(
    JNIEnv* env,
    jobject callback,
    jmethodID on_token,
    std::string& pending,
    bool flush_all
) {
    std::vector<jchar> utf16;
    utf16.reserve(pending.size());

    size_t i = 0;
    const size_t n = pending.size();
    while (i < n) {
        const auto b0 = static_cast<uint8_t>(pending[i]);
        size_t len = 1;
        uint32_t cp = 0;

        if (b0 < 0x80) {
            len = 1;
            cp = b0;
        } else if ((b0 & 0xE0) == 0xC0) {
            len = 2;
            cp = b0 & 0x1F;
        } else if ((b0 & 0xF0) == 0xE0) {
            len = 3;
            cp = b0 & 0x0F;
        } else if ((b0 & 0xF8) == 0xF0) {
            len = 4;
            cp = b0 & 0x07;
        } else {
            // Invalid leading byte; skip safely.
            ++i;
            continue;
        }

        if (i + len > n) {
            if (!flush_all) break;
            // Trailing truncated sequence on flush; drop it.
            i = n;
            break;
        }

        bool valid = true;
        for (size_t k = 1; k < len; ++k) {
            const auto bk = static_cast<uint8_t>(pending[i + k]);
            if ((bk & 0xC0) != 0x80) {
                valid = false;
                break;
            }
            cp = (cp << 6) | (bk & 0x3F);
        }
        if (!valid) {
            ++i;
            continue;
        }

        if (cp <= 0xFFFF) {
            utf16.push_back(static_cast<jchar>(cp));
        } else if (cp <= 0x10FFFF) {
            cp -= 0x10000;
            utf16.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
            utf16.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
        }
        i += len;
    }

    pending.erase(0, i);

    if (utf16.empty()) return;
    jstring piece = env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
    if (!piece) return;
    env->CallVoidMethod(callback, on_token, piece);
    env->DeleteLocalRef(piece);
    if (env->ExceptionCheck()) {
        LOGE("Exception thrown in Kotlin onToken callback");
        g_stop_requested.store(true);
    }
}

std::string jstring_to_std(JNIEnv* env, jstring value) {
    if (!value) return {};
    const char* chars = env->GetStringUTFChars(value, nullptr);
    if (!chars) return {};
    std::string out(chars);
    env->ReleaseStringUTFChars(value, chars);
    return out;
}

}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_maddy_control_MaddyLlmEngine_nativeLoadModel(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring model_path,
    jint context_size,
    jint threads
) {
    const std::string path = jstring_to_std(env, model_path);
    if (path.empty()) {
        LOGE("nativeLoadModel called with empty path");
        return JNI_FALSE;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    g_stop_requested.store(false);
    free_locked();

    if (!g_backend_initialized) {
        llama_log_set(llama_log_callback, nullptr);
        llama_backend_init();
        g_backend_initialized = true;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    // Page weights directly from storage instead of copying into anonymous heap RAM.
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

    LOGI("Loading GGUF via mmap: %s", path.c_str());
    g_model = llama_model_load_from_file(path.c_str(), mparams);
    if (!g_model) {
        LOGE("Failed to load model: %s", path.c_str());
        return JNI_FALSE;
    }

    llama_context_params cparams = llama_context_default_params();
    const int32_t ctx_len = context_size > 0 ? static_cast<int32_t>(context_size) : 2048;
    const int32_t n_threads = threads > 0 ? static_cast<int32_t>(threads) : 4;
    cparams.n_ctx = static_cast<uint32_t>(ctx_len);
    cparams.n_batch = static_cast<uint32_t>(std::min(ctx_len, 512));
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        LOGE("Failed to initialize llama context");
        free_locked();
        return JNI_FALSE;
    }

    LOGI("Loaded GGUF successfully (n_ctx=%d, threads=%d, load_mode=mmap)", ctx_len, n_threads);
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_maddy_control_MaddyLlmEngine_nativeGenerateStream(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring prompt_jstr,
    jint max_tokens,
    jobject callback
) {
    if (!callback) return;

    jclass cb_class = env->GetObjectClass(callback);
    if (!cb_class) return;
    jmethodID on_token = env->GetMethodID(cb_class, "onToken", "(Ljava/lang/String;)V");
    env->DeleteLocalRef(cb_class);
    if (!on_token) {
        LOGE("Missing TokenCallback.onToken(String) method");
        return;
    }

    const std::string prompt = jstring_to_std(env, prompt_jstr);
    g_stop_requested.store(false);

    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model || !g_ctx || prompt.empty()) {
        LOGW("nativeGenerateStream skipped (model loaded=%d, prompt empty=%d)",
             g_model != nullptr && g_ctx != nullptr, prompt.empty());
        return;
    }

    const llama_vocab* vocab = llama_model_get_vocab(g_model);
    if (!vocab) {
        LOGE("Model has no vocabulary");
        return;
    }

    llama_memory_clear(llama_get_memory(g_ctx), true);

    // First pass sizes the token buffer; parse_special allows ChatML markers.
    const int32_t needed = -llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        nullptr,
        0,
        true,
        true
    );
    if (needed <= 0) {
        LOGE("Tokenization failed for prompt");
        return;
    }

    std::vector<llama_token> tokens(static_cast<size_t>(needed));
    const int32_t actual = llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        true,
        true
    );
    if (actual < 0) {
        LOGE("Tokenization second pass failed (%d)", actual);
        return;
    }
    tokens.resize(static_cast<size_t>(actual));

    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(g_ctx));
    const int32_t max_prompt = std::max(64, n_ctx - 128);
    if (static_cast<int32_t>(tokens.size()) > max_prompt) {
        const size_t drop = tokens.size() - static_cast<size_t>(max_prompt);
        tokens.erase(tokens.begin(), tokens.begin() + static_cast<ptrdiff_t>(drop));
        LOGW("Prompt truncated to fit context window (%d tokens)", max_prompt);
    }

    // Prefill prompt in n_batch chunks.
    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(g_ctx));
    for (size_t offset = 0; offset < tokens.size(); offset += static_cast<size_t>(n_batch)) {
        if (g_stop_requested.load()) return;
        const int32_t chunk = static_cast<int32_t>(
            std::min(static_cast<size_t>(n_batch), tokens.size() - offset)
        );
        llama_batch batch = llama_batch_get_one(tokens.data() + offset, chunk);
        if (llama_decode(g_ctx, batch) != 0) {
            LOGE("Prompt prefill llama_decode failed");
            return;
        }
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler* sampler = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.35f));
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.90f, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(42u));

    const int32_t limit = max_tokens > 0 ? std::min<int32_t>(max_tokens, 2048) : 512;
    const int32_t remaining = std::max(0, n_ctx - static_cast<int32_t>(tokens.size()));
    const int32_t steps = std::min(limit, remaining);

    std::string pending_utf8;
    char piece_buf[256];

    for (int32_t step = 0; step < steps; ++step) {
        if (g_stop_requested.load()) break;

        llama_token next = llama_sampler_sample(sampler, g_ctx, -1);
        llama_sampler_accept(sampler, next);

        if (llama_vocab_is_eog(vocab, next)) break;

        const int32_t n_chars = llama_token_to_piece(
            vocab, next, piece_buf, static_cast<int32_t>(sizeof(piece_buf)), 0, false
        );
        if (n_chars > 0) {
            pending_utf8.append(piece_buf, static_cast<size_t>(n_chars));
            emit_complete_utf8(env, callback, on_token, pending_utf8, false);
        }

        if (g_stop_requested.load()) break;

        llama_batch batch = llama_batch_get_one(&next, 1);
        if (llama_decode(g_ctx, batch) != 0) {
            LOGE("Generation llama_decode failed at step %d", step);
            break;
        }
    }

    if (!g_stop_requested.load() && !pending_utf8.empty()) {
        emit_complete_utf8(env, callback, on_token, pending_utf8, true);
    }

    llama_sampler_free(sampler);
}

extern "C" JNIEXPORT void JNICALL
Java_com_maddy_control_MaddyLlmEngine_nativeStop(JNIEnv* /*env*/, jobject /*thiz*/) {
    g_stop_requested.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_maddy_control_MaddyLlmEngine_nativeUnload(JNIEnv* /*env*/, jobject /*thiz*/) {
    g_stop_requested.store(true);
    std::lock_guard<std::mutex> lock(g_mutex);
    free_locked();
    LOGI("Unloaded llama.cpp model and freed native memory");
}
