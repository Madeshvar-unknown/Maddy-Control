#include "llama.h"

#include <android/log.h>
#include <jni.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#define LOG_TAG "MaddyLlama"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr int32_t kDefaultThreads = 4;  // 4x Cortex-A720 big cores on Snapdragon 6 Gen 4.
constexpr int32_t kDefaultBatch = 256;
constexpr int32_t kDefaultCtx = 2048;

// Liquid AI recommended LFM2.5-1.2B-Instruct sampling defaults.
constexpr float kTemp = 0.1f;
constexpr int32_t kTopK = 50;
constexpr float kTopP = 0.1f;
constexpr float kRepeatPenalty = 1.05f;
constexpr int32_t kRepeatLastN = 64;

const char* kStopStrings[] = {
    "<|im_end|>",
    "<|endoftext|>",
    "</s>",
};

const char* kPreservedSpecialTokens[] = {
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "<|tool_response_start|>",
    "<|tool_response_end|>",
};

std::mutex g_mutex;
llama_model* g_model = nullptr;
llama_context* g_ctx = nullptr;
bool g_backend_initialized = false;
std::atomic<bool> g_stop_requested{false};

// Tracks the exact token sequence currently stored in seq 0 of the KV cache so
// repeated system prompts and sliding-window prefixes are not re-prefilled.
std::vector<llama_token> g_cached_tokens;

// Last generation telemetry for the Debug drawer.
std::mutex g_metrics_mutex;
double g_last_ttft_ms = 0.0;
double g_last_pp_tok_per_s = 0.0;
double g_last_tok_per_s = 0.0;
int32_t g_last_gen_tokens = 0;
int32_t g_last_prefix_reused = 0;
int32_t g_last_prompt_eval = 0;
int32_t g_last_raw_prompt_tokens = 0;
int32_t g_active_threads = kDefaultThreads;
bool g_last_cancelled = false;
std::string g_last_error;
std::string g_last_stop_reason;
std::string g_last_prompt_token_debug;

void set_last_error(const std::string& error, bool cancelled = false, const std::string& stop_reason = "") {
    std::lock_guard<std::mutex> lock(g_metrics_mutex);
    g_last_error = error;
    g_last_cancelled = cancelled;
    g_last_stop_reason = stop_reason;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
                break;
        }
    }
    return out;
}

// Pin the current thread to the top 4 highest-frequency (Cortex-A720) cores
// when allowed by the kernel/SELinux. Fails gracefully if restricted.
void pin_current_thread_to_big_cores() {
    const long n_cpus_long = sysconf(_SC_NPROCESSORS_CONF);
    if (n_cpus_long <= 0) return;
    const int n_cpus = static_cast<int>(std::min<long>(n_cpus_long, CPU_SETSIZE));
    if (n_cpus <= 4) return;

    std::vector<std::pair<int64_t, int>> cpu_freqs;
    cpu_freqs.reserve(static_cast<size_t>(n_cpus));
    for (int cpu = 0; cpu < n_cpus; ++cpu) {
        std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
            "/cpufreq/cpuinfo_max_freq";
        std::ifstream f(path);
        int64_t freq = 0;
        if (f >> freq) {
            cpu_freqs.emplace_back(freq, cpu);
        }
    }
    if (cpu_freqs.size() < 4) {
        LOGW("Could not read cpufreq for big-core pinning (found %zu CPUs)", cpu_freqs.size());
        return;
    }

    std::sort(cpu_freqs.begin(), cpu_freqs.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second > b.second;
    });

    cpu_set_t set;
    CPU_ZERO(&set);
    std::string list;
    for (int i = 0; i < 4; ++i) {
        const int core = cpu_freqs[static_cast<size_t>(i)].second;
        CPU_SET(core, &set);
        if (!list.empty()) list += ",";
        list += std::to_string(core);
    }

    if (sched_setaffinity(0, sizeof(set), &set) == 0) {
        LOGI("Pinned generation thread to big cores: %s", list.c_str());
    } else {
        LOGW("sched_setaffinity restricted on this device; continuing without core pinning");
    }
}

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

void reset_kv_cache_locked() {
    g_cached_tokens.clear();
    if (g_ctx) {
        llama_memory_clear(llama_get_memory(g_ctx), true);
    }
}

void free_locked() {
    g_cached_tokens.clear();
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}

// Finds the earliest stop string inside `generated`.
size_t find_stop_string(const std::string& generated) {
    size_t best = std::string::npos;
    for (const char* stop : kStopStrings) {
        const size_t pos = generated.find(stop);
        if (pos != std::string::npos && (best == std::string::npos || pos < best)) {
            best = pos;
        }
    }
    return best;
}

bool is_stop_token_text(const std::string& piece) {
    for (const char* stop : kStopStrings) {
        if (piece == stop) return true;
    }
    return false;
}

bool is_preserved_special_token(const std::string& piece) {
    for (const char* special : kPreservedSpecialTokens) {
        if (piece == special) return true;
    }
    return false;
}

std::string token_to_piece_str(const llama_vocab* vocab, llama_token token, bool special) {
    char stack_buf[256];
    const int32_t n = llama_token_to_piece(
        vocab, token, stack_buf, static_cast<int32_t>(sizeof(stack_buf)), 0, special
    );
    if (n > 0) {
        return std::string(stack_buf, static_cast<size_t>(n));
    }
    if (n < 0) {
        const int32_t needed = -n;
        std::string out(static_cast<size_t>(needed), '\0');
        const int32_t written = llama_token_to_piece(
            vocab, token, out.data(), needed, 0, special
        );
        if (written > 0) {
            out.resize(static_cast<size_t>(written));
            return out;
        }
    }
    return {};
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
            ++i;
            continue;
        }

        if (i + len > n) {
            if (!flush_all) break;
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

void store_metrics(
    double ttft_ms,
    double pp_tok_per_s,
    double tok_per_s,
    int32_t gen_tokens,
    int32_t prefix_reused,
    int32_t prompt_eval,
    int32_t raw_prompt_tokens,
    int32_t threads,
    bool cancelled,
    const std::string& error,
    const std::string& stop_reason,
    const std::string& prompt_token_debug
) {
    std::lock_guard<std::mutex> lock(g_metrics_mutex);
    g_last_ttft_ms = ttft_ms;
    g_last_pp_tok_per_s = pp_tok_per_s;
    g_last_tok_per_s = tok_per_s;
    g_last_gen_tokens = gen_tokens;
    g_last_prefix_reused = prefix_reused;
    g_last_prompt_eval = prompt_eval;
    g_last_raw_prompt_tokens = raw_prompt_tokens;
    g_active_threads = threads;
    g_last_cancelled = cancelled;
    g_last_error = error;
    g_last_stop_reason = stop_reason;
    g_last_prompt_token_debug = prompt_token_debug;
}

// Renders the head (and tail, if truncated) of the tokenized prompt so the
// Debug drawer can verify BOS handling and special-token splits on device.
std::string build_prompt_token_preview(
    const llama_vocab* vocab,
    const std::vector<llama_token>& tokens
) {
    constexpr size_t kMaxTokens = 96;
    constexpr size_t kMaxPieceChars = 80;
    std::string out;
    out.reserve(2048);
    auto append_token = [&](size_t index) {
        const llama_token token = tokens[index];
        std::string piece = token_to_piece_str(vocab, token, true);
        std::string visible;
        visible.reserve(piece.size());
        for (unsigned char c : piece) {
            switch (c) {
                case '\n': visible += "\\n"; break;
                case '\r': visible += "\\r"; break;
                case '\t': visible += "\\t"; break;
                case '\\': visible += "\\\\"; break;
                default:
                    if (c < 0x20 || c == 0x7f) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\x%02x", c);
                        visible += buf;
                    } else {
                        visible += static_cast<char>(c);
                    }
                    break;
            }
        }
        if (visible.size() > kMaxPieceChars) {
            visible.resize(kMaxPieceChars);
            visible += "...";
        }
        out += "[";
        out += std::to_string(index);
        out += "] id=";
        out += std::to_string(static_cast<int32_t>(token));
        out += " '";
        out += visible;
        out += "'\n";
    };

    if (tokens.size() <= kMaxTokens) {
        for (size_t i = 0; i < tokens.size(); ++i) append_token(i);
    } else {
        const size_t head = kMaxTokens / 2;
        for (size_t i = 0; i < head; ++i) append_token(i);
        out += "... " + std::to_string(tokens.size() - kMaxTokens) + " tokens omitted ...\n";
        for (size_t i = tokens.size() - (kMaxTokens - head); i < tokens.size(); ++i) append_token(i);
    }
    return out;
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
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

    LOGI("Loading GGUF via mmap: %s", path.c_str());
    g_model = llama_model_load_from_file(path.c_str(), mparams);
    if (!g_model) {
        LOGE("Failed to load model: %s", path.c_str());
        return JNI_FALSE;
    }

    llama_context_params cparams = llama_context_default_params();
    const int32_t ctx_len = context_size > 0 ? static_cast<int32_t>(context_size) : kDefaultCtx;
    const int32_t n_threads = threads > 0 ? static_cast<int32_t>(threads) : kDefaultThreads;
    cparams.n_ctx = static_cast<uint32_t>(ctx_len);
    cparams.n_batch = static_cast<uint32_t>(std::min(ctx_len, kDefaultBatch));
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    g_active_threads = n_threads;

    pin_current_thread_to_big_cores();

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        LOGE("Failed to initialize llama context");
        free_locked();
        return JNI_FALSE;
    }

    LOGI("Loaded GGUF (n_ctx=%d, n_batch=%u, threads=%d, flash_attn=ON, load_mode=mmap)",
         ctx_len, cparams.n_batch, n_threads);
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
    set_last_error("", false);

    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model || !g_ctx) {
        LOGW("nativeGenerateStream skipped: model not loaded");
        set_last_error("model not loaded", false);
        return;
    }
    if (prompt.empty()) {
        LOGW("nativeGenerateStream skipped: prompt is empty");
        set_last_error("prompt is empty", false);
        return;
    }

    const llama_vocab* vocab = llama_model_get_vocab(g_model);
    if (!vocab) {
        LOGE("Model has no vocabulary");
        set_last_error("model has no vocabulary", false);
        return;
    }

    const auto t_start = std::chrono::steady_clock::now();
    pin_current_thread_to_big_cores();

    // Avoid double BOS if the prompt already starts with an explicit BOS marker.
    const bool has_explicit_bos =
        prompt.rfind("<|startoftext|>", 0) == 0 ||
        prompt.rfind("<|begin_of_text|>", 0) == 0 ||
        prompt.rfind("<s>", 0) == 0;
    const bool add_special = !has_explicit_bos;

    // First pass sizes the token buffer; parse_special recognizes ChatML & <think> markers.
    const int32_t needed = -llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        nullptr,
        0,
        add_special,
        true
    );
    if (needed <= 0) {
        LOGE("Tokenization failed for prompt (needed=%d)", needed);
        set_last_error("prompt tokenize failed", false);
        return;
    }

    std::vector<llama_token> tokens(static_cast<size_t>(needed));
    const int32_t actual = llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        add_special,
        true
    );
    if (actual < 0) {
        LOGE("Tokenization second pass failed (%d)", actual);
        set_last_error("prompt tokenize failed", false);
        return;
    }
    tokens.resize(static_cast<size_t>(actual));
    const int32_t raw_prompt_tokens = actual;
    LOGI("Prompt tokenized: raw_prompt_tokens=%d, add_special=%d, bos_id=%d, first_tok=%d",
         raw_prompt_tokens,
         add_special ? 1 : 0,
         static_cast<int32_t>(llama_vocab_bos(vocab)),
         tokens.empty() ? -1 : static_cast<int32_t>(tokens[0]));
    LOGI("Formatted prompt:\n%s", prompt.c_str());
    const std::string prompt_token_debug = build_prompt_token_preview(vocab, tokens);
    LOGI("Prompt token preview:\n%s", prompt_token_debug.c_str());

    const int32_t n_ctx = static_cast<int32_t>(llama_n_ctx(g_ctx));
    const int32_t max_prompt = std::max(64, n_ctx - 128);
    if (static_cast<int32_t>(tokens.size()) > max_prompt) {
        const size_t drop = tokens.size() - static_cast<size_t>(max_prompt);
        tokens.erase(tokens.begin(), tokens.begin() + static_cast<ptrdiff_t>(drop));
        LOGW("Prompt truncated to fit context window (%d tokens)", max_prompt);
    }

    // Reuse the matching KV-cache prefix (system prompt + recent turns).
    size_t common_prefix = 0;
    const size_t max_common = std::min(g_cached_tokens.size(), tokens.size());
    while (common_prefix < max_common && g_cached_tokens[common_prefix] == tokens[common_prefix]) {
        ++common_prefix;
    }
    if (common_prefix == tokens.size() && common_prefix > 0) {
        // Always evaluate at least one token so fresh logits exist at the end.
        --common_prefix;
    }

    llama_memory_t mem = llama_get_memory(g_ctx);
    if (common_prefix == 0) {
        llama_memory_clear(mem, true);
    } else if (common_prefix < g_cached_tokens.size()) {
        if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(common_prefix), -1)) {
            LOGW("Partial KV trim failed; clearing KV cache");
            common_prefix = 0;
            llama_memory_clear(mem, true);
        }
    }

    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(g_ctx));
    const int32_t prompt_eval_count = static_cast<int32_t>(tokens.size() - common_prefix);
    for (size_t offset = common_prefix; offset < tokens.size(); offset += static_cast<size_t>(n_batch)) {
        if (g_stop_requested.load()) {
            reset_kv_cache_locked();
            set_last_error("", true);
            return;
        }
        const int32_t chunk = static_cast<int32_t>(
            std::min(static_cast<size_t>(n_batch), tokens.size() - offset)
        );
        llama_batch batch = llama_batch_get_one(tokens.data() + offset, chunk);
        const int rc = llama_decode(g_ctx, batch);
        if (rc != 0) {
            LOGE("Prompt prefill llama_decode failed (rc=%d)", rc);
            reset_kv_cache_locked();
            set_last_error("prompt prefill llama_decode failed (rc=" + std::to_string(rc) + ")", false);
            return;
        }
    }
    g_cached_tokens = tokens;

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler* sampler = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(kTopK));
    llama_sampler_chain_add(
        sampler,
        llama_sampler_init_penalties(
            llama_vocab_n_tokens(vocab),
            kRepeatLastN,
            kRepeatPenalty,
            0.0f,
            0.0f
        )
    );
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(kTopP, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(kTemp));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(42u));

    const int32_t limit = max_tokens > 0 ? std::min<int32_t>(max_tokens, 2048) : 192;
    const int32_t remaining = std::max(0, n_ctx - static_cast<int32_t>(tokens.size()));
    const int32_t steps = std::min(limit, remaining);

    std::string pending_utf8;
    std::string generated_total;
    size_t emitted_bytes = 0;

    bool got_first_token = false;
    auto t_first_token = t_start;
    auto t_last_token = t_start;
    int32_t gen_tokens = 0;

    bool decode_failed = false;
    std::string run_error;
    std::string stop_reason = "max_tokens";

    if (steps <= 0) {
        run_error = "context limit reached before generation";
        stop_reason = "context_limit";
    }

    for (int32_t step = 0; step < steps; ++step) {
        if (g_stop_requested.load()) {
            stop_reason = "cancelled";
            break;
        }

        llama_token next = llama_sampler_sample(sampler, g_ctx, -1);
        llama_sampler_accept(sampler, next);

        const auto t_now = std::chrono::steady_clock::now();
        if (!got_first_token) {
            t_first_token = t_now;
            t_last_token = t_now;
            got_first_token = true;
        } else {
            t_last_token = t_now;
        }

        if (llama_vocab_is_eog(vocab, next)) {
            const std::string eog_piece = token_to_piece_str(vocab, next, true);
            stop_reason = "eog token=" + std::to_string(next) + " ('" + eog_piece + "') at step " + std::to_string(step);
            LOGI("Stopping on %s", stop_reason.c_str());
            break;
        }

        // Preserve special tool markers (<|tool_call_start|>, <|tool_call_end|>, etc.)
        // while still stopping cleanly on chat stop tokens and suppressing stray control tokens.
        const std::string piece = token_to_piece_str(vocab, next, true);
        if (!piece.empty()) {
            if (is_stop_token_text(piece)) {
                stop_reason = "stop_token '" + piece + "' at step " + std::to_string(step);
                LOGI("Stopping on %s", stop_reason.c_str());
                break;
            }
            const bool is_ctrl = llama_vocab_is_control(vocab, next);
            const bool keep_piece = !is_ctrl || is_preserved_special_token(piece);
            if (!keep_piece) {
                if (piece == "<|im_start|>") {
                    stop_reason = "unexpected <|im_start|> at step " + std::to_string(step);
                    LOGW("Stopping on %s", stop_reason.c_str());
                    break;
                }
                LOGI("Skipping non-tool control token id=%d ('%s') at step %d",
                     static_cast<int32_t>(next), piece.c_str(), step);
            } else {
                generated_total.append(piece);
                const size_t stop_pos = find_stop_string(generated_total);
                if (stop_pos != std::string::npos) {
                    if (stop_pos > emitted_bytes) {
                        pending_utf8.append(
                            generated_total.data() + emitted_bytes,
                            stop_pos - emitted_bytes
                        );
                        emit_complete_utf8(env, callback, on_token, pending_utf8, true);
                        emitted_bytes = stop_pos;
                    }
                    stop_reason = "stop_string at step " + std::to_string(step);
                    break;
                }
                // Hold back the tail that could be the prefix of a stop string (<|endoftext|> = 13 bytes).
                constexpr size_t kGuardBytes = 13;
                const size_t safe_end = generated_total.size() > kGuardBytes
                    ? generated_total.size() - kGuardBytes
                    : 0;
                if (safe_end > emitted_bytes) {
                    pending_utf8.append(
                        generated_total.data() + emitted_bytes,
                        safe_end - emitted_bytes
                    );
                    emit_complete_utf8(env, callback, on_token, pending_utf8, false);
                    emitted_bytes = safe_end;
                }
            }
        }

        ++gen_tokens;
        if (g_stop_requested.load()) {
            stop_reason = "cancelled";
            break;
        }

        llama_batch batch = llama_batch_get_one(&next, 1);
        const int rc = llama_decode(g_ctx, batch);
        if (rc != 0) {
            LOGE("Generation llama_decode failed at step %d (rc=%d)", step, rc);
            reset_kv_cache_locked();
            decode_failed = true;
            stop_reason = "decode_error rc=" + std::to_string(rc);
            run_error = "generation llama_decode failed at step " + std::to_string(step) +
                " (rc=" + std::to_string(rc) + ")";
            break;
        }
        g_cached_tokens.push_back(next);
    }

    const bool cancelled = g_stop_requested.load();
    if (cancelled) {
        stop_reason = "cancelled";
        // Clear KV cache after an aborted turn so the next turn starts cleanly.
        reset_kv_cache_locked();
    } else if (!decode_failed && gen_tokens == 0 && run_error.empty()) {
        run_error = "0 tokens generated (" + stop_reason + ", raw_prompt_tokens=" +
            std::to_string(raw_prompt_tokens) + ")";
    }

    if (!cancelled && emitted_bytes < generated_total.size()) {
        const size_t stop_pos = find_stop_string(generated_total);
        const size_t final_end = stop_pos != std::string::npos ? stop_pos : generated_total.size();
        if (final_end > emitted_bytes) {
            pending_utf8.append(
                generated_total.data() + emitted_bytes,
                final_end - emitted_bytes
            );
        }
        if (!pending_utf8.empty()) {
            emit_complete_utf8(env, callback, on_token, pending_utf8, true);
        }
    }

    const double ttft_ms = got_first_token
        ? std::chrono::duration<double, std::milli>(t_first_token - t_start).count()
        : 0.0;
    const double pp_tok_per_s = (prompt_eval_count > 0 && ttft_ms > 0.0)
        ? (static_cast<double>(prompt_eval_count) * 1000.0 / ttft_ms)
        : 0.0;
    // Pure decode throughput: (generated_tokens - 1) / (last_token_time - first_token_time).
    const double decode_ms = got_first_token
        ? std::chrono::duration<double, std::milli>(t_last_token - t_first_token).count()
        : 0.0;
    const double tok_per_s = (gen_tokens > 1 && decode_ms > 0.0)
        ? (static_cast<double>(gen_tokens - 1) * 1000.0 / decode_ms)
        : 0.0;

    store_metrics(
        ttft_ms,
        pp_tok_per_s,
        tok_per_s,
        gen_tokens,
        static_cast<int32_t>(common_prefix),
        prompt_eval_count,
        raw_prompt_tokens,
        g_active_threads,
        cancelled,
        run_error,
        stop_reason,
        prompt_token_debug
    );
    LOGI("Metrics: TTFT=%.1f ms (pp=%.2f tok/s), decode=%.2f tok/s (%d tok in %.1f ms, raw_prompt_tok=%d, threads=%d, kv_reused=%zu, prompt_eval=%d, cancelled=%d, stop=%s, err=%s)",
         ttft_ms, pp_tok_per_s, tok_per_s, gen_tokens, decode_ms, raw_prompt_tokens, g_active_threads, common_prefix, prompt_eval_count, cancelled, stop_reason.c_str(), run_error.c_str());

    llama_sampler_free(sampler);
}

extern "C" JNIEXPORT void JNICALL
Java_com_maddy_control_MaddyLlmEngine_nativeSetThreads(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jint threads
) {
    const int32_t n_threads = threads > 0 ? std::min<int32_t>(threads, 8) : kDefaultThreads;
    std::lock_guard<std::mutex> lock(g_mutex);
    g_active_threads = n_threads;
    if (g_ctx) {
        llama_set_n_threads(g_ctx, n_threads, n_threads);
    }
    LOGI("Set llama.cpp threads=%d", n_threads);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_maddy_control_MaddyLlmEngine_nativeGetLastMetrics(JNIEnv* env, jobject /*thiz*/) {
    double ttft_ms;
    double pp_tok_per_s;
    double tok_per_s;
    int32_t gen_tokens;
    int32_t prefix_reused;
    int32_t prompt_eval;
    int32_t raw_prompt_tokens;
    int32_t threads;
    bool cancelled;
    std::string error;
    std::string stop_reason;
    std::string prompt_token_debug;
    {
        std::lock_guard<std::mutex> lock(g_metrics_mutex);
        ttft_ms = g_last_ttft_ms;
        pp_tok_per_s = g_last_pp_tok_per_s;
        tok_per_s = g_last_tok_per_s;
        gen_tokens = g_last_gen_tokens;
        prefix_reused = g_last_prefix_reused;
        prompt_eval = g_last_prompt_eval;
        raw_prompt_tokens = g_last_raw_prompt_tokens;
        threads = g_active_threads;
        cancelled = g_last_cancelled;
        error = g_last_error;
        stop_reason = g_last_stop_reason;
        prompt_token_debug = g_last_prompt_token_debug;
    }
    const std::string escaped_error = json_escape(error);
    const std::string escaped_stop = json_escape(stop_reason);
    const std::string escaped_token_debug = json_escape(prompt_token_debug);
    char header[256];
    std::snprintf(
        header,
        sizeof(header),
        "{\"ttft_ms\":%.1f,\"pp_tok_per_s\":%.2f,\"tok_per_s\":%.2f,\"tokens\":%d,\"prefix_reused\":%d,\"prompt_eval\":%d,\"raw_prompt_tokens\":%d,\"threads\":%d,\"cancelled\":%s,",
        ttft_ms,
        pp_tok_per_s,
        tok_per_s,
        gen_tokens,
        prefix_reused,
        prompt_eval,
        raw_prompt_tokens,
        threads,
        cancelled ? "true" : "false"
    );
    std::string json(header);
    json += "\"error\":\"" + escaped_error + "\",\"stop_reason\":\"" + escaped_stop +
        "\",\"prompt_token_debug\":\"" + escaped_token_debug + "\"}";
    return env->NewStringUTF(json.c_str());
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
