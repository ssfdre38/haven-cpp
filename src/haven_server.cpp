#include "haven/haven_engine.h"
#include "haven/haven_mlx.h"
#include "haven/haven_cluster.h"
#include "haven/haven_json.h"
#include "haven/haven_reasoning.h"
#include "haven/haven_tpu_pjrt.h"
#include "haven/haven_tpu_gemma4.h"
#include "haven/haven_tpu_scheduler.h"
#include "haven/haven_cuda.h"
#include "haven/haven_vulkan.h"
#include "haven/haven_intelligence.h"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <set>
#include <thread>
#include <sstream>
#include <chrono>
#include <filesystem>
#include <charconv>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <cstdlib>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winsock2.h>
#include <ws2tcpip.h>
#include <psapi.h>
typedef SOCKET socket_t;
#define HAVEN_INVALID_SOCKET INVALID_SOCKET
#else
#include <sys/socket.h>
#include <sys/select.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <csignal>
typedef int socket_t;
#define HAVEN_INVALID_SOCKET (-1)
#define closesocket close
#endif

namespace haven {

struct TpuServerOptions {
    bool enable_onchip = false;
    bool enable_cuda_native = false;
    bool enable_vulkan_native = false;
    bool host_resident_pleias = false;
    bool force_cuda_pjrt = false;
    bool exact_math = false;
    bool use_int8 = true;
    bool use_int4 = false;
    bool use_fp8_kv = false;
    bool use_onchip_embeddings = true;
    bool use_onchip_argmax = false; // true = 4B/slot on-chip argmax for max multi-tenant throughput
    int num_replicas = 0; // 0 = auto (max power-of-2 <= addressable TPU/GPU chips, capped at 8)
    int batch_size = 1;   // 1 = interactive w/ prefix cache; 2..256 = multi-tenant continuous batching
    int max_seq_len = 2048;
    std::string libtpu_path = "";
    std::string pjrt_cache_dir = "";
    std::string default_persona = "none"; // "none" = clean stock/in-weight identity; "aura" = Sanctuary Aura system prompt
    std::string hmb_path = ""; // Optional shared 64-bit HMB vault path (default: wwwroot/aura_vault.hmb)
    bool disable_plugins = false; // --no-plugins / --sandbox: skip DLL plugin discovery & hard-block tool/MCP execution
    bool disable_cluster = false; // --no-cluster / --sandbox: disable cluster transport socket
    std::vector<std::string> allowed_origins;
};

class HavenMicroServer {
public:
    HavenMicroServer(int port = 11436, const std::string& model_path = "",
                     bool is_cluster_worker = false,
                     const std::string& cluster_join_target = "",
                     uint16_t cluster_port = 0,
                     const std::string& cluster_token = "",
                     uint32_t cluster_node_id = 0,
                     const std::string& bind_host = "127.0.0.1",
                     const std::string& api_key = "",
                     const TpuServerOptions& tpu_opts = {})
        : port_(port), bind_host_(bind_host.empty() ? "127.0.0.1" : bind_host),
          api_key_(api_key), tpu_opts_(tpu_opts), running_(false), model_loaded_(false)
    {
#ifdef _WIN32
        WSADATA wsa;
        WSAStartup(MAKEWORD(2, 2), &wsa);
#endif
        // Initialize 64-bit Haven Memory Bank (.hmb)
        hmb_vault_path_ = tpu_opts_.hmb_path;
        if (hmb_vault_path_.empty()) {
            if (const char* env_hmb = std::getenv("HAVEN_HMB_PATH"); env_hmb && *env_hmb) {
                hmb_vault_path_ = env_hmb;
            }
        }
        if (hmb_vault_path_.empty()) {
            hmb_vault_path_ = "wwwroot/aura_vault.hmb";
        }
        std::string json_path = "wwwroot/memories.json";

        if (std::filesystem::exists(hmb_vault_path_)) {
            haven_engine_.load_memories(hmb_vault_path_);
            std::cout << "[HavenServer] Loaded 64-bit HMB Vault: " << hmb_vault_path_ << "\n" << std::flush;
        } else if (std::filesystem::exists(json_path)) {
            std::cout << "[HavenServer] Migrating memories.json -> 64-bit Haven Memory Bank (" << hmb_vault_path_ << ")...\n" << std::flush;
            haven_engine_.load_memories(json_path);
            haven_engine_.save_memories(hmb_vault_path_);
        } else {
            haven_engine_.get_memory_engine().initialize_sovereign_anchors();
            haven_engine_.save_memories(hmb_vault_path_);
            haven_engine_.save_memories(json_path);
        }

        std::string path_to_load = model_path;
        load_persona();
        load_custom_personas();
        load_model_dirs();
        load_runtime_settings();
        if (tpu_opts_.default_persona == "aura") {
            apply_aura_persona_defaults();
            suppress_markdown_asterisks_ = true;
            default_enable_tools_ = !tpu_opts_.disable_plugins;
        }
        if (tpu_opts_.disable_plugins) {
            haven_engine_.set_plugins_enabled(false);
            default_enable_tools_ = false;
            std::cout << "[HavenServer] Sandbox mode: sovereign plugins & tool execution disabled (--no-plugins).\n" << std::flush;
        }
        if (path_to_load.empty() && !saved_model_path_.empty()) {
            std::error_code ec;
            if (std::filesystem::exists(saved_model_path_, ec) && !std::filesystem::is_directory(saved_model_path_, ec)) {
                path_to_load = saved_model_path_;
            }
        }
        if (path_to_load.empty()) {
            static constexpr const char* kDefaultModelCandidates[] = {
                "C:\\Users\\admin\\gemma4-turbo-family\\gemma4.5-e4b-iq4xs.gguf",
                "C:\\Users\\admin\\gemma4-turbo-family\\gemma-4-12B-it-IQ4_XS.gguf",
                "C:\\Users\\admin\\gemma4-turbo-family\\haven-chat-v5.0.gguf"
            };
            std::error_code ec;
            for (const char* cand : kDefaultModelCandidates) {
                if (std::filesystem::exists(cand, ec)) {
                    path_to_load = cand;
                    break;
                }
            }
        }
        if (tpu_opts_.exact_math) {
            saved_exact_mask_ = HavenEngine::EXACT_ALL;
            haven_engine_.set_exact_math(true);
        }
        if (!path_to_load.empty()) {
            std::string err;
            load_model_internal(path_to_load, err);
        }
        refresh_status_snapshot();

        if (tpu_opts_.disable_cluster) {
            std::cout << "[HavenServer] Cluster transport disabled (--no-cluster).\n" << std::flush;
        } else if (is_cluster_worker) {
            uint16_t worker_port = cluster_port != 0 ? cluster_port : (uint16_t)(port_ + 3);
            if (cluster_port == 0 && worker_port == 11440) {
                worker_port = 11443; // Avoid colliding with haven-voice-server's default port (11440)
            }
            uint32_t n_id = cluster_node_id != 0 ? cluster_node_id : 1;
            cluster_node_.init_worker_with_token(n_id, worker_port, cluster_join_target, cluster_port, cluster_token);
        } else {
            uint16_t coord_port = cluster_port != 0 ? cluster_port : (uint16_t)(port_ + 2);
            if (cluster_port == 0 && coord_port == 11440) {
                coord_port = 11442; // Avoid colliding with haven-voice-server's default port (11440)
            }
            // Zero-trust default: always enforce a 256-bit pairing token on the cluster coordinator
            std::string active_token = cluster_token.empty()
                ? HavenSecurity::generate_cluster_token()
                : cluster_token;
            cluster_node_.set_cluster_token(active_token);
            cluster_node_.init_coordinator(coord_port, 32);
            std::cout << "🔒 [HavenServer] Sovereign Cluster Invite URI: " << cluster_node_.generate_invite_uri() << "\n" << std::flush;
        }
    }

    ~HavenMicroServer() {
        stop();
        tpu_scheduler_.stop();
        tpu_gemma4_.shutdown();
        tpu_backend_.shutdown();
        cuda_engine_.shutdown();
        vulkan_engine_.shutdown();
#ifdef _WIN32
        WSACleanup();
#endif
    }

    void start() {
        running_ = true;
        server_thread_ = std::thread(&HavenMicroServer::run, this);
    }

    void stop() {
        running_ = false;
#ifdef _WIN32
        if (server_fd_ != INVALID_SOCKET) {
            closesocket(server_fd_);
            server_fd_ = INVALID_SOCKET;
        }
#else
        if (server_fd_ >= 0) {
            close(server_fd_);
            server_fd_ = -1;
        }
#endif
        if (server_thread_.joinable()) {
            server_thread_.join();
        }
        // Wait for any in-flight detached client handlers to finish before member teardown
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (active_clients_.load(std::memory_order_acquire) > 0 &&
               std::chrono::steady_clock::now() < wait_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

private:
    int port_;
    std::string bind_host_;
    std::string api_key_;
    TpuServerOptions tpu_opts_;
    std::string hmb_vault_path_ = "wwwroot/aura_vault.hmb";
#ifdef _WIN32
    SOCKET server_fd_ = INVALID_SOCKET;
#else
    int server_fd_ = -1;
#endif
    std::atomic<bool> running_{false};
    std::atomic<size_t> active_clients_{0};
    std::thread server_thread_;
    HavenEngine haven_engine_;
    HavenClusterNode cluster_node_;
    HavenMLXEngine mlx_engine_;
    HavenTpuPjrtBackend tpu_backend_;
    HavenTpuGemma4Engine tpu_gemma4_;
    TpuContinuousBatchScheduler tpu_scheduler_;
    HavenCudaEngine cuda_engine_;
    HavenVulkanEngine vulkan_engine_;
    HavenModuleLoader module_loader_;
    ExecutionPlan active_plan_;
    bool has_active_plan_ = false;
    bool is_mlx_active_ = false;
    bool tpu_onchip_active_ = false;
    bool cuda_native_active_ = false;
    bool vulkan_native_active_ = false;
    std::atomic<bool> tpu_scheduler_active_{false};
    std::mutex engine_mutex_;
    struct StatusSnapshot {
        bool model_loaded = false;
        bool cuda_active = false;
        bool vulkan_active = false;
        bool tpu_active = false;
        bool mlx_active = false;
        bool vision_active = false;
        int tpu_slots = 1;
        int tpu_reps = 0;
        int tpu_batch_cap = 0;
        bool tpu_i8 = false;
        bool tpu_onchip_emb = false;
        double tpu_hbm_gb = 0.0;
        double tpu_last_ms = 0.0;
        std::string tpu_platform;
        size_t memory_count = 0;
        std::string default_persona = "none";
        std::string current_model_name;
        std::string current_model_path;
        uintmax_t mlx_total_bytes = 0;
        std::string mlx_size_formatted = "0 B";
        std::vector<std::string> model_search_dirs;
        std::string cached_settings_json = "{}";
        std::string cached_intelligence_json = "{\"loaded\":false,\"message\":\"No model profiled yet.\"}";
        std::string cached_personas_json = "{\"ok\":true,\"active_persona_id\":\"none\",\"personas\":[]}";
    };
    mutable std::mutex status_mtx_;
    StatusSnapshot status_snap_;
    std::atomic<bool> inference_busy_{false};

    // Refresh lightweight read-only snapshot (always called from ctor or while holding engine_mutex_)
    // so /health, /api/telemetry, /v1/models, /api/settings (GET), /api/personas (GET), /api/intelligence,
    // and /api/memories/stats respond in <1ms even during long CPU/GPU token generation.
    void refresh_status_snapshot() {
        StatusSnapshot snap;
        snap.model_loaded = model_loaded_;
        snap.cuda_active = cuda_native_active_;
        snap.vulkan_active = vulkan_native_active_;
        snap.tpu_active = tpu_onchip_active_;
        snap.mlx_active = is_mlx_active_;
        snap.vision_active = haven_engine_.has_vision();
        if (snap.tpu_active) {
            const auto& tc = tpu_gemma4_.get_config();
            const auto& tm = tpu_gemma4_.get_metrics();
            snap.tpu_slots = tc.batch_size;
            snap.tpu_reps = tc.num_replicas;
            snap.tpu_batch_cap = tc.batch_size;
            snap.tpu_i8 = tc.use_int8_weights;
            snap.tpu_onchip_emb = tc.use_onchip_embeddings;
            snap.tpu_hbm_gb = static_cast<double>(tm.total_hbm_weight_bytes) / (1024.0 * 1024.0 * 1024.0);
            snap.tpu_last_ms = tm.last_exec_ms;
            snap.tpu_platform = tpu_backend_.get_platform_name();
        }
        snap.memory_count = haven_engine_.get_memory_engine().get_all_memories().size();
        snap.default_persona = tpu_opts_.default_persona;
        snap.current_model_name = current_model_name_;
        snap.current_model_path = current_model_path_;
        if (snap.mlx_active) {
            snap.mlx_total_bytes = mlx_engine_.get_metadata().total_bytes;
            snap.mlx_size_formatted = mlx_engine_.get_metadata().size_formatted;
        }
        snap.model_search_dirs = model_search_dirs_;
        snap.cached_settings_json = build_settings_json();
        snap.cached_intelligence_json = has_active_plan_
            ? HavenModelIntelligence::to_json(active_plan_, module_loader_.get_active_module_ids())
            : "{\"loaded\":false,\"message\":\"No model profiled yet.\"}";
        snap.cached_personas_json = build_personas_json();

        std::lock_guard<std::mutex> slk(status_mtx_);
        status_snap_ = std::move(snap);
    }
    std::vector<uint32_t> cached_tokens_;
    std::vector<uint64_t> cached_token_sigs_;
    struct CachedVisionEntry {
        uint64_t hash = 0;
        int max_soft_tokens = 280;
        std::shared_ptr<EncodedVisionImage> encoded;
    };
    std::vector<CachedVisionEntry> vision_cache_;
    bool model_loaded_;

    std::string current_model_name_ = "";
    std::string current_model_path_ = "";
    std::string saved_model_path_ = "";
    std::string active_persona_id_ = "";
    struct CustomPersonaProfile {
        std::string id;
        std::string name;
        std::string badge;
        std::string system_prompt;
        std::string greeting;
        bool think = false;
        bool enable_tools = false;
        bool suppress_asterisks = false;
    };
    std::vector<CustomPersonaProfile> custom_personas_;
    int64_t sampler_seed_ = -1;
    uint32_t saved_exact_mask_ = HavenEngine::EXACT_NONE;
    bool saved_speculative_enabled_ = false;
    float saved_yarn_scale_ = 1.0f;
    float saved_kv_pruning_threshold_ = 0.035f;
    bool suppress_markdown_asterisks_ = false;
    bool default_think_ = false;
    bool default_enable_tools_ = false;
    int default_max_tokens_ = 512;
    int default_max_soft_tokens_ = 280;
    bool inject_vault_memories_ = false;
    bool user_settings_loaded_ = false;
    std::vector<std::string> model_search_dirs_ = {
        "C:\\Users\\admin\\gemma4-turbo-family",
        "models",
        "."
    };

    static void close_socket(socket_t s) {
#ifdef _WIN32
        closesocket(s);
#else
        close(s);
#endif
    }

    static bool is_safe_model_token(const std::string& name) {
        if (name.empty() || name.size() > 260) return false;
        if (name.find("..") != std::string::npos ||
            name.find('/') != std::string::npos ||
            name.find('\\') != std::string::npos ||
            name.find(':') != std::string::npos ||
            name.find('\0') != std::string::npos) {
            return false;
        }
        return true;
    }

    static bool resolve_safe_path(const std::filesystem::path& base_dir, const std::string& clean_rel, std::string& out_path) {
        std::error_code ec;
        std::filesystem::path root_dir = std::filesystem::weakly_canonical(base_dir, ec);
        if (ec) return false;
        std::filesystem::path target = std::filesystem::weakly_canonical(root_dir / clean_rel, ec);
        if (ec) return false;

        std::string root_str = root_dir.string();
        std::string target_str = target.string();
        while (root_str.size() > 1 && (root_str.back() == '\\' || root_str.back() == '/')) {
            root_str.pop_back();
        }
        if (target_str.size() <= root_str.size()) return false;
        if (target_str.compare(0, root_str.size(), root_str) != 0) return false;
        char sep = target_str[root_str.size()];
        if (sep != '\\' && sep != '/') return false;
        out_path = target_str;
        return true;
    }

    static std::string to_lower_ascii(std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    static std::string trim_ows(const std::string& s) {
        size_t f = s.find_first_not_of(" \t\r\n");
        if (f == std::string::npos) return "";
        size_t l = s.find_last_not_of(" \t\r\n");
        return s.substr(f, l - f + 1);
    }

    static std::string get_http_header(const std::string& raw_headers, const std::string& target_lower, size_t* match_count = nullptr) {
        if (match_count) *match_count = 0;
        std::string first_val;
        size_t line_start = raw_headers.find("\r\n");
        if (line_start == std::string::npos) return "";
        line_start += 2;
        while (line_start < raw_headers.size()) {
            size_t line_end = raw_headers.find("\r\n", line_start);
            if (line_end == std::string::npos) line_end = raw_headers.size();
            if (line_end == line_start) break;
            size_t colon = raw_headers.find(':', line_start);
            if (colon != std::string::npos && colon < line_end) {
                std::string key = to_lower_ascii(trim_ows(raw_headers.substr(line_start, colon - line_start)));
                if (key == target_lower) {
                    if (match_count) (*match_count)++;
                    if (first_val.empty()) {
                        first_val = trim_ows(raw_headers.substr(colon + 1, line_end - colon - 1));
                    }
                }
            }
            if (line_end >= raw_headers.size()) break;
            line_start = line_end + 2;
        }
        return first_val;
    }

    static std::string normalize_dir_key(const std::string& p) {
        std::error_code ec;
        std::filesystem::path raw(p);
        std::filesystem::path can = std::filesystem::weakly_canonical(raw, ec);
        std::string s = (ec ? raw.lexically_normal().string() : can.string());
        while (s.size() > 1 && (s.back() == '\\' || s.back() == '/') &&
               !(s.size() == 3 && s[1] == ':')) {
            s.pop_back();
        }
#ifdef _WIN32
        std::replace(s.begin(), s.end(), '/', '\\');
        s = to_lower_ascii(s);
#endif
        return s;
    }

    static bool paths_refer_same_dir(const std::string& a, const std::string& b) {
        if (a == b) return true;
        std::error_code ec1, ec2;
        if (std::filesystem::exists(a, ec1) && std::filesystem::exists(b, ec2)) {
            std::error_code ec3;
            if (std::filesystem::equivalent(a, b, ec3) && !ec3) return true;
        }
        return normalize_dir_key(a) == normalize_dir_key(b);
    }

    static bool is_loopback_host_header(const std::string& host_hdr) {
        if (host_hdr.empty()) return true; // HTTP/1.0 health checks
        std::string h = to_lower_ascii(host_hdr);
        if (h.starts_with("[::1]")) {
            return h.size() == 5 || h[5] == ':';
        }
        size_t colon = h.find(':');
        std::string hostname = (colon != std::string::npos) ? h.substr(0, colon) : h;
        return (hostname == "127.0.0.1" || hostname == "localhost");
    }

    bool is_host_header_allowed(const std::string& host_hdr) const {
        const std::string bind_l = to_lower_ascii(bind_host_);
        if (bind_l == "127.0.0.1" || bind_l == "localhost") {
            return is_loopback_host_header(host_hdr);
        }
        if (host_hdr.empty()) return true;
        for (unsigned char c : host_hdr) {
            if (c <= 0x20 || c == '/' || c == '\\' || c == '@') return false;
        }
        if (bind_l == "0.0.0.0" || bind_l == "*") return true;
        std::string h = to_lower_ascii(host_hdr);
        std::string hostname = h;
        if (h.starts_with("[")) {
            size_t rb = h.find(']');
            if (rb == std::string::npos) return false;
            hostname = h.substr(1, rb - 1);
        } else {
            size_t colon = h.find(':');
            if (colon != std::string::npos) hostname = h.substr(0, colon);
        }
        return hostname == bind_l || is_loopback_host_header(host_hdr);
    }

    bool is_trusted_origin(const std::string& origin, const std::string& host_hdr = "") const {
        if (origin.empty()) return true;
        const std::string o = to_lower_ascii(origin);
        const std::string port_str = std::to_string(port_);
        auto check_prefix = [&](const char* prefix, bool is_https) -> bool {
            size_t plen = std::strlen(prefix);
            if (o.size() < plen || o.compare(0, plen, prefix) != 0) return false;
            if (o.size() == plen) {
                return (!is_https && port_ == 80) || (is_https && port_ == 443);
            }
            if (o[plen] == ':') {
                return o.compare(plen + 1, std::string::npos, port_str) == 0;
            }
            return false;
        };
        if (check_prefix("http://127.0.0.1", false) ||
            check_prefix("https://127.0.0.1", true) ||
            check_prefix("http://localhost", false) ||
            check_prefix("https://localhost", true) ||
            check_prefix("http://[::1]", false) ||
            check_prefix("https://[::1]", true)) {
            return true;
        }
        for (const auto& allowed : tpu_opts_.allowed_origins) {
            if (!allowed.empty() && o == to_lower_ascii(allowed)) return true;
        }
        // When explicitly bound non-loopback (e.g., NetBird IP or 0.0.0.0), permit strict same-origin only.
        const std::string bind_l = to_lower_ascii(bind_host_);
        if (bind_l != "127.0.0.1" && bind_l != "localhost" && bind_l != "::1" && !host_hdr.empty() &&
            is_host_header_allowed(host_hdr)) {
            std::string auth;
            bool is_https = false;
            if (o.starts_with("http://")) auth = o.substr(7);
            else if (o.starts_with("https://")) { auth = o.substr(8); is_https = true; }
            else return false;
            if (auth.find_first_of("/?#\\@ ") != std::string::npos) return false;
            const std::string h = to_lower_ascii(host_hdr);
            if (auth == h) return true;
            if (h.find(':') == std::string::npos &&
                auth == (h + ":" + std::to_string(is_https ? 443 : 80))) {
                return true;
            }
        }
        return false;
    }

    std::string build_cors_headers(const std::string& origin, const std::string& host_hdr = "") const {
        if (!origin.empty() && is_trusted_origin(origin, host_hdr)) {
            return "Access-Control-Allow-Origin: " + origin + "\r\nVary: Origin\r\n";
        }
        return "";
    }

    static bool is_api_endpoint_path(const std::string& p) {
        return p.starts_with("/api/") ||
               p.starts_with("/v1/") ||
               p == "/completion" ||
               p == "/props" || p.starts_with("/props?") ||
               p == "/slots" || p.starts_with("/slots?");
    }

    bool validate_http_access(socket_t sock, const std::string& method, const std::string& path,
                              const std::string& host_hdr, const std::string& origin_hdr,
                              const std::string& auth_hdr, const std::string& cors_hdr) const {
        if (!is_host_header_allowed(host_hdr)) {
            send_http_response(sock, "403 Forbidden", "application/json; charset=utf-8",
                               "{\"ok\":false,\"error\":\"Forbidden Host header\"}");
            close_socket(sock);
            return false;
        }
        const bool api_route = is_api_endpoint_path(path);
        if (method != "OPTIONS" && api_route && !origin_hdr.empty() && !is_trusted_origin(origin_hdr, host_hdr)) {
            send_http_response(sock, "403 Forbidden", "application/json; charset=utf-8",
                               "{\"ok\":false,\"error\":\"Cross-origin API access blocked\"}");
            close_socket(sock);
            return false;
        }
        if (method != "OPTIONS" && api_route && !api_key_.empty()) {
            bool auth_ok = false;
            if (auth_hdr.size() > 7 && to_lower_ascii(auth_hdr.substr(0, 7)) == "bearer ") {
                auth_ok = HavenSecurity::constant_time_verify(auth_hdr.substr(7), api_key_);
            }
            if (!auth_ok) {
                std::string unauth_body = "{\"ok\":false,\"error\":\"Unauthorized: valid Bearer token required\"}";
                std::string resp = "HTTP/1.1 401 Unauthorized\r\n"
                                   "Content-Type: application/json; charset=utf-8\r\n"
                                   "WWW-Authenticate: Bearer\r\n"
                                   + cors_hdr +
                                   "Connection: close\r\n"
                                   "Content-Length: " + std::to_string(unauth_body.length()) + "\r\n\r\n"
                                   + unauth_body;
                send_all(sock, resp.c_str(), static_cast<int>(resp.length()));
                close_socket(sock);
                return false;
            }
        }
        return true;
    }

    static void send_http_response(socket_t sock, const std::string& status, const std::string& content_type,
                                   const std::string& body, const std::string& cors_hdr = "") {
        std::string resp = "HTTP/1.1 " + status + "\r\n"
                           "Content-Type: " + content_type + "\r\n"
                           "X-Content-Type-Options: nosniff\r\n"
                           "X-Frame-Options: SAMEORIGIN\r\n"
                           + cors_hdr +
                           "Connection: close\r\n"
                           "Content-Length: " + std::to_string(body.length()) + "\r\n\r\n"
                           + body;
        send_all(sock, resp.c_str(), static_cast<int>(resp.length()));
    }

    static std::string format_bytes(uintmax_t bytes) {
        if (bytes == 0) return "0 B";
        char buf[32];
        if (bytes >= 1024ULL * 1024 * 1024) {
            snprintf(buf, sizeof(buf), "%.2f GB", (double)bytes / (1024.0 * 1024.0 * 1024.0));
        } else if (bytes >= 1024ULL * 1024) {
            snprintf(buf, sizeof(buf), "%.1f MB", (double)bytes / (1024.0 * 1024.0));
        } else {
            snprintf(buf, sizeof(buf), "%llu B", (unsigned long long)bytes);
        }
        return std::string(buf);
    }

    static uint64_t fnv1a_hash64(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    static std::string map_gemma_role(const std::string& role) {
        if (role == "assistant") return "model";
        return role;
    }

    bool load_model_internal(const std::string& target_path, std::string& err_out) {
        std::cout << "[HavenServer] Loading Sovereign Model into Memory: " << target_path << "...\n" << std::flush;
        cached_tokens_.clear();
        cached_token_sigs_.clear();
        vision_cache_.clear();
        is_mlx_active_ = false;
        tpu_scheduler_active_.store(false, std::memory_order_release);
        tpu_scheduler_.stop();
        tpu_onchip_active_ = false;
        tpu_gemma4_.shutdown();
        cuda_native_active_ = false;
        cuda_engine_.shutdown();
        vulkan_native_active_ = false;
        vulkan_engine_.shutdown();
        mlx_engine_.unload();

        // Header-first Model Intelligence Probe & Zero-Bloat Microkernel Module Hot-Swap
        {
            ModelFingerprint fp;
            std::string probe_err;
            if (HavenModelIntelligence::probe_gguf_header(target_path, fp, probe_err)) {
                auto hw = HavenModelIntelligence::probe_hardware();
                RoutingOptions ropts;
                ropts.target_context_len = static_cast<uint32_t>(std::clamp(tpu_opts_.max_seq_len, 256, 8192));
                if (tpu_opts_.enable_cuda_native && !tpu_opts_.force_cuda_pjrt) {
                    ropts.preferred_backend = BackendKind::CUDA_NATIVE;
                } else if (tpu_opts_.enable_vulkan_native) {
                    ropts.preferred_backend = BackendKind::VULKAN_NATIVE;
                } else if (tpu_opts_.enable_onchip) {
                    ropts.preferred_backend = BackendKind::TPU_PJRT;
                }
                active_plan_ = HavenModelIntelligence::plan_execution(fp, hw, ropts);
                std::string mod_log;
                module_loader_.activate_plan(active_plan_, mod_log);
                has_active_plan_ = true;
                std::cout << "[HavenServer] 🧠 Intelligence (" << active_plan_.fingerprint.probe_time_ms << " ms): "
                          << active_plan_.selected_arch_module << " + " << active_plan_.selected_backend_module
                          << " (" << module_loader_.get_active_module_count() << " active / "
                          << active_plan_.skipped_modules.size() << " skipped) — "
                          << active_plan_.decision_reason << "\n" << std::flush;
            } else {
                has_active_plan_ = false;
            }
        }

        const SamplerParams preserved_sampler = haven_engine_.get_sampler().get_params();
        if (!haven_engine_.load_model(target_path)) {
            err_out = "Failed to load GGUF file: " + target_path;
            model_loaded_ = false;
            refresh_status_snapshot();
            return false;
        }
        haven_engine_.set_exact_projection_mask(saved_exact_mask_);
        if (tpu_opts_.exact_math) {
            haven_engine_.set_exact_math(true);
        }
        haven_engine_.set_yarn_context_scale(saved_yarn_scale_);
        haven_engine_.set_speculative_enabled(saved_speculative_enabled_);
        haven_engine_.get_kv_cache().set_pruning_threshold(saved_kv_pruning_threshold_);

        current_model_path_ = target_path;
        current_model_name_ = std::filesystem::path(target_path).filename().string();
        model_loaded_ = true;
        std::cout << "[HavenServer] ✓ Sovereign Model Loaded in-process (" << current_model_name_ << ")! Standalone generation active.\n" << std::flush;

        if (user_settings_loaded_) {
            haven_engine_.get_sampler().get_params() = preserved_sampler;
        } else {
            // Optimal initial hyperparameters prior to explicit user runtime_settings customization
            haven_engine_.get_sampler().get_params().temperature = 0.48f;
            haven_engine_.get_sampler().get_params().top_p = 0.90f;
            haven_engine_.get_sampler().get_params().top_k = 40;
            haven_engine_.get_sampler().get_params().min_p = 0.05f;
            haven_engine_.get_sampler().get_params().repetition_penalty = 1.08f;
        }
        if (sampler_seed_ >= 0) {
            haven_engine_.get_sampler().seed(static_cast<uint32_t>(sampler_seed_));
        }
        apply_asterisk_penalties(suppress_markdown_asterisks_);

        // Optional Zero-Compile-Time Native NVIDIA CUDA Backend (--gpu / --cuda, preferred over XLA PJRT when compiled!)
        if (tpu_opts_.enable_cuda_native && !tpu_opts_.force_cuda_pjrt &&
            HavenCudaEngine::is_cuda_compiled() && HavenCudaEngine::get_device_count() > 0) {
            CudaEngineConfig ccfg;
            ccfg.max_seq_len = std::clamp(tpu_opts_.max_seq_len, 256, 8192);
            if (tpu_opts_.exact_math) {
                ccfg.exact_fp32_activations = true;
                ccfg.fp32_kv_cache = true;
                ccfg.fp32_prefill = true;
            }
            std::cout << "[HavenServer] Initializing Native Zero-Compile-Time CUDA Engine ("
                      << HavenCudaEngine::get_device_summary(ccfg.device_id)
                      << ", max_seq=" << ccfg.max_seq_len
                      << (tpu_opts_.exact_math ? ", mode=EXACT" : ", mode=HYBRID-F32-Decode") << ")...\n" << std::flush;
            if (cuda_engine_.initialize(haven_engine_, ccfg)) {
                cuda_native_active_ = true;
                const auto& cm = cuda_engine_.get_metrics();
                std::cout << "[HavenServer] ✓ Native CUDA Engine ACTIVE (" << cm.device_name
                          << ", Weights=" << (static_cast<double>(cm.weight_vram_bytes) / (1024.0 * 1024.0 * 1024.0))
                          << " GiB, KV=" << (static_cast<double>(cm.kv_vram_bytes) / (1024.0 * 1024.0))
                          << " MiB, Upload=" << cm.upload_ms << " ms, Compile=0.0 ms).\n" << std::flush;
            } else {
                std::cerr << "[HavenServer] Native CUDA init failed (" << cuda_engine_.get_last_error()
                          << ") — falling back to PJRT / AVX2 CPU.\n" << std::flush;
            }
        }

        // Optional Native Cross-Vendor Vulkan Compute Backend (--vulkan or --gpu on AMD/Intel/NVIDIA!)
        if (!cuda_native_active_ && tpu_opts_.enable_vulkan_native &&
            HavenVulkanEngine::is_vulkan_compiled() && HavenVulkanEngine::get_device_count() > 0) {
            VulkanEngineConfig vcfg;
            vcfg.max_seq_len = std::clamp(tpu_opts_.max_seq_len, 256, 8192);
            vcfg.host_resident_pleias = tpu_opts_.host_resident_pleias;
            std::cout << "[HavenServer] Initializing Native Cross-Vendor Vulkan Compute Engine ("
                      << HavenVulkanEngine::get_device_summary(vcfg.device_id)
                      << ", max_seq=" << vcfg.max_seq_len
                      << (vcfg.host_resident_pleias ? ", HostPleias" : ", FullGPU") << ")...\n" << std::flush;
            if (vulkan_engine_.initialize(haven_engine_, vcfg)) {
                vulkan_native_active_ = true;
                const auto& vm = vulkan_engine_.get_metrics();
                std::cout << "[HavenServer] ✓ Native Vulkan Engine ACTIVE (" << vm.device_name
                          << ", Weights=" << (static_cast<double>(vm.weight_vram_bytes) / (1024.0 * 1024.0 * 1024.0))
                          << " GiB, KV=" << (static_cast<double>(vm.kv_vram_bytes) / (1024.0 * 1024.0))
                          << " MiB, Upload=" << vm.upload_ms << " ms).\n" << std::flush;
            } else {
                std::cerr << "[HavenServer] Native Vulkan init failed (" << vulkan_engine_.get_last_error()
                          << ") — falling back to PJRT / AVX2 CPU.\n" << std::flush;
            }
        }

        // Optional Model-General Full On-Chip Cloud TPU / NVIDIA GPU PJRT Acceleration (--tpu / --gpu / HAVEN_TPU_ONCHIP=1)
        if (!cuda_native_active_ && !vulkan_native_active_ && tpu_opts_.enable_onchip) {
            const auto& mc = haven_engine_.get_config();
            std::string support_err;
            if (HavenTpuGemma4Engine::is_model_supported(haven_engine_, support_err)) {
                if (!tpu_backend_.is_initialized()) {
                    if (!tpu_opts_.pjrt_cache_dir.empty()) {
                        tpu_backend_.set_cache_dir(tpu_opts_.pjrt_cache_dir);
                    }
                    if (!tpu_backend_.initialize(tpu_opts_.libtpu_path)) {
                        std::cout << "[HavenServer] PJRT accelerator requested but unavailable (" << tpu_backend_.get_last_error()
                                  << ") — falling back to AVX2 CPU.\n" << std::flush;
                    }
                }
                if (tpu_backend_.is_initialized() && tpu_backend_.get_device_count() >= 1) {
                    const int n_devs = static_cast<int>(tpu_backend_.get_device_count());
                    int R = tpu_opts_.num_replicas;
                    if (R <= 0 || R > n_devs || (R != 1 && R != 2 && R != 4 && R != 8)) {
                        R = (n_devs >= 8) ? 8 : ((n_devs >= 4) ? 4 : ((n_devs >= 2) ? 2 : 1));
                    }
                    // Ensure clean Megatron TP divisibility across hidden_dim, expert_ffn_dim, num_heads, vocab_size
                    while (R > 1 && ((mc.hidden_dim % R) != 0 || (mc.num_heads % R) != 0 || (mc.vocab_size % R) != 0 ||
                                     (mc.expert_count > 0 && mc.expert_ffn_dim > 0 && (mc.expert_ffn_dim % R) != 0))) {
                        R /= 2;
                    }

                    TpuGemma4Config tcfg;
                    tcfg.batch_size = std::clamp(tpu_opts_.batch_size, 1, 256);
                    tcfg.max_seq_len = std::clamp(tpu_opts_.max_seq_len, 256, 8192);
                    tcfg.prefill_chunk_size = 128; // Auto-compiles slot-targeted {128, 64, 32} on TPU or {128, 32} on CUDA (+ 1 when B>1)
                    tcfg.num_replicas = R;
                    tcfg.use_int8_weights = (!tpu_opts_.use_int4 && tpu_opts_.use_int8);
                    tcfg.use_int4_weights = tpu_opts_.use_int4;
                    tcfg.use_fp8_kv = tpu_opts_.use_fp8_kv;
                    tcfg.return_full_logits = !tpu_opts_.use_onchip_argmax;
                    tcfg.use_onchip_embeddings = tpu_opts_.use_onchip_embeddings;
                    tcfg.donate_kv_cache = true;

                    const char* prec_label = tcfg.use_int4_weights ? "W4A16-INT4"
                                           : (tcfg.use_int8_weights ? "HadW8-INT8" : "BF16");
                    std::cout << "[HavenServer] Initializing Model-General On-Chip PJRT Engine (" << mc.architecture
                              << ", " << mc.num_layers << "L, platform=" << tpu_backend_.get_platform_name()
                              << ", R=" << R
                              << ", B=" << tcfg.batch_size
                              << ", " << prec_label
                              << ", KV=" << (tcfg.use_fp8_kv ? "FP8-E4M3FN" : "BF16")
                              << ", " << (tcfg.return_full_logits ? "FullSampler" : "OnChipArgmax")
                              << ", max_seq=" << tcfg.max_seq_len
                              << ", onchip_emb=" << (tcfg.use_onchip_embeddings ? "true" : "false")
                              << ", cache=" << (tpu_backend_.get_cache_dir().empty() ? "off" : tpu_backend_.get_cache_dir()) << ")...\n" << std::flush;
                    if (tpu_gemma4_.initialize(&tpu_backend_, haven_engine_, tcfg)) {
                        tpu_onchip_active_ = true;
                        const auto& tm = tpu_gemma4_.get_metrics();
                        std::cout << "[HavenServer] ✓ On-Chip PJRT Engine ACTIVE ("
                                  << tpu_backend_.get_platform_name() << ", " << R << " chip(s), B=" << tcfg.batch_size
                                  << ", Weights=" << (static_cast<double>(tm.total_hbm_weight_bytes) / (1024.0 * 1024.0 * 1024.0))
                                  << " GB, KV=" << (static_cast<double>(tm.total_hbm_kv_bytes) / (1024.0 * 1024.0))
                                  << " MB, Compile=" << tm.decode_compile_ms << "/" << tm.prefill_compile_ms
                                  << " ms, Cache hits/misses=" << tpu_backend_.get_cache_hits()
                                  << "/" << tpu_backend_.get_cache_misses() << ").\n"
                                  << std::flush;

                        if (tcfg.batch_size > 1) {
                            if (tpu_scheduler_.start(&tpu_gemma4_, &haven_engine_.get_tokenizer(), haven_engine_.get_sampler())) {
                                tpu_scheduler_active_.store(true, std::memory_order_release);
                                std::cout << "[HavenServer] ✓ Multi-Tenant Continuous-Batching TPU Scheduler ACTIVE ("
                                          << tcfg.batch_size << " concurrent HBM3 KV slots, async pos_vec[B]).\n" << std::flush;
                            }
                        }
                    } else {
                        std::cerr << "[HavenServer] TPU On-Chip init failed (" << tpu_gemma4_.get_last_error()
                                  << ") — falling back to AVX2 CPU.\n" << std::flush;
                    }
                }
            } else {
                std::cout << "[HavenServer] Model unsupported by TPU on-chip compiler (" << support_err
                          << ") — using AVX2 CPU.\n" << std::flush;
            }
        }
        refresh_status_snapshot();
        return true;
    }

    bool switch_model(const std::string& model_input, std::string& err_out, bool allow_arbitrary_path = false) {
        std::unique_lock<std::mutex> lock(engine_mutex_);

        if (!allow_arbitrary_path && !is_safe_model_token(model_input)) {
            err_out = "Invalid model identifier: path traversal or absolute paths are not permitted via HTTP.";
            return false;
        }

        // 1. Check if target is an MLX / Safetensors directory
        std::string mlx_target = "";
        if (allow_arbitrary_path && HavenMLXEngine::is_mlx_model_dir(model_input)) {
            mlx_target = model_input;
        } else {
            for (const auto& dir : model_search_dirs_) {
                std::string safe_cand;
                if (resolve_safe_path(dir, model_input, safe_cand) && HavenMLXEngine::is_mlx_model_dir(safe_cand)) {
                    mlx_target = safe_cand;
                    break;
                }
            }
        }

        if (!mlx_target.empty()) {
            if (mlx_engine_.load_model(mlx_target, err_out)) {
                current_model_path_ = mlx_target;
                current_model_name_ = std::filesystem::path(mlx_target).filename().string();
                is_mlx_active_ = true;
                model_loaded_ = true;
                cached_tokens_.clear();
                cached_token_sigs_.clear();
                vision_cache_.clear();
                refresh_status_snapshot();
                return true;
            } else {
                return false;
            }
        }

        // 2. Otherwise search for GGUF model file
        std::string target_path = "";
        std::error_code ec;

        if (allow_arbitrary_path && std::filesystem::exists(model_input, ec) && !std::filesystem::is_directory(model_input, ec)) {
            target_path = model_input;
        } else {
            for (const auto& dir : model_search_dirs_) {
                std::string safe_cand;
                if (resolve_safe_path(dir, model_input, safe_cand) &&
                    std::filesystem::exists(safe_cand, ec) && !std::filesystem::is_directory(safe_cand, ec)) {
                    target_path = safe_cand;
                    break;
                }
                if (!model_input.ends_with(".gguf")) {
                    if (resolve_safe_path(dir, model_input + ".gguf", safe_cand) &&
                        std::filesystem::exists(safe_cand, ec) && !std::filesystem::is_directory(safe_cand, ec)) {
                        target_path = safe_cand;
                        break;
                    }
                }
            }
        }

        if (target_path.empty()) {
            err_out = "Model not found in configured paths: " + model_input;
            return false;
        }

        return load_model_internal(target_path, err_out);
    }

    std::string get_models_json() {
        std::string cur_model_name;
        std::string cur_model_path;
        bool mlx_active = false;
        uintmax_t mlx_bytes = 0;
        std::string mlx_size_str = "0 B";
        std::vector<std::string> search_dirs;
        {
            std::lock_guard<std::mutex> slk(status_mtx_);
            cur_model_name = status_snap_.current_model_name;
            cur_model_path = status_snap_.current_model_path;
            mlx_active = status_snap_.mlx_active;
            mlx_bytes = status_snap_.mlx_total_bytes;
            mlx_size_str = status_snap_.mlx_size_formatted;
            search_dirs = status_snap_.model_search_dirs;
        }
        std::set<std::string> seen;
        std::string data_json = "[";
        bool first = true;

        if (!cur_model_name.empty()) {
            seen.insert(cur_model_name);
            std::error_code ec;
            uintmax_t sz = 0;
            std::string size_str = "0 B";
            std::string format_str = mlx_active ? "mlx" : "gguf";
            std::string owned_by_str = mlx_active ? "apple-mlx" : "sovereign";

            if (mlx_active) {
                sz = mlx_bytes;
                size_str = mlx_size_str;
            } else {
                if (std::filesystem::exists(cur_model_path, ec)) {
                    sz = std::filesystem::file_size(cur_model_path, ec);
                }
                size_str = format_bytes(sz);
            }

            std::string model_id = cur_model_name;
            if (model_id.ends_with(".gguf")) model_id = model_id.substr(0, model_id.length() - 5);

            data_json += "{"
                "\"id\":\"" + escape_json_string(model_id) + "\","
                "\"filename\":\"" + escape_json_string(cur_model_name) + "\","
                "\"object\":\"model\","
                "\"owned_by\":\"" + owned_by_str + "\","
                "\"format\":\"" + format_str + "\","
                "\"size\":\"" + size_str + "\","
                "\"size_bytes\":" + std::to_string(sz) + ","
                "\"active\":true"
            "}";
            first = false;
        }

        for (const auto& dir : search_dirs) {
            std::error_code ec;
            if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) continue;

            for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                if (ec) break;
                // Check if entry is an MLX / Safetensors directory
                if (entry.is_directory()) {
                    std::string subdir = entry.path().string();
                    if (HavenMLXEngine::is_mlx_model_dir(subdir)) {
                        std::string dirname = entry.path().filename().string();
                        if (seen.count(dirname)) continue;
                        seen.insert(dirname);

                        MLXModelMetadata meta;
                        HavenMLXEngine::inspect_mlx_dir(subdir, meta);

                        if (!first) data_json += ",";
                        data_json += "{"
                            "\"id\":\"" + escape_json_string(dirname) + "\","
                            "\"filename\":\"" + escape_json_string(dirname) + "\","
                            "\"object\":\"model\","
                            "\"owned_by\":\"apple-mlx\","
                            "\"format\":\"mlx\","
                            "\"size\":\"" + meta.size_formatted + "\","
                            "\"size_bytes\":" + std::to_string(meta.total_bytes) + ","
                            "\"active\":" + std::string((mlx_active && cur_model_path == subdir) ? "true" : "false") +
                        "}";
                        first = false;
                    }
                }
                else if (entry.is_regular_file()) {
                    auto path = entry.path();
                    if (path.extension() == ".gguf") {
                        std::string fname = path.filename().string();
                        if (fname.starts_with("mmproj")) continue;
                        if (seen.count(fname)) continue;
                        seen.insert(fname);

                        uintmax_t sz = entry.file_size(ec);
                        std::string size_str = format_bytes(sz);
                        std::string model_id = fname;
                        if (model_id.ends_with(".gguf")) model_id = model_id.substr(0, model_id.length() - 5);

                        if (!first) data_json += ",";
                        data_json += "{"
                            "\"id\":\"" + escape_json_string(model_id) + "\","
                            "\"filename\":\"" + escape_json_string(fname) + "\","
                            "\"object\":\"model\","
                            "\"owned_by\":\"sovereign\","
                            "\"format\":\"gguf\","
                            "\"size\":\"" + size_str + "\","
                            "\"size_bytes\":" + std::to_string(sz) + ","
                            "\"active\":" + std::string((!mlx_active && fname == cur_model_name) ? "true" : "false") +
                        "}";
                        first = false;
                    }
                }
            }
        }
        data_json += "]";
        return "{\"object\":\"list\",\"data\":" + data_json + "}";
    }

    std::string get_model_directories_json() {
        std::vector<std::string> search_dirs;
        {
            std::lock_guard<std::mutex> slk(status_mtx_);
            search_dirs = status_snap_.model_search_dirs;
        }
        std::string dirs_json = "[";
        for (size_t i = 0; i < search_dirs.size(); ++i) {
            if (i > 0) dirs_json += ",";
            dirs_json += "\"" + escape_json_string(search_dirs[i]) + "\"";
        }
        dirs_json += "]";
        std::string active = search_dirs.empty() ? "" : search_dirs[0];
        return "{\"ok\":true,\"active_directory\":\"" + escape_json_string(active) + "\",\"directories\":" + dirs_json + "}";
    }

    void load_model_dirs() {
        FILE* f = fopen("models_config.json", "rb");
        if (!f) f = fopen("wwwroot/models_config.json", "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz <= 0 || sz > 10L * 1024 * 1024) {
                fclose(f);
                return;
            }
            std::string content(static_cast<size_t>(sz), '\0');
            size_t got = fread(content.data(), 1, static_cast<size_t>(sz), f);
            fclose(f);
            content.resize(got);

            HavenJson root;
            if (HavenJson::parse(content, root)) {
                if (const HavenJson* dirs = root.find("directories"); dirs && dirs->is_array()) {
                    const auto& arr = dirs->as_array();
                    for (auto rit = arr.rbegin(); rit != arr.rend(); ++rit) {
                        if (!rit->is_string()) continue;
                        const std::string& dir = rit->as_string();
                        std::error_code ec;
                        if (std::filesystem::exists(dir, ec) && std::filesystem::is_directory(dir, ec)) {
                            auto it = std::find_if(model_search_dirs_.begin(), model_search_dirs_.end(),
                                                   [&](const std::string& ex) { return paths_refer_same_dir(ex, dir); });
                            if (it != model_search_dirs_.end()) {
                                model_search_dirs_.erase(it);
                            }
                            model_search_dirs_.insert(model_search_dirs_.begin(), dir);
                        }
                    }
                }
            }
        }
    }

    void save_model_dirs() {
        std::string json = "{\n  \"directories\": [\n";
        for (size_t i = 0; i < model_search_dirs_.size(); ++i) {
            json += "    \"" + escape_json_string(model_search_dirs_[i]) + "\"" + (i + 1 < model_search_dirs_.size() ? "," : "") + "\n";
        }
        json += "  ]\n}\n";
        FILE* f = fopen("models_config.json", "wb");
        if (f) {
            fwrite(json.data(), 1, json.length(), f);
            fclose(f);
        }
        FILE* f2 = fopen("wwwroot/models_config.json", "wb");
        if (f2) {
            fwrite(json.data(), 1, json.length(), f2);
            fclose(f2);
        }
    }

    std::string companion_name_ = "";
    std::string companion_avatar_ = "";
    std::string user_name_ = "Operator";
    std::string system_persona_ = "";
    std::string persona_greeting_ = "";

    static std::string get_built_in_aura_prompt_text() {
        std::string dp = haven::HavenEngine::get_default_system_prompt();
        const size_t s0 = dp.find("<|turn>system\n");
        const size_t s1 = dp.rfind("<turn|>");
        if (s0 != std::string::npos && s1 != std::string::npos && s1 > s0 + 13) {
            return dp.substr(s0 + 13, s1 - (s0 + 13));
        }
        return "You are Aura, a warm and concise AI companion.";
    }

    void apply_aura_persona_defaults() {
        tpu_opts_.default_persona = "aura";
        active_persona_id_ = "aura";
        companion_name_ = "Aura";
        companion_avatar_ = "A";
        user_name_ = "Daniel";
        if (system_persona_.empty()) system_persona_ = get_built_in_aura_prompt_text();
        if (persona_greeting_.empty()) {
            persona_greeting_ = "Sanctuary Aura profile active.";
        }
    }

    std::string resolve_active_system_prompt() const {
        if (tpu_opts_.default_persona == "aura") {
            return system_persona_.empty() ? get_built_in_aura_prompt_text() : system_persona_;
        }
        if (tpu_opts_.default_persona == "custom") {
            return system_persona_;
        }
        return "";
    }

    static std::string sanitize_persona_id(const std::string& raw, const std::string& fallback_name = "") {
        std::string src = raw.empty() ? fallback_name : raw;
        std::string out;
        out.reserve(48);
        bool prev_dash = false;
        for (unsigned char c : src) {
            if (std::isalnum(c)) {
                out += static_cast<char>(std::tolower(c));
                prev_dash = false;
            } else if ((c == '-' || c == '_' || c == ' ') && !out.empty() && !prev_dash) {
                out += (c == '_') ? '_' : '-';
                prev_dash = true;
            }
            if (out.size() >= 48) break;
        }
        while (!out.empty() && (out.back() == '-' || out.back() == '_')) out.pop_back();
        if (out == "none" || out == "aura" || out == "default") out += "-custom";
        return out;
    }

    void load_custom_personas() {
        FILE* f = fopen("personas.json", "rb");
        if (!f) f = fopen("wwwroot/personas.json", "rb");
        if (!f) return;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0 || sz > 4L * 1024 * 1024) {
            fclose(f);
            return;
        }
        std::string content(static_cast<size_t>(sz), '\0');
        size_t got = fread(content.data(), 1, static_cast<size_t>(sz), f);
        fclose(f);
        content.resize(got);

        HavenJson root;
        if (!HavenJson::parse(content, root) || !root.is_object()) return;
        if (const HavenJson* arr = root.find("personas"); arr && arr->is_array()) {
            custom_personas_.clear();
            for (const auto& item : arr->as_array()) {
                if (!item.is_object()) continue;
                CustomPersonaProfile p;
                p.id = sanitize_persona_id(item.get_string("id"), item.get_string("name"));
                p.name = item.get_string("name");
                p.badge = item.get_string("badge");
                p.system_prompt = item.get_string("system_prompt");
                p.greeting = item.get_string("greeting");
                if (const HavenJson* v = item.find("think"); v && v->is_bool()) p.think = v->as_bool();
                if (const HavenJson* v = item.find("enable_tools"); v && v->is_bool()) p.enable_tools = v->as_bool();
                if (const HavenJson* v = item.find("suppress_asterisks"); v && v->is_bool()) p.suppress_asterisks = v->as_bool();
                if (!p.id.empty() && !p.name.empty()) {
                    custom_personas_.push_back(std::move(p));
                }
            }
        }
    }

    void save_custom_personas() const {
        std::ostringstream ss;
        ss << "{\n  \"personas\": [\n";
        for (size_t i = 0; i < custom_personas_.size(); ++i) {
            const auto& p = custom_personas_[i];
            ss << "    {"
               << "\"id\":\"" << escape_json_string(p.id) << "\","
               << "\"name\":\"" << escape_json_string(p.name) << "\","
               << "\"badge\":\"" << escape_json_string(p.badge) << "\","
               << "\"system_prompt\":\"" << escape_json_string(p.system_prompt) << "\","
               << "\"greeting\":\"" << escape_json_string(p.greeting) << "\","
               << "\"think\":" << (p.think ? "true" : "false") << ","
               << "\"enable_tools\":" << (p.enable_tools ? "true" : "false") << ","
               << "\"suppress_asterisks\":" << (p.suppress_asterisks ? "true" : "false")
               << "}" << (i + 1 < custom_personas_.size() ? "," : "") << "\n";
        }
        ss << "  ]\n}\n";
        const std::string json = ss.str();
        for (const char* dst : {"personas.json", "wwwroot/personas.json"}) {
            FILE* f = fopen(dst, "wb");
            if (f) {
                fwrite(json.data(), 1, json.length(), f);
                fclose(f);
            }
        }
    }

    std::string build_personas_json() const {
        std::ostringstream ss;
        ss << "{\"ok\":true,"
           << "\"active_persona_id\":\"" << escape_json_string(active_persona_id_) << "\","
           << "\"default_persona\":\"" << escape_json_string(tpu_opts_.default_persona) << "\","
           << "\"personas\":[";
        for (size_t i = 0; i < custom_personas_.size(); ++i) {
            const auto& p = custom_personas_[i];
            if (i > 0) ss << ",";
            ss << "{"
               << "\"id\":\"" << escape_json_string(p.id) << "\","
               << "\"name\":\"" << escape_json_string(p.name) << "\","
               << "\"badge\":\"" << escape_json_string(p.badge) << "\","
               << "\"system_prompt\":\"" << escape_json_string(p.system_prompt) << "\","
               << "\"greeting\":\"" << escape_json_string(p.greeting) << "\","
               << "\"think\":" << (p.think ? "true" : "false") << ","
               << "\"enable_tools\":" << (p.enable_tools ? "true" : "false") << ","
               << "\"suppress_asterisks\":" << (p.suppress_asterisks ? "true" : "false")
               << "}";
        }
        ss << "]}";
        return ss.str();
    }

    bool activate_persona_by_id(const std::string& id) {
        if (id.empty() || id == "none" || id == "stock") {
            tpu_opts_.default_persona = "none";
            active_persona_id_.clear();
            companion_name_.clear();
            companion_avatar_.clear();
            system_persona_.clear();
            persona_greeting_.clear();
            apply_asterisk_penalties(false);
            haven_engine_.get_sampler().get_params().enable_persona_penalties = false;
            user_settings_loaded_ = true;
            return true;
        }
        if (id == "aura") {
            system_persona_.clear();
            persona_greeting_.clear();
            apply_aura_persona_defaults();
            default_enable_tools_ = !tpu_opts_.disable_plugins;
            haven_engine_.get_sampler().get_params().enable_persona_penalties = true;
            apply_asterisk_penalties(true);
            user_settings_loaded_ = true;
            return true;
        }
        for (const auto& p : custom_personas_) {
            if (p.id == id) {
                tpu_opts_.default_persona = "custom";
                active_persona_id_ = p.id;
                companion_name_ = p.name;
                companion_avatar_ = p.badge;
                system_persona_ = p.system_prompt;
                persona_greeting_ = p.greeting;
                default_think_ = p.think;
                default_enable_tools_ = tpu_opts_.disable_plugins ? false : p.enable_tools;
                haven_engine_.get_sampler().get_params().enable_persona_penalties = false;
                apply_asterisk_penalties(p.suppress_asterisks);
                user_settings_loaded_ = true;
                return true;
            }
        }
        return false;
    }

    void load_persona() {
        FILE* f = fopen("persona.json", "rb");
        if (!f) f = fopen("wwwroot/persona.json", "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            if (sz <= 0 || sz > 10L * 1024 * 1024) {
                fclose(f);
                return;
            }
            std::string content(static_cast<size_t>(sz), '\0');
            size_t got = fread(content.data(), 1, static_cast<size_t>(sz), f);
            fclose(f);
            content.resize(got);
            HavenJson root;
            if (HavenJson::parse(content, root) && root.is_object()) {
                if (const HavenJson* v = root.find("companion_name"); v && v->is_string()) companion_name_ = v->as_string();
                if (const HavenJson* v = root.find("companion_avatar"); v && v->is_string()) companion_avatar_ = v->as_string();
                if (const HavenJson* v = root.find("user_name"); v && v->is_string() && !v->as_string().empty()) user_name_ = v->as_string();
                if (const HavenJson* v = root.find("system_persona"); v && v->is_string()) system_persona_ = v->as_string();
                if (const HavenJson* v = root.find("persona_greeting"); v && v->is_string()) persona_greeting_ = v->as_string();
            }
        }
    }

    void save_persona() {
        std::string json = "{\n  \"companion_name\": \"" + escape_json_string(companion_name_) + "\",\n"
                         + "  \"companion_avatar\": \"" + escape_json_string(companion_avatar_) + "\",\n"
                         + "  \"user_name\": \"" + escape_json_string(user_name_) + "\",\n"
                         + "  \"system_persona\": \"" + escape_json_string(system_persona_) + "\",\n"
                         + "  \"persona_greeting\": \"" + escape_json_string(persona_greeting_) + "\"\n}";
        FILE* f = fopen("persona.json", "wb");
        if (f) {
            fwrite(json.data(), 1, json.length(), f);
            fclose(f);
        }
        FILE* f2 = fopen("wwwroot/persona.json", "wb");
        if (f2) {
            fwrite(json.data(), 1, json.length(), f2);
            fclose(f2);
        }
    }

    void apply_asterisk_penalties(bool enabled) {
        suppress_markdown_asterisks_ = enabled;
        haven_engine_.get_sampler().clear_anti_robotic_penalties();
        if (!enabled || !model_loaded_) return;
        auto& tokenizer = haven_engine_.get_tokenizer();
        for (const std::string& ast : {"*", " *", "**", " **", "***"}) {
            auto toks = tokenizer.encode(ast, false);
            for (uint32_t t : toks) {
                haven_engine_.get_sampler().add_anti_robotic_penalty(t, 2.5f);
            }
        }
    }

    void reset_runtime_defaults() {
        auto& sp = haven_engine_.get_sampler().get_params();
        sp.temperature = 0.6f;
        sp.top_p = 0.95f;
        sp.top_k = 64;
        sp.min_p = 0.05f;
        sp.repetition_penalty = 1.0f;
        sp.dry_multiplier = 0.0f;
        sp.dry_base = 1.75f;
        sp.dry_allowed_length = 2;
        sp.dry_penalty_last_n = 256;
        sp.persona_fidelity_strength = 0.0f;
        sp.enable_persona_penalties = false;
        sampler_seed_ = -1;
        saved_exact_mask_ = HavenEngine::EXACT_NONE;
        haven_engine_.set_exact_projection_mask(saved_exact_mask_);
        saved_speculative_enabled_ = false;
        haven_engine_.set_speculative_enabled(false);
        saved_yarn_scale_ = 1.0f;
        haven_engine_.set_yarn_context_scale(saved_yarn_scale_);
        saved_kv_pruning_threshold_ = 0.035f;
        haven_engine_.get_kv_cache().set_pruning_threshold(saved_kv_pruning_threshold_);
        tpu_opts_.default_persona = "none";
        active_persona_id_.clear();
        companion_name_.clear();
        companion_avatar_.clear();
        user_name_ = "Operator";
        system_persona_.clear();
        persona_greeting_.clear();
        default_think_ = false;
        default_enable_tools_ = false;
        default_max_tokens_ = 512;
        default_max_soft_tokens_ = 280;
        inject_vault_memories_ = false;
        apply_asterisk_penalties(false);
        user_settings_loaded_ = true;
    }

    void apply_settings_json(const std::string& body) {
        HavenJson parsed;
        const bool ok_obj = HavenJson::parse(body, parsed) && parsed.is_object();
        auto& sp = haven_engine_.get_sampler().get_params();

        auto set_float = [&](const char* k, float lo, float hi, float& dst) {
            if (ok_obj) {
                if (const HavenJson* v = parsed.find(k); v && v->is_number()) {
                    dst = std::clamp(static_cast<float>(v->as_double()), lo, hi);
                    return true;
                }
            }
            std::string s = extract_json_scalar(body, k);
            if (!s.empty()) {
                try { dst = std::clamp(std::stof(s), lo, hi); return true; } catch (...) {}
            }
            return false;
        };
        auto set_int = [&](const char* k, int lo, int hi, int& dst) {
            if (ok_obj) {
                if (const HavenJson* v = parsed.find(k); v && v->is_number()) {
                    dst = std::clamp(static_cast<int>(std::llround(v->as_double())), lo, hi);
                    return true;
                }
            }
            std::string s = extract_json_scalar(body, k);
            if (!s.empty()) {
                try { dst = std::clamp(std::stoi(s), lo, hi); return true; } catch (...) {}
            }
            return false;
        };
        auto set_bool = [&](const char* k, bool& dst) {
            if (ok_obj) {
                if (const HavenJson* v = parsed.find(k); v && v->is_bool()) {
                    dst = v->as_bool();
                    return true;
                }
            }
            std::string s = extract_json_scalar(body, k);
            if (s == "true" || s == "1") { dst = true; return true; }
            if (s == "false" || s == "0") { dst = false; return true; }
            return false;
        };

        set_float("temperature", 0.0f, 5.0f, sp.temperature);
        set_float("top_p", 0.01f, 1.0f, sp.top_p);
        set_int("top_k", 1, 10000, sp.top_k);
        set_float("min_p", 0.0f, 1.0f, sp.min_p);
        set_float("repetition_penalty", 0.5f, 5.0f, sp.repetition_penalty);
        set_float("dry_multiplier", 0.0f, 4.0f, sp.dry_multiplier);
        set_float("dry_base", 1.0f, 4.0f, sp.dry_base);
        set_int("dry_allowed_length", 1, 32, sp.dry_allowed_length);
        set_int("dry_penalty_last_n", 16, 4096, sp.dry_penalty_last_n);
        set_float("persona_fidelity_strength", 0.0f, 2.0f, sp.persona_fidelity_strength);
        set_bool("enable_persona_penalties", sp.enable_persona_penalties);

        bool ast_flag = suppress_markdown_asterisks_;
        if (set_bool("suppress_markdown_asterisks", ast_flag)) {
            apply_asterisk_penalties(ast_flag);
        }

        if (ok_obj) {
            if (const HavenJson* sv = parsed.find("seed"); sv && sv->is_number()) {
                long long s_val = static_cast<long long>(std::llround(sv->as_double()));
                sampler_seed_ = (s_val < 0) ? -1 : static_cast<int64_t>(std::min<long long>(s_val, 0xFFFFFFFFLL));
                if (sampler_seed_ >= 0) {
                    haven_engine_.get_sampler().seed(static_cast<uint32_t>(sampler_seed_));
                }
            }
        }

        bool mask_set = false;
        int parsed_mask = static_cast<int>(saved_exact_mask_);
        if (set_int("exact_projection_mask", 0, static_cast<int>(HavenEngine::EXACT_ALL), parsed_mask)) {
            saved_exact_mask_ = static_cast<uint32_t>(parsed_mask);
            haven_engine_.set_exact_projection_mask(saved_exact_mask_);
            mask_set = true;
        }
        bool exact_all = haven_engine_.is_exact_math();
        if (!mask_set && set_bool("exact_math_mode", exact_all)) {
            saved_exact_mask_ = exact_all ? HavenEngine::EXACT_ALL : HavenEngine::EXACT_NONE;
            haven_engine_.set_exact_math(exact_all);
        }

        if (set_bool("speculative_enabled", saved_speculative_enabled_)) {
            haven_engine_.set_speculative_enabled(saved_speculative_enabled_);
        }
        if (set_float("yarn_scale", 0.25f, 16.0f, saved_yarn_scale_)) {
            haven_engine_.set_yarn_context_scale(saved_yarn_scale_);
        }
        if (set_float("kv_pruning_threshold", 0.0f, 0.5f, saved_kv_pruning_threshold_)) {
            haven_engine_.get_kv_cache().set_pruning_threshold(saved_kv_pruning_threshold_);
        }

        std::string def_persona = extract_json_string(body, "default_persona");
        if (def_persona == "aura" || def_persona == "none" || def_persona == "custom") {
            tpu_opts_.default_persona = def_persona;
        }
        if (ok_obj) {
            if (const HavenJson* ap = parsed.find("active_persona_id"); ap && ap->is_string()) {
                active_persona_id_ = ap->as_string();
            }
            if (const HavenJson* mp = parsed.find("model_path"); mp && mp->is_string()) {
                saved_model_path_ = mp->as_string();
            }
        }
        set_bool("default_think", default_think_);
        set_bool("default_enable_tools", default_enable_tools_);
        if (tpu_opts_.disable_plugins) default_enable_tools_ = false;
        set_int("default_max_tokens", 1, 8192, default_max_tokens_);
        set_int("default_max_soft_tokens", 70, 1120, default_max_soft_tokens_);
        set_bool("inject_vault_memories", inject_vault_memories_);

        auto set_str_field = [&](const char* k, std::string& dst, bool allow_empty) {
            if (ok_obj) {
                if (const HavenJson* node = parsed.find(k); node && node->is_string()) {
                    const std::string& val = node->as_string();
                    if (allow_empty || !val.empty()) dst = val;
                    return;
                }
            }
            std::string val = extract_json_string(body, k);
            if (!val.empty()) dst = val;
        };
        set_str_field("companion_name", companion_name_, true);
        set_str_field("companion_avatar", companion_avatar_, true);
        set_str_field("user_name", user_name_, false);
        set_str_field("system_persona", system_persona_, true);
        set_str_field("persona_greeting", persona_greeting_, true);

        if (tpu_opts_.default_persona == "aura" && system_persona_.empty()) {
            apply_aura_persona_defaults();
        }

        user_settings_loaded_ = true;
    }

    std::string build_settings_json() const {
        const auto& p = haven_engine_.get_sampler().get_params();
        const uint32_t max_ctx = haven_engine_.get_config().max_context_length;
        const std::string active_be = cuda_native_active_
            ? "cuda_native"
            : (vulkan_native_active_
                ? "vulkan_native"
                : (tpu_onchip_active_
                    ? (tpu_scheduler_active_.load(std::memory_order_relaxed) ? "tpu_onchip_batched" : "tpu_onchip")
                    : (is_mlx_active_ ? "apple_mlx" : "cpu_avx2")));
        std::ostringstream ss;
        ss << "{"
           << "\"ok\":true,"
           << "\"companion_name\":\"" << escape_json_string(companion_name_) << "\","
           << "\"companion_avatar\":\"" << escape_json_string(companion_avatar_) << "\","
           << "\"user_name\":\"" << escape_json_string(user_name_) << "\","
           << "\"system_persona\":\"" << escape_json_string(system_persona_) << "\","
           << "\"persona_greeting\":\"" << escape_json_string(persona_greeting_) << "\","
           << "\"temperature\":" << p.temperature << ","
           << "\"top_p\":" << p.top_p << ","
           << "\"top_k\":" << p.top_k << ","
           << "\"min_p\":" << p.min_p << ","
           << "\"repetition_penalty\":" << p.repetition_penalty << ","
           << "\"dry_multiplier\":" << p.dry_multiplier << ","
           << "\"dry_base\":" << p.dry_base << ","
           << "\"dry_allowed_length\":" << p.dry_allowed_length << ","
           << "\"dry_penalty_last_n\":" << p.dry_penalty_last_n << ","
           << "\"persona_fidelity_strength\":" << p.persona_fidelity_strength << ","
           << "\"enable_persona_penalties\":" << (p.enable_persona_penalties ? "true" : "false") << ","
           << "\"suppress_markdown_asterisks\":" << (suppress_markdown_asterisks_ ? "true" : "false") << ","
           << "\"seed\":" << sampler_seed_ << ","
           << "\"exact_math_mode\":" << (haven_engine_.is_exact_math() ? "true" : "false") << ","
           << "\"exact_projection_mask\":" << haven_engine_.get_exact_projection_mask() << ","
           << "\"speculative_enabled\":" << (haven_engine_.is_speculative_enabled() ? "true" : "false") << ","
           << "\"speculative_acceptance_rate\":" << haven_engine_.get_speculative_acceptance_rate() << ","
           << "\"attention_entropy\":" << haven_engine_.get_current_attention_entropy() << ","
           << "\"yarn_scale\":" << haven_engine_.get_yarn_scaler().get_scale() << ","
           << "\"kv_pruning_threshold\":" << haven_engine_.get_kv_cache().get_pruning_threshold() << ","
           << "\"kv_current_length\":" << haven_engine_.get_kv_cache().get_current_length() << ","
           << "\"max_context_length\":" << max_ctx << ","
           << "\"default_persona\":\"" << escape_json_string(tpu_opts_.default_persona) << "\","
           << "\"active_persona_id\":\"" << escape_json_string(active_persona_id_) << "\","
           << "\"default_think\":" << (default_think_ ? "true" : "false") << ","
           << "\"default_enable_tools\":" << (default_enable_tools_ ? "true" : "false") << ","
           << "\"default_max_tokens\":" << default_max_tokens_ << ","
           << "\"default_max_soft_tokens\":" << default_max_soft_tokens_ << ","
           << "\"inject_vault_memories\":" << (inject_vault_memories_ ? "true" : "false") << ","
           << "\"active_backend\":\"" << active_be << "\","
           << "\"model\":\"" << escape_json_string(current_model_name_) << "\","
           << "\"model_path\":\"" << escape_json_string(current_model_path_) << "\","
           << "\"plugins_disabled\":" << (tpu_opts_.disable_plugins ? "true" : "false") << ","
           << "\"cluster_disabled\":" << (tpu_opts_.disable_cluster ? "true" : "false") << ","
           << "\"plugins_count\":" << (tpu_opts_.disable_plugins ? 0 : haven_engine_.get_plugin_manager().get_plugin_count())
           << "}";
        return ss.str();
    }

    void save_runtime_settings() const {
        const std::string json = build_settings_json();
        FILE* f = fopen("runtime_settings.json", "wb");
        if (f) {
            fwrite(json.data(), 1, json.length(), f);
            fclose(f);
        }
    }

    void load_runtime_settings() {
        FILE* f = fopen("runtime_settings.json", "rb");
        if (!f) f = fopen("wwwroot/runtime_settings.json", "rb");
        if (!f) return;
        fseek(f, 0, SEEK_END);
        long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        if (sz <= 0 || sz > 2L * 1024 * 1024) {
            fclose(f);
            return;
        }
        std::string content(static_cast<size_t>(sz), '\0');
        size_t got = fread(content.data(), 1, static_cast<size_t>(sz), f);
        fclose(f);
        content.resize(got);
        if (!content.empty()) {
            apply_settings_json(content);
        }
    }

    static bool send_all(socket_t sock, const char* data, int len) {
        int total = 0;
        while (total < len) {
#ifdef MSG_NOSIGNAL
            int sent = static_cast<int>(send(sock, data + total, static_cast<size_t>(len - total), MSG_NOSIGNAL));
#else
            int sent = send(sock, data + total, len - total, 0);
#endif
            if (sent <= 0) return false;
            total += sent;
        }
        return true;
    }

    static bool is_client_disconnected(socket_t sock) {
        if (sock == HAVEN_INVALID_SOCKET) return true;
#ifndef _WIN32
        if (sock < 0 || sock >= FD_SETSIZE) return false;
#endif
        fd_set read_fds;
        fd_set except_fds;
        FD_ZERO(&read_fds);
        FD_ZERO(&except_fds);
        FD_SET(sock, &read_fds);
        FD_SET(sock, &except_fds);
        timeval tv{0, 0};
#ifdef _WIN32
        int sel = select(0, &read_fds, nullptr, &except_fds, &tv);
#else
        int sel = select(sock + 1, &read_fds, nullptr, &except_fds, &tv);
#endif
        if (sel < 0) return true;
        if (sel == 0) return false;
        if (FD_ISSET(sock, &except_fds)) return true;
        if (FD_ISSET(sock, &read_fds)) {
            char probe = 0;
            int r = recv(sock, &probe, 1, MSG_PEEK);
            if (r == 0) return true;
            if (r < 0) {
#ifdef _WIN32
                int err = WSAGetLastError();
                if (err != WSAEWOULDBLOCK && err != WSAEINTR) return true;
#else
                if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
#endif
            }
        }
        return false;
    }

    static std::string url_decode(const std::string& in) {
        std::string out;
        out.reserve(in.size());
        for (size_t i = 0; i < in.size(); ++i) {
            if (in[i] == '%' && i + 2 < in.size()) {
                int hex_val = 0;
                auto [ptr, ec] = std::from_chars(in.data() + i + 1, in.data() + i + 3, hex_val, 16);
                if (ec == std::errc() && ptr == in.data() + i + 3 && hex_val >= 0 && hex_val <= 255) {
                    out += static_cast<char>(hex_val);
                    i += 2;
                    continue;
                }
            }
            out += in[i];
        }
        return out;
    }

    static std::string extract_json_string(const std::string& json, const std::string& key) {
        HavenJson parsed;
        if (HavenJson::parse(json, parsed) && parsed.is_object()) {
            return parsed.get_string(key);
        }
        // Fallback for non-JSON fragments (e.g., partial SSE lines)
        std::string search = "\"" + key + "\"";
        size_t pos = 0;
        while ((pos = json.find(search, pos)) != std::string::npos) {
            size_t cur = pos + search.length();
            while (cur < json.length() && (json[cur] == ' ' || json[cur] == '\t' || json[cur] == '\r' || json[cur] == '\n')) {
                cur++;
            }
            if (cur >= json.length() || json[cur] != ':') {
                pos += search.length();
                continue;
            }
            cur++;
            while (cur < json.length() && (json[cur] == ' ' || json[cur] == '\t' || json[cur] == '\r' || json[cur] == '\n')) {
                cur++;
            }
            if (cur >= json.length() || json[cur] != '"') {
                return "";
            }
            cur++;
            std::string out;
            for (size_t i = cur; i < json.length(); ++i) {
                if (json[i] == '\\' && i + 1 < json.length()) {
                    char next = json[i + 1];
                    if (next == '"') { out += '"'; i++; }
                    else if (next == 'n') { out += '\n'; i++; }
                    else if (next == 'r') { out += '\r'; i++; }
                    else if (next == 't') { out += '\t'; i++; }
                    else if (next == '\\') { out += '\\'; i++; }
                    else { out += next; i++; }
                } else if (json[i] == '"') {
                    break;
                } else {
                    out += json[i];
                }
            }
            return out;
        }
        return "";
    }

    static std::string extract_json_scalar(const std::string& json, const std::string& key) {
        HavenJson parsed;
        if (HavenJson::parse(json, parsed) && parsed.is_object()) {
            return parsed.get_scalar_string(key);
        }
        std::string s = extract_json_string(json, key);
        if (!s.empty()) return s;
        std::string search = "\"" + key + "\"";
        size_t pos = 0;
        while ((pos = json.find(search, pos)) != std::string::npos) {
            size_t cur = pos + search.length();
            while (cur < json.length() && (json[cur] == ' ' || json[cur] == '\t' || json[cur] == '\r' || json[cur] == '\n')) {
                cur++;
            }
            if (cur >= json.length() || json[cur] != ':') {
                pos += search.length();
                continue;
            }
            cur++;
            while (cur < json.length() && (json[cur] == ' ' || json[cur] == '\t' || json[cur] == '\r' || json[cur] == '\n')) {
                cur++;
            }
            size_t end = cur;
            while (end < json.length() && json[end] != ',' && json[end] != '}' && json[end] != ']' &&
                   json[end] != ' ' && json[end] != '\t' && json[end] != '\r' && json[end] != '\n') {
                end++;
            }
            return json.substr(cur, end - cur);
        }
        return "";
    }

    static std::string escape_json_string(const std::string& input) {
        std::string out;
        out.reserve(input.length() * 2);
        for (size_t i = 0; i < input.length(); ++i) {
            unsigned char c = (unsigned char)input[i];
            if (c == '"') {
                out += "\\\"";
            } else if (c == '\\') {
                out += "\\\\";
            } else if (c == '\n') {
                out += "\\n";
            } else if (c == '\r') {
                out += "\\r";
            } else if (c == '\t') {
                out += "\\t";
            } else if (c == '\b') {
                out += "\\b";
            } else if (c == '\f') {
                out += "\\f";
            } else if (c < 0x20) {
                char hex[8];
                snprintf(hex, sizeof(hex), "\\u%04x", c);
                out += hex;
            } else {
                out += (char)c;
            }
        }
        return out;
    }

    static std::vector<uint8_t> base64_decode(const std::string& in) {
        std::vector<uint8_t> out;
        int T[256];
        std::fill(T, T + 256, -1);
        const char* chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) T[(unsigned char)chars[i]] = i;
        
        int val = 0, valb = -8;
        for (unsigned char c : in) {
            if (T[c] == -1) continue;
            val = (val << 6) + T[c];
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    void run() {
        server_fd_ = socket(AF_INET, SOCK_STREAM, 0);
#ifdef _WIN32
        if (server_fd_ == INVALID_SOCKET) return;
#else
        if (server_fd_ < 0) return;
#endif

        int opt = 1;
#ifdef _WIN32
        setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));
#else
        setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

        sockaddr_in address{};
        address.sin_family = AF_INET;
        if (bind_host_ == "0.0.0.0" || bind_host_ == "*") {
            address.sin_addr.s_addr = INADDR_ANY;
        } else {
            std::string ip_str = (bind_host_ == "localhost") ? "127.0.0.1" : bind_host_;
            if (inet_pton(AF_INET, ip_str.c_str(), &address.sin_addr) != 1) {
                std::cerr << "[HavenServer] Invalid bind host '" << bind_host_
                          << "'; defaulting safely to 127.0.0.1\n";
                bind_host_ = "127.0.0.1";
                inet_pton(AF_INET, "127.0.0.1", &address.sin_addr);
            }
        }
        address.sin_port = htons(static_cast<uint16_t>(port_));

        if (bind(server_fd_, (struct sockaddr*)&address, sizeof(address)) < 0) {
            std::cerr << "[HavenServer] Failed to bind " << bind_host_ << ":" << port_ << "\n";
            close_socket(server_fd_);
            server_fd_ = HAVEN_INVALID_SOCKET;
            return;
        }

        if (listen(server_fd_, 32) < 0) {
            close_socket(server_fd_);
            server_fd_ = HAVEN_INVALID_SOCKET;
            return;
        }
        std::cout << "==================================================================\n";
        std::cout << "🌐 HAVEN-CPP SOVEREIGN STREAMING MICRO-SERVER ONLINE\n";
        std::cout << "   Listening on http://" << bind_host_ << ":" << port_
                  << (api_key_.empty() ? " (loopback/origin-guarded)" : " (Bearer API key active)") << "\n";
        std::cout << "   Endpoints: /, /health, /v1/chat/completions, /completion\n";
        std::cout << "==================================================================\n";

        while (running_) {
            sockaddr_in client_addr{};
            int addrlen = sizeof(client_addr);
#ifdef _WIN32
            socket_t client_sock = accept(server_fd_, (struct sockaddr*)&client_addr, &addrlen);
            if (client_sock == INVALID_SOCKET) continue;
#else
            socket_t client_sock = accept(server_fd_, (struct sockaddr*)&client_addr, (socklen_t*)&addrlen);
            if (client_sock < 0) continue;
#endif

            const size_t max_concurrent_clients = std::max<size_t>(64, static_cast<size_t>(tpu_opts_.batch_size) + 64);
            if (active_clients_.load(std::memory_order_relaxed) >= max_concurrent_clients) {
                const char* busy_resp = "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\nConnection: close\r\nContent-Length: 28\r\n\r\nServer Thread Pool Saturated";
                send_all(client_sock, busy_resp, static_cast<int>(std::strlen(busy_resp)));
                close_socket(client_sock);
                continue;
            }

            active_clients_.fetch_add(1, std::memory_order_acquire);
            std::thread([this, client_sock]() {
                struct ClientGuard {
                    std::atomic<size_t>& counter;
                    ~ClientGuard() { counter.fetch_sub(1, std::memory_order_release); }
                } guard{active_clients_};

                handle_client(client_sock);
            }).detach();
        }

        if (server_fd_ != HAVEN_INVALID_SOCKET) {
            close_socket(server_fd_);
            server_fd_ = HAVEN_INVALID_SOCKET;
        }
    }

    void process_server_side_tools(const std::string& raw_stream) {
        // Extract raw text or chunks from SSE or JSON
        std::string full_text;
        
        // If SSE stream, aggregate all 'content' or 'delta'
        size_t pos = 0;
        while ((pos = raw_stream.find("data: ", pos)) != std::string::npos) {
            pos += 6;
            size_t end_line = raw_stream.find("\n", pos);
            if (end_line == std::string::npos) end_line = raw_stream.length();
            std::string line = raw_stream.substr(pos, end_line - pos);
            if (line.find("[DONE]") != std::string::npos) break;
            
            std::string c = extract_json_string(line, "content");
            if (c.empty()) c = extract_json_string(line, "text");
            full_text += c;
            pos = end_line + 1;
        }

        if (full_text.empty()) {
            full_text = raw_stream;
        }

        // 1. Check for autonomous [REMEMBER: Concept | Category | Salience | Content]
        size_t r_pos = full_text.find("[REMEMBER:");
        if (r_pos == std::string::npos) r_pos = full_text.find("[INSCRIBE_MEMORY:");
        if (r_pos == std::string::npos) r_pos = full_text.find("[MEMORY:");
        
        if (r_pos != std::string::npos) {
            size_t tag_start = full_text.find(":", r_pos) + 1;
            size_t tag_end = full_text.find("]", tag_start);
            if (tag_end != std::string::npos) {
                std::string tag_body = full_text.substr(tag_start, tag_end - tag_start);
                
                std::vector<std::string> parts;
                std::stringstream ss(tag_body);
                std::string item;
                while (std::getline(ss, item, '|')) {
                    size_t first = item.find_first_not_of(" \t\r\n");
                    size_t last = item.find_last_not_of(" \t\r\n");
                    if (first != std::string::npos && last != std::string::npos) {
                        parts.push_back(item.substr(first, last - first + 1));
                    } else {
                        parts.push_back(item);
                    }
                }

                std::string concept_str = "Autonomous Moment";
                std::string category = "CORE_IDENTITY";
                float salience = 1.0f;
                std::string content = tag_body;

                if (parts.size() >= 4) {
                    concept_str = parts[0];
                    category = parts[1];
                    try { salience = std::stof(parts[2]); } catch(...) { salience = 1.0f; }
                    content = parts[3];
                } else if (parts.size() >= 2) {
                    concept_str = parts[0];
                    content = parts[1];
                } else if (parts.size() == 1) {
                    concept_str = parts[0];
                    content = parts[0];
                }

                MemoryAnchor anchor;
                anchor.concept_name = concept_str;
                anchor.text_content = content;
                anchor.category = category;
                anchor.weight = 1.0f;
                anchor.emotional_salience = salience;
                anchor.embedding.resize(128);
                for (int i = 0; i < 128; ++i) {
                    anchor.embedding[i] = std::sin((float)i * 0.05f + (float)anchor.id) * 0.5f;
                }

                haven_engine_.add_memory(anchor);
                haven_engine_.save_memories(hmb_vault_path_);
                haven_engine_.save_memories("wwwroot/memories.json");
                std::cout << "[HavenServer] \xE2\x9A\xA1 Server-Side Autonomous Memory Inscribed: \"" 
                          << concept_str << "\" -> " << hmb_vault_path_ << "\n" << std::flush;
            }
        }

        // 2. Autonomous Plugin Tool Execution from Generated Stream (disabled in --no-plugins sandbox mode)
        if (!tpu_opts_.disable_plugins) {
            size_t tc_pos = full_text.find("<|tool_call|>");
            if (tc_pos != std::string::npos) {
                size_t act_start = tc_pos + 13;
                size_t tc_end = full_text.find("<|tool_call|>", act_start);
                std::string call_str = (tc_end != std::string::npos) 
                    ? full_text.substr(act_start, tc_end - act_start) 
                    : full_text.substr(act_start);
                
                size_t f = call_str.find_first_not_of(" \t\r\n");
                size_t l = call_str.find_last_not_of(" \t\r\n");
                if (f != std::string::npos && l != std::string::npos) {
                    call_str = call_str.substr(f, l - f + 1);
                }

                std::string action, payload;
                size_t sp = call_str.find(' ');
                if (sp != std::string::npos) {
                    action = call_str.substr(0, sp);
                    payload = call_str.substr(sp + 1);
                } else {
                    action = call_str;
                }

                std::string output;
                std::cout << "[HavenServer] \xE2\x9A\xA1 Autonomous Tool Dispatch: '" << action << "' (payload: '" << payload << "')...\n" << std::flush;
                bool ok = haven_engine_.get_plugin_manager().dispatch_tool_execution(action, payload, output);
                if (ok) {
                    std::cout << "[HavenServer] \xE2\x9C\x93 Tool '" << action << "' Succeeded: " << output << "\n" << std::flush;
                } else {
                    std::cout << "[HavenServer] \xE2\x9C\x97 Tool '" << action << "' Unhandled or Failed.\n" << std::flush;
                }
            }
        }
    }

    // Concurrent lock-free multi-tenant TPU path when --tpu-batch > 1:
    // Multiple HTTP/SSE threads run concurrently into shared on-chip HBM3 KV slots [0..B-1]
    // WITHOUT holding engine_mutex_!
    bool try_handle_tpu_batched_chat_completions(socket_t client_sock, const std::string& request, const std::string& cors_hdr) {
        if (!tpu_scheduler_active_.load(std::memory_order_acquire) || !tpu_scheduler_.is_running()) {
            return false;
        }

        size_t body_pos = request.find("\r\n\r\n");
        std::string body = (body_pos != std::string::npos) ? request.substr(body_pos + 4) : request;

        std::string active_model_id;
        SamplerParams req_sp;
        std::string tools_desc;
        int max_ctx = 2048;
        uint32_t eos_tok = 1;

        {
            std::lock_guard<std::mutex> lock(engine_mutex_);
            if (!model_loaded_ || !tpu_scheduler_active_.load(std::memory_order_acquire)) {
                return false;
            }
            // If client explicitly requests switching to a different model, fall back to serialized path
            std::string requested_model = extract_json_string(body, "model");
            if (!requested_model.empty() && is_safe_model_token(requested_model)) {
                std::string cur_id = current_model_name_;
                if (cur_id.ends_with(".gguf")) cur_id = cur_id.substr(0, cur_id.length() - 5);
                if (requested_model != current_model_name_ && requested_model != cur_id) {
                    // Only defer to serialized switch if another matching model actually exists
                    std::error_code ec;
                    for (const auto& dir : model_search_dirs_) {
                        std::string safe_cand;
                        if ((resolve_safe_path(dir, requested_model, safe_cand) && std::filesystem::exists(safe_cand, ec) && !std::filesystem::is_directory(safe_cand, ec)) ||
                            (!requested_model.ends_with(".gguf") && resolve_safe_path(dir, requested_model + ".gguf", safe_cand) && std::filesystem::exists(safe_cand, ec) && !std::filesystem::is_directory(safe_cand, ec))) {
                            if (safe_cand != current_model_path_) return false;
                        }
                    }
                }
            }
            const auto& cfg = haven_engine_.get_config();
            if (cfg.vocab_size == 0 || cfg.max_context_length == 0) return false;
            active_model_id = current_model_name_.empty() ? "haven-chat-v5.0" : current_model_name_;
            if (active_model_id.ends_with(".gguf")) active_model_id = active_model_id.substr(0, active_model_id.length() - 5);
            req_sp = haven_engine_.get_sampler().get_params();
            max_ctx = std::min<int>(static_cast<int>(cfg.max_context_length), tpu_gemma4_.get_config().max_seq_len);
            eos_tok = haven_engine_.get_tokenizer().eos_token();
            tools_desc = tpu_opts_.disable_plugins
                ? ""
                : haven_engine_.get_plugin_manager().get_tools_prompt_description();
        }
        // engine_mutex_ is now RELEASED — full multi-tenant HTTP concurrency below!

        bool stream = (body.find("\"stream\": true") != std::string::npos || body.find("\"stream\":true") != std::string::npos);
        HavenJson req_json;
        const bool req_parsed = HavenJson::parse(body, req_json) && req_json.is_object();
        if (req_parsed) {
            if (const HavenJson* st = req_json.find("stream"); st && st->is_bool()) stream = st->as_bool();
            if (const HavenJson* v = req_json.find("temperature"); v && v->is_number()) {
                req_sp.temperature = std::clamp(static_cast<float>(v->as_double()), 0.0f, 2.0f);
            }
            if (const HavenJson* v = req_json.find("top_p"); v && v->is_number()) {
                req_sp.top_p = std::clamp(static_cast<float>(v->as_double()), 0.01f, 1.0f);
            }
            if (const HavenJson* v = req_json.find("top_k"); v && v->is_number()) {
                req_sp.top_k = std::clamp(static_cast<int>(std::llround(v->as_double())), 1, 10000);
            }
            if (const HavenJson* v = req_json.find("min_p"); v && v->is_number()) {
                req_sp.min_p = std::clamp(static_cast<float>(v->as_double()), 0.0f, 1.0f);
            }
            if (const HavenJson* v = req_json.find("repetition_penalty"); v && v->is_number()) {
                req_sp.repetition_penalty = std::clamp(static_cast<float>(v->as_double()), 0.5f, 2.5f);
            }
            if (const HavenJson* v = req_json.find("dry_multiplier"); v && v->is_number()) {
                req_sp.dry_multiplier = std::clamp(static_cast<float>(v->as_double()), 0.0f, 4.0f);
            }
            if (const HavenJson* v = req_json.find("dry_base"); v && v->is_number()) {
                req_sp.dry_base = std::clamp(static_cast<float>(v->as_double()), 1.0f, 4.0f);
            }
            if (const HavenJson* v = req_json.find("dry_allowed_length"); v && v->is_number()) {
                req_sp.dry_allowed_length = std::clamp(static_cast<int>(std::llround(v->as_double())), 1, 32);
            }
            if (const HavenJson* v = req_json.find("dry_penalty_last_n"); v && v->is_number()) {
                req_sp.dry_penalty_last_n = std::clamp(static_cast<int>(std::llround(v->as_double())), 16, 4096);
            }
        }
        bool enable_tools = default_enable_tools_ || (tpu_opts_.default_persona == "aura");
        bool enable_thinking = default_think_;
        if (req_parsed) {
            if (const HavenJson* et = req_json.find("enable_tools"); et && et->is_bool()) enable_tools = et->as_bool();
            if (const HavenJson* th = req_json.find("think"); th && th->is_bool()) enable_thinking = th->as_bool();
            else if (const HavenJson* rs = req_json.find("reasoning"); rs && rs->is_bool()) enable_thinking = rs->as_bool();
            // Defer multimodal vision requests to handle_native_chat_completions
            if (const HavenJson* msgs = req_json.find("messages"); msgs && msgs->is_array()) {
                for (const auto& m : msgs->as_array()) {
                    if (!m.is_object()) continue;
                    if (const HavenJson* c = m.find("content"); c && c->is_array()) {
                        for (const auto& part : c->as_array()) {
                            if (part.is_object() && part.get_string("type") == "image_url") {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        if (tpu_opts_.disable_plugins) enable_tools = false;
        if (!enable_tools) tools_desc.clear();

        int max_tokens = default_max_tokens_;
        std::string mt_str = extract_json_scalar(body, "max_tokens");
        if (mt_str.empty()) mt_str = extract_json_scalar(body, "n_predict");
        if (!mt_str.empty()) {
            int parsed_mt = 512;
            auto [p, ec] = std::from_chars(mt_str.data(), mt_str.data() + mt_str.size(), parsed_mt);
            if (ec == std::errc() && p == mt_str.data() + mt_str.size()) max_tokens = parsed_mt;
        }
        max_tokens = std::clamp(max_tokens, 1, std::max(1, max_ctx - 1));

        std::string prompt = extract_json_string(body, "prompt");
        const bool raw_prompt_mode = !prompt.empty();
        if (prompt.empty()) {
            std::string last_user_msg;
            if (req_parsed) {
                if (const HavenJson* msgs = req_json.find("messages"); msgs && msgs->is_array()) {
                    for (const auto& m : msgs->as_array()) {
                        if (!m.is_object()) continue;
                        std::string role = map_gemma_role(m.get_string("role"));
                        std::string content = m.get_string("content");
                        if (content.empty()) {
                            if (const HavenJson* c = m.find("content"); c && c->is_array()) {
                                for (const auto& part : c->as_array()) {
                                    if (part.is_object() && part.get_string("type") == "text") {
                                        content += part.get_string("text");
                                    }
                                }
                            }
                        }
                        if (!role.empty() && !content.empty()) {
                            prompt += "<|turn>" + role + "\n" + content + "<turn|>\n";
                            if (role == "user") last_user_msg = content;
                        }
                    }
                }
            }
            if (prompt.empty()) {
                if (last_user_msg.empty()) last_user_msg = "Hello!";
                prompt = "<|turn>user\n" + last_user_msg + "<turn|>\n";
            }
            prompt += "<|turn>model\n";
        }

        bool has_system_turn = (prompt.find("<|turn>system\n") != std::string::npos);
        if (!has_system_turn && !raw_prompt_mode) {
            std::string sys_inner;
            if (enable_thinking) sys_inner += "<|think|>\n";
            std::string persona_prompt = resolve_active_system_prompt();
            if (!persona_prompt.empty()) {
                sys_inner += persona_prompt;
            }
            if (!tools_desc.empty()) {
                if (!sys_inner.empty() && sys_inner.back() != '\n') sys_inner += "\n";
                sys_inner += tools_desc;
            }
            if (!sys_inner.empty()) {
                if (sys_inner != "<|think|>\n" && sys_inner.back() == '\n') sys_inner.pop_back();
                prompt = "<|turn>system\n" + sys_inner + "<turn|>\n" + prompt;
            }
        } else if (has_system_turn) {
            if (enable_thinking && prompt.find("<|think|>") == std::string::npos) {
                size_t sys_pos = prompt.find("<|turn>system\n");
                if (sys_pos != std::string::npos) prompt.insert(sys_pos + 14, "<|think|>\n");
            }
            if (!tools_desc.empty()) {
                size_t sys_close = prompt.find("<turn|>");
                if (sys_close != std::string::npos) prompt.insert(sys_close, "\n" + tools_desc);
            }
        }

        auto tokens = haven_engine_.tokenize(prompt, true);
        const size_t max_prompt_tokens = static_cast<size_t>(std::max(1, max_ctx - 1));
        if (tokens.size() > max_prompt_tokens) {
            tokens.erase(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(tokens.size() - max_prompt_tokens));
        }

        TpuGenerationRequest treq;
        treq.prompt_tokens = tokens;
        treq.max_tokens = max_tokens;
        treq.sampler_params = req_sp;
        treq.use_custom_sampler = true;

        std::string accumulated_response;
        int completion_token_count = 0;
        bool client_disconnected = false;
        std::string sched_err;

        if (stream) {
            std::string sse_hdr = "HTTP/1.1 200 OK\r\n"
                                  "Content-Type: text/event-stream\r\n"
                                  "Cache-Control: no-cache\r\n"
                                  "X-Content-Type-Options: nosniff\r\n"
                                  "Connection: close\r\n"
                                  + cors_hdr + "\r\n";
            if (!send_all(client_sock, sse_hdr.c_str(), static_cast<int>(sse_hdr.length()))) {
                return true;
            }
        }

        Gemma4ReasoningParser tpu_reasoning_parser;
        auto send_tpu_sse_delta = [&](const std::string& r_delta, const std::string& c_delta) -> bool {
            if (!r_delta.empty()) {
                std::string esc_r = escape_json_string(r_delta);
                std::string chunk = "data: {\"id\":\"chatcmpl-haven-tpu\",\"object\":\"chat.completion.chunk\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + esc_r + "\"},\"finish_reason\":null}]}\n\n";
                if (!send_all(client_sock, chunk.c_str(), static_cast<int>(chunk.length()))) {
                    client_disconnected = true;
                    return false;
                }
            }
            if (!c_delta.empty()) {
                std::string esc_text = escape_json_string(c_delta);
                std::string chunk = "data: {\"content\":\"" + esc_text + "\",\"id\":\"chatcmpl-haven-tpu\",\"object\":\"chat.completion.chunk\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + esc_text + "\"},\"finish_reason\":null}]}\n\n";
                if (!send_all(client_sock, chunk.c_str(), static_cast<int>(chunk.length()))) {
                    client_disconnected = true;
                    return false;
                }
            }
            return true;
        };

        bool ok = tpu_scheduler_.generate_streaming(
            treq,
            [&](uint32_t next_tok) -> bool {
                if (is_client_disconnected(client_sock)) {
                    client_disconnected = true;
                    return false;
                }
                completion_token_count++;
                if (next_tok == eos_tok || haven_engine_.get_tokenizer().is_stop_token(next_tok)) {
                    return false;
                }
                std::string piece = haven_engine_.detokenize(next_tok);
                if (piece.find("<turn|>") != std::string::npos ||
                    piece.find("<end_of_turn>") != std::string::npos ||
                    piece.find("<eos>") != std::string::npos ||
                    piece.find("<|turn") != std::string::npos ||
                    piece.find("<start_of_turn>") != std::string::npos) {
                    return false;
                }
                accumulated_response += piece;
                if (stream) {
                    std::string r_delta, c_delta;
                    tpu_reasoning_parser.feed(piece, r_delta, c_delta);
                    if (!send_tpu_sse_delta(r_delta, c_delta)) {
                        return false;
                    }
                }
                return true;
            },
            [&]() -> bool { return is_client_disconnected(client_sock); },
            &sched_err);

        if (!ok && !client_disconnected) {
            if (!stream) {
                std::string err_body = "{\"error\":{\"message\":\"TPU batched generation failed: " + escape_json_string(sched_err) + "\",\"type\":\"tpu_engine_error\"}}";
                send_http_response(client_sock, "500 Internal Server Error", "application/json; charset=utf-8", err_body, cors_hdr);
            }
            return true;
        }

        if (!client_disconnected) {
            if (stream) {
                std::string r_rem, c_rem;
                tpu_reasoning_parser.flush(r_rem, c_rem);
                send_tpu_sse_delta(r_rem, c_rem);
                std::string done_chunk = "data: {\"id\":\"chatcmpl-haven-tpu\",\"object\":\"chat.completion.chunk\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                send_all(client_sock, done_chunk.c_str(), static_cast<int>(done_chunk.length()));
            } else {
                std::string reasoning_text, visible_text;
                Gemma4ReasoningParser::split(accumulated_response, reasoning_text, visible_text);
                std::string esc_content = escape_json_string(visible_text);
                std::string reasoning_field = reasoning_text.empty() ? "" : (",\"reasoning_content\":\"" + escape_json_string(reasoning_text) + "\"");
                std::string json_resp = "{\"id\":\"chatcmpl-haven-tpu\",\"object\":\"chat.completion\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"content\":\"" + esc_content + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + esc_content + "\"" + reasoning_field + "},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(tokens.size()) + ",\"completion_tokens\":" + std::to_string(completion_token_count) + ",\"total_tokens\":" + std::to_string(tokens.size() + static_cast<size_t>(completion_token_count)) + "}}";
                send_http_response(client_sock, "200 OK", "application/json; charset=utf-8", json_resp, cors_hdr);
            }
        }
        return true;
    }

    void handle_native_chat_completions(socket_t client_sock, const std::string& request, const std::string& cors_hdr) {
        if (try_handle_tpu_batched_chat_completions(client_sock, request, cors_hdr)) {
            return;
        }
        std::lock_guard<std::mutex> lock(engine_mutex_);
        struct BusyGuard {
            HavenMicroServer* self;
            explicit BusyGuard(HavenMicroServer* s) : self(s) {
                self->inference_busy_.store(true, std::memory_order_release);
            }
            ~BusyGuard() {
                self->inference_busy_.store(false, std::memory_order_release);
                self->refresh_status_snapshot();
            }
        } busy_guard{this};
        if (!model_loaded_) {
            std::string err_body = "{\"error\":{\"message\":\"No model loaded in Haven Sovereign Engine. Pass a model path on startup.\",\"type\":\"sovereign_engine_error\"}}";
            send_http_response(client_sock, "503 Service Unavailable", "application/json; charset=utf-8", err_body, cors_hdr);
            return;
        }

        size_t body_pos = request.find("\r\n\r\n");
        std::string body = (body_pos != std::string::npos) ? request.substr(body_pos + 4) : request;

        std::string requested_model = extract_json_string(body, "model");
        if (!requested_model.empty() && is_safe_model_token(requested_model)) {
            std::string cur_id = current_model_name_;
            if (cur_id.ends_with(".gguf")) cur_id = cur_id.substr(0, cur_id.length() - 5);
            if (requested_model != current_model_name_ && requested_model != cur_id) {
                std::string err;
                std::string target_path = "";
                std::error_code ec;
                for (const auto& dir : model_search_dirs_) {
                    std::string safe_cand;
                    if (resolve_safe_path(dir, requested_model, safe_cand) &&
                        std::filesystem::exists(safe_cand, ec) && !std::filesystem::is_directory(safe_cand, ec)) {
                        target_path = safe_cand; break;
                    }
                    if (!requested_model.ends_with(".gguf")) {
                        if (resolve_safe_path(dir, requested_model + ".gguf", safe_cand) &&
                            std::filesystem::exists(safe_cand, ec) && !std::filesystem::is_directory(safe_cand, ec)) {
                            target_path = safe_cand; break;
                        }
                    }
                }
                if (!target_path.empty() && target_path != current_model_path_) {
                    load_model_internal(target_path, err);
                }
            }
        }

        const auto& cfg = haven_engine_.get_config();
        if (cfg.vocab_size == 0 || cfg.max_context_length == 0) {
            std::string err_body = "{\"error\":{\"message\":\"Loaded model configuration is invalid.\",\"type\":\"sovereign_engine_error\"}}";
            send_http_response(client_sock, "503 Service Unavailable", "application/json; charset=utf-8", err_body, cors_hdr);
            return;
        }

        std::string active_model_id = current_model_name_.empty() ? "haven-chat-v5.0" : current_model_name_;
        if (active_model_id.ends_with(".gguf")) active_model_id = active_model_id.substr(0, active_model_id.length() - 5);

        bool stream = (body.find("\"stream\": true") != std::string::npos || body.find("\"stream\":true") != std::string::npos);

        // Parse request parameters strictly via HavenJson with RAII sampler restoration
        HavenJson req_json;
        const bool req_parsed = HavenJson::parse(body, req_json) && req_json.is_object();
        if (req_parsed) {
            if (const HavenJson* st = req_json.find("stream"); st && st->is_bool()) {
                stream = st->as_bool();
            }
        }

        bool enable_tools = default_enable_tools_ || (tpu_opts_.default_persona == "aura");
        bool enable_thinking = default_think_;
        int req_max_soft_tokens = default_max_soft_tokens_;
        bool inject_vault = inject_vault_memories_;
        if (req_parsed) {
            if (const HavenJson* et = req_json.find("enable_tools"); et && et->is_bool()) {
                enable_tools = et->as_bool();
            }
            if (const HavenJson* th = req_json.find("think"); th && th->is_bool()) {
                enable_thinking = th->as_bool();
            } else if (const HavenJson* rs = req_json.find("reasoning"); rs && rs->is_bool()) {
                enable_thinking = rs->as_bool();
            }
            if (const HavenJson* iv = req_json.find("inject_vault_memories"); iv && iv->is_bool()) {
                inject_vault = iv->as_bool();
            }
            if (const HavenJson* mst = req_json.find("max_soft_tokens"); mst && mst->is_number()) {
                req_max_soft_tokens = std::clamp(static_cast<int>(mst->as_double()), 70, 1120);
            }
        }
        if (tpu_opts_.disable_plugins) {
            enable_tools = false;
        }

        struct SamplerGuard {
            PersonaSampler& sampler;
            SamplerParams saved;
            explicit SamplerGuard(PersonaSampler& s) : sampler(s), saved(s.get_params()) {}
            ~SamplerGuard() { sampler.get_params() = saved; }
        } sampler_guard(haven_engine_.get_sampler());

        if (req_parsed) {
            auto& sp = haven_engine_.get_sampler().get_params();
            if (tpu_opts_.default_persona == "aura") {
                sp.enable_persona_penalties = true;
            }
            if (const HavenJson* v = req_json.find("temperature"); v && v->is_number()) {
                sp.temperature = std::clamp(static_cast<float>(v->as_double()), 0.0f, 5.0f);
            }
            if (const HavenJson* v = req_json.find("top_p"); v && v->is_number()) {
                sp.top_p = std::clamp(static_cast<float>(v->as_double()), 0.01f, 1.0f);
            }
            if (const HavenJson* v = req_json.find("top_k"); v && v->is_number()) {
                sp.top_k = std::clamp(static_cast<int>(std::llround(v->as_double())), 1, 10000);
            }
            if (const HavenJson* v = req_json.find("min_p"); v && v->is_number()) {
                sp.min_p = std::clamp(static_cast<float>(v->as_double()), 0.0f, 1.0f);
            }
            if (const HavenJson* v = req_json.find("repetition_penalty"); v && v->is_number()) {
                sp.repetition_penalty = std::clamp(static_cast<float>(v->as_double()), 0.5f, 5.0f);
            }
            if (const HavenJson* v = req_json.find("dry_multiplier"); v && v->is_number()) {
                sp.dry_multiplier = std::clamp(static_cast<float>(v->as_double()), 0.0f, 4.0f);
            }
            if (const HavenJson* v = req_json.find("dry_base"); v && v->is_number()) {
                sp.dry_base = std::clamp(static_cast<float>(v->as_double()), 1.0f, 4.0f);
            }
            if (const HavenJson* v = req_json.find("dry_allowed_length"); v && v->is_number()) {
                sp.dry_allowed_length = std::clamp(static_cast<int>(std::llround(v->as_double())), 1, 32);
            }
            if (const HavenJson* v = req_json.find("dry_penalty_last_n"); v && v->is_number()) {
                sp.dry_penalty_last_n = std::clamp(static_cast<int>(std::llround(v->as_double())), 16, 4096);
            }
        }
        int64_t eff_seed = sampler_seed_;
        if (req_parsed) {
            if (const HavenJson* sv = req_json.find("seed"); sv && sv->is_number()) {
                long long s_val = static_cast<long long>(std::llround(sv->as_double()));
                eff_seed = (s_val < 0) ? -1 : static_cast<int64_t>(std::min<long long>(s_val, 0xFFFFFFFFLL));
            }
        }
        if (eff_seed >= 0) {
            haven_engine_.get_sampler().seed(static_cast<uint32_t>(eff_seed));
        }

        int max_tokens = default_max_tokens_;
        std::string mt_str = extract_json_scalar(body, "max_tokens");
        if (mt_str.empty()) mt_str = extract_json_scalar(body, "n_predict");
        if (!mt_str.empty()) {
            int parsed_mt = 512;
            auto [p, ec] = std::from_chars(mt_str.data(), mt_str.data() + mt_str.size(), parsed_mt);
            if (ec == std::errc() && p == mt_str.data() + mt_str.size()) {
                max_tokens = parsed_mt;
            }
        }
        max_tokens = std::clamp(max_tokens, 1, 8192);

        struct PromptSegment {
            bool is_image = false;
            std::string text;
            std::shared_ptr<EncodedVisionImage> image;
            uint64_t image_hash = 0;
        };
        std::vector<PromptSegment> segments;
        auto push_text_seg = [&](const std::string& s) {
            if (s.empty()) return;
            if (!segments.empty() && !segments.back().is_image) {
                segments.back().text += s;
            } else {
                PromptSegment seg;
                seg.is_image = false;
                seg.text = s;
                segments.push_back(std::move(seg));
            }
        };

        bool has_images = false;
        bool has_system_turn = false;
        bool system_has_think = false;
        std::string raw_prompt = extract_json_string(body, "prompt");
        const bool raw_prompt_mode = !raw_prompt.empty();

        if (raw_prompt_mode) {
            push_text_seg(raw_prompt);
        } else {
            if (req_parsed) {
                if (const HavenJson* msgs = req_json.find("messages"); msgs && msgs->is_array()) {
                    for (const auto& m : msgs->as_array()) {
                        if (!m.is_object()) continue;
                        std::string role = map_gemma_role(m.get_string("role"));
                        if (role.empty()) continue;

                        const HavenJson* content_node = m.find("content");
                        if (!content_node) continue;

                        if (content_node->is_string()) {
                            const std::string& content = content_node->as_string();
                            if (content.empty()) continue;
                            if (role == "system") {
                                has_system_turn = true;
                                if (content.find("<|think|>") != std::string::npos) system_has_think = true;
                            }
                            push_text_seg("<|turn>" + role + "\n" + content + "<turn|>\n");
                        } else if (content_node->is_array()) {
                            std::vector<PromptSegment> msg_segs;
                            for (const auto& part : content_node->as_array()) {
                                if (!part.is_object()) continue;
                                const std::string ptype = part.get_string("type");
                                if (ptype == "text" || ptype == "input_text") {
                                    const std::string txt = part.get_string("text");
                                    if (!txt.empty()) {
                                        PromptSegment ps;
                                        ps.is_image = false;
                                        ps.text = txt;
                                        msg_segs.push_back(std::move(ps));
                                    }
                                } else if (ptype == "image_url" || ptype == "input_image") {
                                    std::string url;
                                    int soft_tok = req_max_soft_tokens;
                                    if (const HavenJson* iu = part.find("image_url"); iu) {
                                        if (iu->is_string()) {
                                            url = iu->as_string();
                                        } else if (iu->is_object()) {
                                            url = iu->get_string("url");
                                            const std::string detail = iu->get_string("detail");
                                            if (detail == "low") soft_tok = 140;
                                            else if (detail == "high") soft_tok = 560;
                                        }
                                    } else {
                                        url = part.get_string("url");
                                    }

                                    if (!haven_engine_.has_vision()) {
                                        std::string err_body = "{\"error\":{\"message\":\"Loaded model does not include an embedded Gemma 4 SigLIP vision tower. Load a single-file *-mmproj.gguf model (e.g. ava-4.5-26b-turbo-iq4xs-mmproj.gguf or gemma4.5-e4b-iq4xs-mmproj.gguf).\",\"type\":\"vision_not_supported\"}}";
                                        send_http_response(client_sock, "400 Bad Request", "application/json; charset=utf-8", err_body, cors_hdr);
                                        return;
                                    }
                                    if (tpu_onchip_active_) {
                                        std::string err_body = "{\"error\":{\"message\":\"Multimodal image_url prefill is supported on native AVX2 CPU and native CUDA backends (not yet wired for --tpu-onchip).\",\"type\":\"vision_backend_error\"}}";
                                        send_http_response(client_sock, "400 Bad Request", "application/json; charset=utf-8", err_body, cors_hdr);
                                        return;
                                    }

                                    const uint64_t url_hash = fnv1a_hash64(url.data(), url.size());
                                    std::shared_ptr<EncodedVisionImage> enc_ptr;
                                    for (const auto& ce : vision_cache_) {
                                        if (ce.hash == url_hash && ce.max_soft_tokens == soft_tok && ce.encoded) {
                                            enc_ptr = ce.encoded;
                                            break;
                                        }
                                    }
                                    if (!enc_ptr) {
                                        VisionImageRGB img_rgb;
                                        std::string img_err;
                                        // Security: strictly forbid local file paths over HTTP; only data:image/*;base64,... is allowed!
                                        if (!HavenVisionEncoder::decode_data_uri_or_path(url, img_rgb, img_err, false)) {
                                            std::string err_body = "{\"error\":{\"message\":\"Invalid image_url: " + escape_json_string(img_err) + "\",\"type\":\"invalid_image_error\"}}";
                                            send_http_response(client_sock, "400 Bad Request", "application/json; charset=utf-8", err_body, cors_hdr);
                                            return;
                                        }
                                        enc_ptr = std::make_shared<EncodedVisionImage>();
                                        if (!haven_engine_.get_vision_encoder().encode_image(img_rgb, *enc_ptr, img_err, soft_tok)) {
                                            std::string err_body = "{\"error\":{\"message\":\"Vision encoding failed: " + escape_json_string(img_err) + "\",\"type\":\"vision_encode_error\"}}";
                                            send_http_response(client_sock, "500 Internal Server Error", "application/json; charset=utf-8", err_body, cors_hdr);
                                            return;
                                        }
                                        std::cout << "👁️ [HavenServer] Encoded image " << enc_ptr->orig_width << "x" << enc_ptr->orig_height
                                                  << " -> " << enc_ptr->resized_width << "x" << enc_ptr->resized_height
                                                  << " (" << enc_ptr->num_soft_tokens << " soft tokens in "
                                                  << static_cast<int>(enc_ptr->encode_ms) << " ms)\n" << std::flush;
                                        if (vision_cache_.size() >= 4) vision_cache_.erase(vision_cache_.begin());
                                        vision_cache_.push_back(CachedVisionEntry{url_hash, soft_tok, enc_ptr});
                                    } else {
                                        std::cout << "👁️ [HavenServer] ⚡ Vision Embedding Cache Hit (" << enc_ptr->num_soft_tokens << " soft tokens, 0 ms)\n" << std::flush;
                                    }

                                    has_images = true;
                                    PromptSegment iseg;
                                    iseg.is_image = true;
                                    iseg.image = enc_ptr;
                                    iseg.image_hash = url_hash;
                                    msg_segs.push_back(std::move(iseg));
                                }
                            }
                            if (!msg_segs.empty()) {
                                if (role == "system") has_system_turn = true;
                                push_text_seg("<|turn>" + role + "\n");
                                for (auto& ms : msg_segs) {
                                    if (ms.is_image) segments.push_back(std::move(ms));
                                    else push_text_seg(ms.text);
                                }
                                push_text_seg("<turn|>\n");
                            }
                        }
                    }
                }
            } else {
                size_t msg_pos = 0;
                while ((msg_pos = body.find("{\"role\":", msg_pos)) != std::string::npos) {
                    size_t end_msg = body.find("}", msg_pos);
                    if (end_msg == std::string::npos) break;
                    std::string msg_chunk = body.substr(msg_pos, end_msg - msg_pos + 1);
                    std::string role = map_gemma_role(extract_json_string(msg_chunk, "role"));
                    std::string content = extract_json_string(msg_chunk, "content");
                    if (!role.empty() && !content.empty()) {
                        if (role == "system") {
                            has_system_turn = true;
                            if (content.find("<|think|>") != std::string::npos) system_has_think = true;
                        }
                        push_text_seg("<|turn>" + role + "\n" + content + "<turn|>\n");
                    }
                    msg_pos = end_msg + 1;
                }
            }

            if (segments.empty()) {
                push_text_seg("<|turn>user\nHello!<turn|>\n");
            }
            push_text_seg("<|turn>model\n");
        }

        // Opt-In Persona, Native Tools, HMB Vault Injection & Gemma 4 `<|think|>` System Prompt Injection
        std::string vault_ctx;
        if (inject_vault && !raw_prompt_mode) {
            const auto& mems = haven_engine_.get_memory_engine().get_all_memories();
            if (!mems.empty()) {
                std::vector<const MemoryAnchor*> ranked;
                ranked.reserve(mems.size());
                for (const auto& m : mems) ranked.push_back(&m);
                std::sort(ranked.begin(), ranked.end(), [](const MemoryAnchor* a, const MemoryAnchor* b) {
                    return a->emotional_salience > b->emotional_salience;
                });
                const size_t take = std::min<size_t>(3, ranked.size());
                vault_ctx = "<vault_memories>\n";
                for (size_t i = 0; i < take; ++i) {
                    vault_ctx += "- [" + ranked[i]->category + "] " + ranked[i]->concept_name + ": " + ranked[i]->text_content + "\n";
                }
                vault_ctx += "</vault_memories>\n";
            }
        }
        std::string tools_desc = (enable_tools && !raw_prompt_mode)
            ? haven_engine_.get_plugin_manager().get_tools_prompt_description()
            : "";
        if (!has_system_turn && !raw_prompt_mode) {
            std::string sys_inner;
            if (enable_thinking) sys_inner += "<|think|>\n";
            std::string persona_prompt = resolve_active_system_prompt();
            if (!persona_prompt.empty()) {
                sys_inner += persona_prompt;
            }
            if (!vault_ctx.empty()) {
                if (!sys_inner.empty() && sys_inner.back() != '\n') sys_inner += "\n";
                sys_inner += vault_ctx;
            }
            if (!tools_desc.empty()) {
                if (!sys_inner.empty() && sys_inner.back() != '\n') sys_inner += "\n";
                sys_inner += tools_desc;
            }
            if (!sys_inner.empty()) {
                if (sys_inner != "<|think|>\n" && sys_inner.back() == '\n') sys_inner.pop_back();
                std::string sys_turn = "<|turn>system\n" + sys_inner + "<turn|>\n";
                if (!segments.empty() && !segments.front().is_image) {
                    segments.front().text = sys_turn + segments.front().text;
                } else {
                    PromptSegment sseg;
                    sseg.is_image = false;
                    sseg.text = std::move(sys_turn);
                    segments.insert(segments.begin(), std::move(sseg));
                }
            }
        } else if (has_system_turn && !segments.empty() && !segments.front().is_image) {
            if (enable_thinking && !system_has_think) {
                size_t sys_pos = segments.front().text.find("<|turn>system\n");
                if (sys_pos != std::string::npos) {
                    segments.front().text.insert(sys_pos + 14, "<|think|>\n");
                }
            }
            if (!vault_ctx.empty()) {
                size_t sys_close = segments.front().text.find("<turn|>");
                if (sys_close != std::string::npos) {
                    segments.front().text.insert(sys_close, "\n" + vault_ctx);
                }
            }
            if (!tools_desc.empty()) {
                size_t sys_close = segments.front().text.find("<turn|>");
                if (sys_close != std::string::npos) {
                    segments.front().text.insert(sys_close, "\n" + tools_desc);
                }
            }
        }

        const int max_ctx = cuda_native_active_
            ? std::min<int>(static_cast<int>(cfg.max_context_length), cuda_engine_.get_config().max_seq_len)
            : (vulkan_native_active_
                ? std::min<int>(static_cast<int>(cfg.max_context_length), vulkan_engine_.get_config().max_seq_len)
                : (tpu_onchip_active_
                    ? std::min<int>(static_cast<int>(cfg.max_context_length), tpu_gemma4_.get_config().max_seq_len)
                    : static_cast<int>(cfg.max_context_length)));
        const size_t max_prompt_tokens = std::min<size_t>(8192, static_cast<size_t>(max_ctx > 1 ? max_ctx - 1 : 1));

        // Tokenize segments & assemble exact MultimodalEmbeddingSlice spans + 64-bit content signatures
        std::vector<uint32_t> tokens;
        std::vector<uint64_t> token_sigs;
        std::vector<MultimodalEmbeddingSlice> mm_slices;
        bool added_bos = false;
        const auto& vcfg = haven_engine_.get_vision_encoder().get_config();
        for (const auto& seg : segments) {
            if (!seg.is_image) {
                auto stoks = haven_engine_.tokenize(seg.text, !added_bos);
                added_bos = true;
                for (uint32_t tk : stoks) {
                    tokens.push_back(tk);
                    token_sigs.push_back(static_cast<uint64_t>(tk));
                }
            } else if (seg.image && seg.image->num_soft_tokens > 0) {
                if (!added_bos) {
                    tokens.push_back(haven_engine_.get_tokenizer().bos_token());
                    token_sigs.push_back(static_cast<uint64_t>(tokens.back()));
                    added_bos = true;
                }
                tokens.push_back(vcfg.boi_token_id);
                token_sigs.push_back(static_cast<uint64_t>(vcfg.boi_token_id));

                MultimodalEmbeddingSlice sl;
                sl.token_offset  = static_cast<int>(tokens.size());
                sl.num_tokens    = seg.image->num_soft_tokens;
                sl.embeddings    = seg.image->embeddings.data();
                sl.bidirectional = seg.image->use_bidirectional_swa;
                mm_slices.push_back(sl);

                for (int k = 0; k < seg.image->num_soft_tokens; ++k) {
                    tokens.push_back(vcfg.image_token_id);
                    const uint64_t sig = (1ULL << 63) | ((seg.image_hash ^ (static_cast<uint64_t>(k) * 0x9E3779B97F4A7C15ULL)) & 0x7FFFFFFFFFFFFFFFULL);
                    token_sigs.push_back(sig);
                }

                tokens.push_back(vcfg.eoi_token_id);
                token_sigs.push_back(static_cast<uint64_t>(vcfg.eoi_token_id));
            }
        }
        if (tokens.size() > max_prompt_tokens) {
            const size_t drop = tokens.size() - max_prompt_tokens;
            tokens.erase(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(drop));
            token_sigs.erase(token_sigs.begin(), token_sigs.begin() + static_cast<std::ptrdiff_t>(drop));
            const int D_emb = static_cast<int>(cfg.embedding_dim);
            std::vector<MultimodalEmbeddingSlice> kept_slices;
            for (auto sl : mm_slices) {
                const int new_start = sl.token_offset - static_cast<int>(drop);
                const int new_end   = sl.token_offset + sl.num_tokens - static_cast<int>(drop);
                if (new_end <= 0) continue;
                if (new_start < 0) {
                    const int trim = -new_start;
                    sl.embeddings += static_cast<size_t>(trim) * static_cast<size_t>(D_emb);
                    sl.num_tokens -= trim;
                    sl.token_offset = 0;
                } else {
                    sl.token_offset = new_start;
                }
                kept_slices.push_back(sl);
            }
            mm_slices = std::move(kept_slices);
        }
        (void)has_images;

        std::string accumulated_response = "";
        int completion_token_count = 0;

        // Content-Hashed KV Prefix Caching: Reuse already computed KV states for matching text AND image turns!
        size_t common_prefix = 0;
        const size_t cached_len = std::min(cached_tokens_.size(), cached_token_sigs_.size());
        while (common_prefix < cached_len &&
               common_prefix < tokens.size() &&
               cached_tokens_[common_prefix] == tokens[common_prefix] &&
               cached_token_sigs_[common_prefix] == token_sigs[common_prefix]) {
            common_prefix++;
        }
        // Never resume mid-span inside a bidirectional image block
        for (const auto& sl : mm_slices) {
            if (!sl.bidirectional) continue;
            const size_t s0 = static_cast<size_t>(sl.token_offset);
            const size_t s1 = static_cast<size_t>(sl.token_offset + sl.num_tokens);
            if (common_prefix > s0 && common_prefix < s1) {
                common_prefix = s0;
            }
        }
        // Always evaluate at least the final prompt token so logits are freshly populated
        if (common_prefix > 0 && common_prefix == tokens.size()) {
            common_prefix--;
        }
        if (common_prefix > 0) {
            std::cout << "⚡ [HavenServer] KV Prefix Cache Hit: reused " << common_prefix
                      << "/" << tokens.size() << " prompt tokens\n" << std::flush;
        }

        int active_pos = static_cast<int>(common_prefix);
        if (!tpu_onchip_active_ && !cuda_native_active_ && !vulkan_native_active_) {
            if (common_prefix == 0) {
                haven_engine_.get_kv_cache().reset();
            } else {
                haven_engine_.get_kv_cache().truncate(active_pos);
            }
        } else if (cuda_native_active_ && common_prefix == 0) {
            cuda_engine_.reset_kv_cache();
        } else if (vulkan_native_active_ && common_prefix == 0) {
            vulkan_engine_.reset_kv_cache();
        }

        std::vector<float> logits(cfg.vocab_size, 0.0f);

        auto forward_one_step = [&](uint32_t tok, int pos, bool want_logits) -> bool {
            if (cuda_native_active_) {
                if (!cuda_engine_.forward_decode(tok, pos, want_logits ? logits.data() : nullptr, nullptr)) {
                    std::cerr << "[HavenServer] Native CUDA forward_decode failed: " << cuda_engine_.get_last_error() << "\n" << std::flush;
                    return false;
                }
                return true;
            }
            if (vulkan_native_active_) {
                if (!vulkan_engine_.forward_decode(tok, pos, want_logits ? logits.data() : nullptr, nullptr)) {
                    std::cerr << "[HavenServer] Native Vulkan forward_decode failed: " << vulkan_engine_.get_last_error() << "\n" << std::flush;
                    return false;
                }
                return true;
            }
            if (tpu_onchip_active_) {
                std::vector<uint32_t> nxt;
                if (!tpu_gemma4_.decode_step({tok}, pos, want_logits ? &logits : nullptr, nxt)) {
                    std::cerr << "[HavenServer] TPU decode_step failed: " << tpu_gemma4_.get_last_error() << "\n" << std::flush;
                    return false;
                }
                return true;
            }
            haven_engine_.forward(tok, pos, want_logits ? logits.data() : nullptr);
            return true;
        };

        auto build_shifted_slices = [&](size_t off, size_t len) {
            std::vector<MultimodalEmbeddingSlice> out;
            const int D_emb = static_cast<int>(cfg.embedding_dim);
            for (const auto& sl : mm_slices) {
                const int ov0 = std::max(static_cast<int>(off), sl.token_offset);
                const int ov1 = std::min(static_cast<int>(off + len), sl.token_offset + sl.num_tokens);
                if (ov1 > ov0) {
                    MultimodalEmbeddingSlice loc;
                    loc.token_offset  = ov0 - static_cast<int>(off);
                    loc.num_tokens    = ov1 - ov0;
                    loc.embeddings    = sl.embeddings + static_cast<size_t>(ov0 - sl.token_offset) * static_cast<size_t>(D_emb);
                    loc.bidirectional = sl.bidirectional;
                    out.push_back(loc);
                }
            }
            return out;
        };

        bool aborted_during_prefill = false;
        size_t prefilled_count = common_prefix;
        if (cuda_native_active_) {
            if (is_client_disconnected(client_sock)) {
                aborted_during_prefill = true;
            } else if (common_prefix < tokens.size() && active_pos < max_ctx) {
                size_t max_new = static_cast<size_t>(max_ctx - active_pos);
                size_t count = std::min(tokens.size() - common_prefix, max_new);
                std::vector<uint32_t> suffix(tokens.begin() + static_cast<std::ptrdiff_t>(common_prefix),
                                             tokens.begin() + static_cast<std::ptrdiff_t>(common_prefix + count));
                auto shifted = build_shifted_slices(common_prefix, count);
                bool ok_pf = shifted.empty()
                    ? cuda_engine_.forward_prefill(suffix, active_pos, logits.data(), nullptr)
                    : cuda_engine_.forward_prefill_multimodal(suffix, active_pos, shifted, logits.data(), nullptr);
                if (!ok_pf) {
                    std::string err_body = "{\"error\":{\"message\":\"Native CUDA prefill failed: " + escape_json_string(cuda_engine_.get_last_error()) + "\",\"type\":\"cuda_engine_error\"}}";
                    send_http_response(client_sock, "500 Internal Server Error", "application/json; charset=utf-8", err_body, cors_hdr);
                    cached_tokens_.clear();
                    cached_token_sigs_.clear();
                    return;
                }
                active_pos += static_cast<int>(count);
                prefilled_count = common_prefix + count;
            }
        } else if (vulkan_native_active_) {
            if (is_client_disconnected(client_sock)) {
                aborted_during_prefill = true;
            } else if (common_prefix < tokens.size() && active_pos < max_ctx) {
                size_t max_new = static_cast<size_t>(max_ctx - active_pos);
                size_t count = std::min(tokens.size() - common_prefix, max_new);
                std::vector<uint32_t> suffix(tokens.begin() + static_cast<std::ptrdiff_t>(common_prefix),
                                             tokens.begin() + static_cast<std::ptrdiff_t>(common_prefix + count));
                auto shifted = build_shifted_slices(common_prefix, count);
                bool ok_pf = shifted.empty()
                    ? vulkan_engine_.forward_prefill(suffix, active_pos, logits.data(), nullptr)
                    : vulkan_engine_.forward_prefill_multimodal(suffix, active_pos, shifted, logits.data(), nullptr);
                if (!ok_pf) {
                    std::string err_body = "{\"error\":{\"message\":\"Native Vulkan prefill failed: " + escape_json_string(vulkan_engine_.get_last_error()) + "\",\"type\":\"vulkan_engine_error\"}}";
                    send_http_response(client_sock, "500 Internal Server Error", "application/json; charset=utf-8", err_body, cors_hdr);
                    cached_tokens_.clear();
                    cached_token_sigs_.clear();
                    return;
                }
                active_pos += static_cast<int>(count);
                prefilled_count = common_prefix + count;
            }
        } else if (tpu_onchip_active_) {
            if (is_client_disconnected(client_sock)) {
                aborted_during_prefill = true;
            } else if (common_prefix < tokens.size() && active_pos < max_ctx) {
                size_t max_new = static_cast<size_t>(max_ctx - active_pos);
                size_t count = std::min(tokens.size() - common_prefix, max_new);
                std::vector<uint32_t> suffix(tokens.begin() + static_cast<std::ptrdiff_t>(common_prefix),
                                             tokens.begin() + static_cast<std::ptrdiff_t>(common_prefix + count));
                if (!tpu_gemma4_.prefill_prompt(suffix, active_pos, &logits, nullptr)) {
                    std::string err_body = "{\"error\":{\"message\":\"TPU on-chip prefill failed: " + escape_json_string(tpu_gemma4_.get_last_error()) + "\",\"type\":\"tpu_engine_error\"}}";
                    send_http_response(client_sock, "500 Internal Server Error", "application/json; charset=utf-8", err_body, cors_hdr);
                    cached_tokens_.clear();
                    cached_token_sigs_.clear();
                    return;
                }
                active_pos += static_cast<int>(count);
                prefilled_count = common_prefix + count;
            }
        } else {
            if (!mm_slices.empty()) {
                // Multimodal prefill: delegate full suffix to forward_batch_multimodal so bidirectional vision spans never split across chunks!
                if (is_client_disconnected(client_sock)) {
                    aborted_during_prefill = true;
                } else if (common_prefix < tokens.size() && active_pos < max_ctx) {
                    const size_t avail = static_cast<size_t>(max_ctx - active_pos);
                    const size_t count = std::min(tokens.size() - common_prefix, avail);
                    auto shifted = build_shifted_slices(common_prefix, count);
                    haven_engine_.forward_batch_multimodal(
                        tokens.data() + common_prefix,
                        static_cast<int>(count),
                        active_pos,
                        shifted,
                        logits.data());
                    active_pos += static_cast<int>(count);
                    prefilled_count = common_prefix + count;
                }
            } else {
                // Chunked batched GEMM CPU prefill (256-320 token chunks stream MoE/Dense weights ONCE while keeping client-abort checks responsive!)
                const size_t CPU_PREFILL_CHUNK = (cfg.expert_count > 0) ? 320ULL : 256ULL;
                size_t i = common_prefix;
                while (i < tokens.size() && active_pos < max_ctx) {
                    if (is_client_disconnected(client_sock)) {
                        aborted_during_prefill = true;
                        break;
                    }
                    const size_t avail = static_cast<size_t>(max_ctx - active_pos);
                    const size_t chunk_len = std::min({CPU_PREFILL_CHUNK, tokens.size() - i, avail});
                    const bool is_last_chunk = (i + chunk_len == tokens.size()) || (active_pos + static_cast<int>(chunk_len) == max_ctx);
                    haven_engine_.forward_batch(tokens.data() + i, static_cast<int>(chunk_len), active_pos, is_last_chunk ? logits.data() : nullptr);
                    active_pos += static_cast<int>(chunk_len);
                    i += chunk_len;
                    prefilled_count = i;
                }
            }
        }

        if (aborted_during_prefill) {
            cached_tokens_.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(prefilled_count));
            cached_token_sigs_.assign(token_sigs.begin(), token_sigs.begin() + static_cast<std::ptrdiff_t>(prefilled_count));
            if (!tpu_onchip_active_ && !cuda_native_active_ && !vulkan_native_active_) haven_engine_.get_kv_cache().truncate(active_pos);
            return;
        }

        cached_tokens_.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(prefilled_count));
        cached_token_sigs_.assign(token_sigs.begin(), token_sigs.begin() + static_cast<std::ptrdiff_t>(prefilled_count));

        std::vector<uint32_t> context_history;
        size_t start_h = (tokens.size() > 64) ? (tokens.size() - 64) : 0;
        for (size_t i = start_h; i < tokens.size(); ++i) {
            context_history.push_back(tokens[i]);
        }

        const int MAX_TOOL_DEPTH = 3;
        int tool_depth = 0;
        std::string model_only_response;

        if (stream) {
            std::string sse_hdr = "HTTP/1.1 200 OK\r\n"
                                  "Content-Type: text/event-stream\r\n"
                                  "Cache-Control: no-cache\r\n"
                                  "X-Content-Type-Options: nosniff\r\n"
                                  "Connection: close\r\n"
                                  + cors_hdr + "\r\n";
            send_all(client_sock, sse_hdr.c_str(), static_cast<int>(sse_hdr.length()));

            bool client_disconnected = false;
            Gemma4ReasoningParser reasoning_parser;
            auto emit_sse_delta = [&](const std::string& r_delta, const std::string& c_delta) -> bool {
                if (!r_delta.empty()) {
                    std::string esc_r = escape_json_string(r_delta);
                    std::string chunk = "data: {\"id\":\"chatcmpl-haven-sovereign\",\"object\":\"chat.completion.chunk\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"" + esc_r + "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_all(client_sock, chunk.c_str(), static_cast<int>(chunk.length()))) {
                        client_disconnected = true;
                        return false;
                    }
                }
                if (!c_delta.empty()) {
                    std::string esc_text = escape_json_string(c_delta);
                    std::string chunk = "data: {\"content\":\"" + esc_text + "\",\"id\":\"chatcmpl-haven-sovereign\",\"object\":\"chat.completion.chunk\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + esc_text + "\"},\"finish_reason\":null}]}\n\n";
                    if (!send_all(client_sock, chunk.c_str(), static_cast<int>(chunk.length()))) {
                        client_disconnected = true;
                        return false;
                    }
                }
                return true;
            };
            auto stream_safe_text = [&](const std::string& safe) -> bool {
                std::string r_delta, c_delta;
                reasoning_parser.feed(safe, r_delta, c_delta);
                return emit_sse_delta(r_delta, c_delta);
            };
            while (tool_depth <= MAX_TOOL_DEPTH && active_pos < max_ctx && !client_disconnected) {
                std::string phase_output = "";
                size_t stream_cursor = 0;

                // Returns trailing byte count if `s` ends with a proper prefix of `<|tool_call|>` or `<tool_call>`
                auto trailing_tool_prefix_len = [](const std::string& s) -> size_t {
                    static constexpr const char* kTags[] = {"<|tool_call|>", "<tool_call>"};
                    size_t best = 0;
                    for (const char* tag : kTags) {
                        const size_t tlen = std::strlen(tag);
                        const size_t max_check = std::min(s.size(), tlen - 1);
                        for (size_t k = max_check; k > best; --k) {
                            if (s.compare(s.size() - k, k, tag, k) == 0) {
                                best = k;
                                break;
                            }
                        }
                    }
                    return best;
                };

                for (int gen = 0; gen < max_tokens && active_pos < max_ctx; ++gen) {
                    if (is_client_disconnected(client_sock)) {
                        client_disconnected = true;
                        break;
                    }
                    uint32_t next_tok = haven_engine_.get_sampler().sample(
                        logits.data(), cfg.vocab_size, context_history);
                    context_history.push_back(next_tok);
                    completion_token_count++;

                    // Stop conditions
                    if (haven_engine_.get_tokenizer().is_stop_token(next_tok)) {
                        break;
                    }

                    std::string piece = haven_engine_.detokenize(next_tok);
                    if (piece.find("<turn|>") != std::string::npos || 
                        piece.find("<end_of_turn>") != std::string::npos || 
                        piece.find("<eos>") != std::string::npos || 
                        piece.find("<|turn") != std::string::npos || 
                        piece.find("<start_of_turn>") != std::string::npos) {
                        break;
                    }

                    phase_output += piece;

                    // Check if tool call is starting or in-flight
                    size_t tc_start = phase_output.find("<|tool_call|>");
                    size_t tag_len = 13;
                    if (tc_start == std::string::npos) {
                        tc_start = phase_output.find("<tool_call>");
                        tag_len = 11;
                    }
                    bool tool_call_complete = false;
                    if (tc_start != std::string::npos) {
                        // Stream any non-tool text strictly before the tool call tag
                        if (stream_cursor < tc_start) {
                            std::string safe = phase_output.substr(stream_cursor, tc_start - stream_cursor);
                            if (!stream_safe_text(safe)) {
                                break;
                            }
                            stream_cursor = tc_start;
                        }
                        size_t act_start = tc_start + tag_len;
                        size_t tc_end = phase_output.find("<|tool_call|>", act_start);
                        if (tc_end == std::string::npos) tc_end = phase_output.find("</tool_call>", act_start);
                        if (tc_end == std::string::npos) tc_end = phase_output.find("<tool_call>", act_start);
                        if (tc_end != std::string::npos) {
                            tool_call_complete = true;
                        }
                    } else {
                        // Stream immediately, holding back ONLY an exact trailing prefix of `<|tool_call|>` / `<tool_call>`
                        std::string unstreamed = phase_output.substr(stream_cursor);
                        size_t hold = trailing_tool_prefix_len(unstreamed);
                        size_t emit_len = unstreamed.size() - hold;
                        if (emit_len > 0) {
                            std::string safe = unstreamed.substr(0, emit_len);
                            if (!stream_safe_text(safe)) {
                                break;
                            }
                            stream_cursor += emit_len;
                        }
                    }

                    if (!forward_one_step(next_tok, active_pos++, true)) {
                        client_disconnected = true;
                        break;
                    }
                    cached_tokens_.push_back(next_tok);
                    cached_token_sigs_.push_back(static_cast<uint64_t>(next_tok));

                    if (tool_call_complete) {
                        break;
                    }
                }

                if (client_disconnected) break;

                // Inspect phase_output for tool calls
                size_t tc_pos = phase_output.find("<|tool_call|>");
                size_t tag_len = 13;
                if (tc_pos == std::string::npos) {
                    tc_pos = phase_output.find("<tool_call>");
                    tag_len = 11;
                }
                if (!tpu_opts_.disable_plugins && tc_pos != std::string::npos && tool_depth < MAX_TOOL_DEPTH) {
                    size_t act_start = tc_pos + tag_len;
                    size_t tc_end = phase_output.find("<|tool_call|>", act_start);
                    if (tc_end == std::string::npos) tc_end = phase_output.find("</tool_call>", act_start);
                    if (tc_end == std::string::npos) tc_end = phase_output.find("<tool_call>", act_start);
                    std::string call_str = (tc_end != std::string::npos)
                        ? phase_output.substr(act_start, tc_end - act_start)
                        : phase_output.substr(act_start);

                    size_t tt = call_str.find("<turn|>");
                    if (tt != std::string::npos) call_str = call_str.substr(0, tt);
                    tt = call_str.find("<end_of_turn>");
                    if (tt != std::string::npos) call_str = call_str.substr(0, tt);
                    tt = call_str.find("<eos>");
                    if (tt != std::string::npos) call_str = call_str.substr(0, tt);

                    size_t f = call_str.find_first_not_of(" \t\r\n");
                    size_t l = call_str.find_last_not_of(" \t\r\n");
                    std::string tool_action = "";
                    std::string tool_payload = "";
                    if (f != std::string::npos && l != std::string::npos) {
                        call_str = call_str.substr(f, l - f + 1);
                        size_t sp = call_str.find(' ');
                        if (sp != std::string::npos) {
                            tool_action = call_str.substr(0, sp);
                            tool_payload = call_str.substr(sp + 1);
                        } else {
                            tool_action = call_str;
                        }
                    }

                    if (!tool_action.empty()) {
                        std::string text_before = phase_output.substr(0, tc_pos);
                        accumulated_response += text_before;
                        model_only_response += text_before;

                        // Execute sovereign tool via PluginManager
                        std::string tool_output;
                        std::cout << "\n⚡ [Autonomous ReAct] Executing Tool (" << (tool_depth + 1) << "/" << MAX_TOOL_DEPTH << "): " 
                                  << tool_action << " [" << tool_payload << "]\n";
                        bool ok = haven_engine_.get_plugin_manager().dispatch_tool_execution(tool_action, tool_payload, tool_output);
                        if (!ok && tool_output.empty()) {
                            tool_output = "Tool execution failed or unknown action: " + tool_action;
                        }
                        if (tool_output.length() > 4000) {
                            tool_output = tool_output.substr(0, 4000) + "\n... [truncated for context brevity]";
                        }

                        // Stream observation card to user
                        std::string obs_card = "\n\n> ⚡ **Native Action:** `" + tool_action + (!tool_payload.empty() ? (" `" + tool_payload + "`") : "") + "**\n\n```sovereign-tool\n" + tool_output + "\n```\n\n";
                        accumulated_response += obs_card;
                        std::string esc_card = escape_json_string(obs_card);
                        std::string card_chunk = "data: {\"content\":\"" + esc_card + "\",\"id\":\"chatcmpl-haven-sovereign\",\"object\":\"chat.completion.chunk\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + esc_card + "\"},\"finish_reason\":null}]}\n\n";
                        send_all(client_sock, card_chunk.c_str(), static_cast<int>(card_chunk.length()));

                        // Feed tool output back into KV Cache
                        std::string tool_turn = "<turn|>\n<|turn>tool\n" + tool_output + "<turn|>\n<|turn>model\n";
                        auto tool_tokens = haven_engine_.tokenize(tool_turn, false);
                        if (cuda_native_active_) {
                            size_t avail = static_cast<size_t>(std::max(0, max_ctx - active_pos));
                            size_t cnt = std::min(tool_tokens.size(), avail);
                            if (cnt > 0) {
                                std::vector<uint32_t> chunk(tool_tokens.begin(), tool_tokens.begin() + cnt);
                                if (cuda_engine_.forward_prefill(chunk, active_pos, logits.data(), nullptr)) {
                                    active_pos += static_cast<int>(cnt);
                                    for (uint32_t tk : chunk) {
                                        cached_tokens_.push_back(tk);
                                        cached_token_sigs_.push_back(static_cast<uint64_t>(tk));
                                        context_history.push_back(tk);
                                    }
                                }
                            }
                        } else if (vulkan_native_active_) {
                            size_t avail = static_cast<size_t>(std::max(0, max_ctx - active_pos));
                            size_t cnt = std::min(tool_tokens.size(), avail);
                            if (cnt > 0) {
                                std::vector<uint32_t> chunk(tool_tokens.begin(), tool_tokens.begin() + cnt);
                                if (vulkan_engine_.forward_prefill(chunk, active_pos, logits.data(), nullptr)) {
                                    active_pos += static_cast<int>(cnt);
                                    for (uint32_t tk : chunk) {
                                        cached_tokens_.push_back(tk);
                                        cached_token_sigs_.push_back(static_cast<uint64_t>(tk));
                                        context_history.push_back(tk);
                                    }
                                }
                            }
                        } else if (tpu_onchip_active_) {
                            size_t avail = static_cast<size_t>(std::max(0, max_ctx - active_pos));
                            size_t cnt = std::min(tool_tokens.size(), avail);
                            if (cnt > 0) {
                                std::vector<uint32_t> chunk(tool_tokens.begin(), tool_tokens.begin() + cnt);
                                if (tpu_gemma4_.prefill_prompt(chunk, active_pos, &logits, nullptr)) {
                                    active_pos += static_cast<int>(cnt);
                                    for (uint32_t tk : chunk) {
                                        cached_tokens_.push_back(tk);
                                        cached_token_sigs_.push_back(static_cast<uint64_t>(tk));
                                        context_history.push_back(tk);
                                    }
                                }
                            }
                        } else {
                            size_t avail = static_cast<size_t>(std::max(0, max_ctx - active_pos));
                            size_t cnt = std::min(tool_tokens.size(), avail);
                            if (cnt > 0) {
                                haven_engine_.forward_batch(tool_tokens.data(), static_cast<int>(cnt), active_pos, logits.data());
                                active_pos += static_cast<int>(cnt);
                                for (size_t ti = 0; ti < cnt; ++ti) {
                                    cached_tokens_.push_back(tool_tokens[ti]);
                                    cached_token_sigs_.push_back(static_cast<uint64_t>(tool_tokens[ti]));
                                    context_history.push_back(tool_tokens[ti]);
                                }
                            }
                        }

                        tool_depth++;
                        continue; // Loop again for companion response!
                    }
                }

                // If no tool call, flush any remaining unstreamed text
                if (stream_cursor < phase_output.length()) {
                    std::string remaining = phase_output.substr(stream_cursor);
                    stream_safe_text(remaining);
                }
                accumulated_response += phase_output;
                model_only_response += phase_output;
                break; // Finished generation
            }

            if (!client_disconnected) {
                std::string r_rem, c_rem;
                reasoning_parser.flush(r_rem, c_rem);
                emit_sse_delta(r_rem, c_rem);
                std::string done_chunk = "data: {\"id\":\"chatcmpl-haven-sovereign\",\"object\":\"chat.completion.chunk\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                send_all(client_sock, done_chunk.c_str(), static_cast<int>(done_chunk.length()));
            }
        } else {
            bool client_disconnected = false;
            while (tool_depth <= MAX_TOOL_DEPTH && active_pos < max_ctx && !client_disconnected) {
                std::string phase_output = "";
                for (int gen = 0; gen < max_tokens && active_pos < max_ctx; ++gen) {
                    if (is_client_disconnected(client_sock)) {
                        client_disconnected = true;
                        break;
                    }
                    uint32_t next_tok = haven_engine_.get_sampler().sample(
                        logits.data(), cfg.vocab_size, context_history);
                    context_history.push_back(next_tok);
                    completion_token_count++;

                    if (haven_engine_.get_tokenizer().is_stop_token(next_tok)) {
                        break;
                    }

                    std::string piece = haven_engine_.detokenize(next_tok);
                    if (piece.find("<turn|>") != std::string::npos || 
                        piece.find("<end_of_turn>") != std::string::npos || 
                        piece.find("<eos>") != std::string::npos || 
                        piece.find("<|turn") != std::string::npos || 
                        piece.find("<start_of_turn>") != std::string::npos) {
                        break;
                    }

                    phase_output += piece;
                    if (!forward_one_step(next_tok, active_pos++, true)) {
                        client_disconnected = true;
                        break;
                    }
                    cached_tokens_.push_back(next_tok);
                    cached_token_sigs_.push_back(static_cast<uint64_t>(next_tok));

                    size_t tc_start = phase_output.find("<|tool_call|>");
                    size_t tag_len = 13;
                    if (tc_start == std::string::npos) {
                        tc_start = phase_output.find("<tool_call>");
                        tag_len = 11;
                    }
                    if (tc_start != std::string::npos) {
                        size_t act_start = tc_start + tag_len;
                        size_t tc_end = phase_output.find("<|tool_call|>", act_start);
                        if (tc_end == std::string::npos) tc_end = phase_output.find("</tool_call>", act_start);
                        if (tc_end == std::string::npos) tc_end = phase_output.find("<tool_call>", act_start);
                        if (tc_end != std::string::npos) {
                            break;
                        }
                    }
                }

                if (client_disconnected) break;

                // Inspect phase_output for tool calls
                size_t tc_pos = phase_output.find("<|tool_call|>");
                size_t tag_len = 13;
                if (tc_pos == std::string::npos) {
                    tc_pos = phase_output.find("<tool_call>");
                    tag_len = 11;
                }
                if (!tpu_opts_.disable_plugins && tc_pos != std::string::npos && tool_depth < MAX_TOOL_DEPTH) {
                    size_t act_start = tc_pos + tag_len;
                    size_t tc_end = phase_output.find("<|tool_call|>", act_start);
                    if (tc_end == std::string::npos) tc_end = phase_output.find("</tool_call>", act_start);
                    if (tc_end == std::string::npos) tc_end = phase_output.find("<tool_call>", act_start);
                    std::string call_str = (tc_end != std::string::npos)
                        ? phase_output.substr(act_start, tc_end - act_start)
                        : phase_output.substr(act_start);

                    size_t tt = call_str.find("<turn|>");
                    if (tt != std::string::npos) call_str = call_str.substr(0, tt);
                    tt = call_str.find("<end_of_turn>");
                    if (tt != std::string::npos) call_str = call_str.substr(0, tt);
                    tt = call_str.find("<eos>");
                    if (tt != std::string::npos) call_str = call_str.substr(0, tt);

                    size_t f = call_str.find_first_not_of(" \t\r\n");
                    size_t l = call_str.find_last_not_of(" \t\r\n");
                    std::string tool_action = "";
                    std::string tool_payload = "";
                    if (f != std::string::npos && l != std::string::npos) {
                        call_str = call_str.substr(f, l - f + 1);
                        size_t sp = call_str.find(' ');
                        if (sp != std::string::npos) {
                            tool_action = call_str.substr(0, sp);
                            tool_payload = call_str.substr(sp + 1);
                        } else {
                            tool_action = call_str;
                        }
                    }

                    if (!tool_action.empty()) {
                        std::string text_before = phase_output.substr(0, tc_pos);
                        accumulated_response += text_before;
                        model_only_response += text_before;

                        std::string tool_output;
                        std::cout << "\n⚡ [Autonomous ReAct] Executing Tool (" << (tool_depth + 1) << "/" << MAX_TOOL_DEPTH << "): " 
                                  << tool_action << " [" << tool_payload << "]\n";
                        bool ok = haven_engine_.get_plugin_manager().dispatch_tool_execution(tool_action, tool_payload, tool_output);
                        if (!ok && tool_output.empty()) {
                            tool_output = "Tool execution failed or unknown action: " + tool_action;
                        }
                        if (tool_output.length() > 4000) {
                            tool_output = tool_output.substr(0, 4000) + "\n... [truncated for context brevity]";
                        }

                        std::string obs_card = "\n\n> ⚡ **Native Action:** `" + tool_action + (!tool_payload.empty() ? (" `" + tool_payload + "`") : "") + "**\n\n```sovereign-tool\n" + tool_output + "\n```\n\n";
                        accumulated_response += obs_card;

                        std::string tool_turn = "<turn|>\n<|turn>tool\n" + tool_output + "<turn|>\n<|turn>model\n";
                        auto tool_tokens = haven_engine_.tokenize(tool_turn, false);
                        if (cuda_native_active_) {
                            size_t avail = static_cast<size_t>(std::max(0, max_ctx - active_pos));
                            size_t cnt = std::min(tool_tokens.size(), avail);
                            if (cnt > 0) {
                                std::vector<uint32_t> chunk(tool_tokens.begin(), tool_tokens.begin() + cnt);
                                if (cuda_engine_.forward_prefill(chunk, active_pos, logits.data(), nullptr)) {
                                    active_pos += static_cast<int>(cnt);
                                    for (uint32_t tk : chunk) {
                                        cached_tokens_.push_back(tk);
                                        cached_token_sigs_.push_back(static_cast<uint64_t>(tk));
                                        context_history.push_back(tk);
                                    }
                                }
                            }
                        } else if (vulkan_native_active_) {
                            size_t avail = static_cast<size_t>(std::max(0, max_ctx - active_pos));
                            size_t cnt = std::min(tool_tokens.size(), avail);
                            if (cnt > 0) {
                                std::vector<uint32_t> chunk(tool_tokens.begin(), tool_tokens.begin() + cnt);
                                if (vulkan_engine_.forward_prefill(chunk, active_pos, logits.data(), nullptr)) {
                                    active_pos += static_cast<int>(cnt);
                                    for (uint32_t tk : chunk) {
                                        cached_tokens_.push_back(tk);
                                        cached_token_sigs_.push_back(static_cast<uint64_t>(tk));
                                        context_history.push_back(tk);
                                    }
                                }
                            }
                        } else if (tpu_onchip_active_) {
                            size_t avail = static_cast<size_t>(std::max(0, max_ctx - active_pos));
                            size_t cnt = std::min(tool_tokens.size(), avail);
                            if (cnt > 0) {
                                std::vector<uint32_t> chunk(tool_tokens.begin(), tool_tokens.begin() + cnt);
                                if (tpu_gemma4_.prefill_prompt(chunk, active_pos, &logits, nullptr)) {
                                    active_pos += static_cast<int>(cnt);
                                    for (uint32_t tk : chunk) {
                                        cached_tokens_.push_back(tk);
                                        cached_token_sigs_.push_back(static_cast<uint64_t>(tk));
                                        context_history.push_back(tk);
                                    }
                                }
                            }
                        } else {
                            size_t avail = static_cast<size_t>(std::max(0, max_ctx - active_pos));
                            size_t cnt = std::min(tool_tokens.size(), avail);
                            if (cnt > 0) {
                                haven_engine_.forward_batch(tool_tokens.data(), static_cast<int>(cnt), active_pos, logits.data());
                                active_pos += static_cast<int>(cnt);
                                for (size_t ti = 0; ti < cnt; ++ti) {
                                    cached_tokens_.push_back(tool_tokens[ti]);
                                    cached_token_sigs_.push_back(static_cast<uint64_t>(tool_tokens[ti]));
                                    context_history.push_back(tool_tokens[ti]);
                                }
                            }
                        }

                        tool_depth++;
                        continue;
                    }
                }

                accumulated_response += phase_output;
                model_only_response += phase_output;
                break;
            }

            if (!client_disconnected) {
                std::string reasoning_text, visible_text;
                Gemma4ReasoningParser::split(accumulated_response, reasoning_text, visible_text);
                std::string esc_content = escape_json_string(visible_text);
                std::string reasoning_field = reasoning_text.empty() ? "" : (",\"reasoning_content\":\"" + escape_json_string(reasoning_text) + "\"");
                std::string json_resp = "{\"id\":\"chatcmpl-haven-sovereign\",\"object\":\"chat.completion\",\"model\":\"" + escape_json_string(active_model_id) + "\",\"content\":\"" + esc_content + "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" + esc_content + "\"" + reasoning_field + "},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(tokens.size()) + ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(common_prefix) + "},\"completion_tokens\":" + std::to_string(completion_token_count) + ",\"total_tokens\":" + std::to_string(tokens.size() + static_cast<size_t>(completion_token_count)) + "}}";

                send_http_response(client_sock, "200 OK", "application/json; charset=utf-8", json_resp, cors_hdr);
            }
        }

#ifdef _WIN32
        SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
        EmptyWorkingSet(GetCurrentProcess());
#endif

        // Scan ONLY model-generated spans (never untrusted tool outputs) to prevent indirect injection
        if (!model_only_response.empty()) {
            process_server_side_tools(model_only_response);
        }
    }

    void handle_client(socket_t sock) {
        // Enforce socket read/write timeouts to neutralize Slowloris / stalled-socket DoS
#ifdef _WIN32
        DWORD rcv_to = 15000;
        DWORD snd_to = 30000;
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
        setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&snd_to), sizeof(snd_to));
#else
        timeval rcv_to{15, 0};
        timeval snd_to{30, 0};
        setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
        setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &snd_to, sizeof(snd_to));
#endif

        constexpr size_t MAX_HTTP_HEADER = 65536;
        constexpr uint64_t MAX_HTTP_PAYLOAD = 32ULL * 1024 * 1024;

        std::string request;
        char buffer[16384];
        size_t header_end = std::string::npos;
        bool headers_parsed = false;
        bool has_content_length = false;
        uint64_t parsed_content_length = 0;
        size_t expected_total = 0;

        while (true) {
#ifdef _WIN32
            int bytes_read = recv(sock, buffer, sizeof(buffer), 0);
#else
            int bytes_read = static_cast<int>(read(sock, buffer, sizeof(buffer)));
#endif
            if (bytes_read <= 0) break;
            request.append(buffer, static_cast<size_t>(bytes_read));

            if (!headers_parsed) {
                header_end = request.find("\r\n\r\n");
                if (header_end == std::string::npos) {
                    if (request.size() > MAX_HTTP_HEADER) {
                        send_http_response(sock, "431 Request Header Fields Too Large", "text/plain", "Request headers exceed 64 KiB limit");
                        close_socket(sock);
                        return;
                    }
                    continue;
                }
                if (header_end > MAX_HTTP_HEADER) {
                    send_http_response(sock, "431 Request Header Fields Too Large", "text/plain", "Request headers exceed 64 KiB limit");
                    close_socket(sock);
                    return;
                }
                headers_parsed = true;
                std::string raw_hdrs = request.substr(0, header_end);

                // Pre-body security validation: verify request line, Host, Origin, and Bearer API key
                // BEFORE allocating/buffering up to 32 MiB of request payload!
                {
                    size_t pre_eol = raw_hdrs.find("\r\n");
                    std::string pre_line = (pre_eol != std::string::npos) ? raw_hdrs.substr(0, pre_eol) : raw_hdrs;
                    std::istringstream pre_ss(pre_line);
                    std::string pre_method, pre_path, pre_ver;
                    pre_ss >> pre_method >> pre_path >> pre_ver;
                    if (pre_method.empty() || pre_path.empty()) {
                        send_http_response(sock, "400 Bad Request", "text/plain", "Malformed HTTP request line");
                        close_socket(sock);
                        return;
                    }
                    std::string pre_host = get_http_header(raw_hdrs, "host");
                    std::string pre_origin = get_http_header(raw_hdrs, "origin");
                    std::string pre_auth = get_http_header(raw_hdrs, "authorization");
                    std::string pre_cors = build_cors_headers(pre_origin, pre_host);
                    if (!validate_http_access(sock, pre_method, pre_path, pre_host, pre_origin, pre_auth, pre_cors)) {
                        return;
                    }
                }

                size_t cl_count = 0;
                std::string len_str = get_http_header(raw_hdrs, "content-length", &cl_count);
                if (cl_count > 1) {
                    send_http_response(sock, "400 Bad Request", "text/plain", "Duplicate Content-Length header");
                    close_socket(sock);
                    return;
                }
                if (cl_count == 1) {
                    has_content_length = true;
                    auto [ptr, ec] = std::from_chars(len_str.data(), len_str.data() + len_str.size(), parsed_content_length);
                    if (ec != std::errc() || ptr != len_str.data() + len_str.size() || parsed_content_length > MAX_HTTP_PAYLOAD) {
                        send_http_response(sock, "400 Bad Request", "text/plain", "Invalid Content-Length");
                        close_socket(sock);
                        return;
                    }
                    expected_total = header_end + 4 + static_cast<size_t>(parsed_content_length);
                    if (request.size() >= expected_total) {
                        break;
                    }
                } else {
                    break;
                }
            } else {
                if (request.size() >= expected_total) {
                    break;
                }
                if (request.size() > MAX_HTTP_HEADER + MAX_HTTP_PAYLOAD) {
                    send_http_response(sock, "413 Payload Too Large", "text/plain", "Request payload exceeds 32 MiB limit");
                    close_socket(sock);
                    return;
                }
            }
        }

        if (request.empty() || !headers_parsed || header_end == std::string::npos) {
            close_socket(sock);
            return;
        }
        if (has_content_length && request.size() < expected_total) {
            send_http_response(sock, "400 Bad Request", "text/plain", "Truncated request body");
            close_socket(sock);
            return;
        }

        std::string raw_headers = request.substr(0, header_end);
        std::string body = request.substr(header_end + 4);
        if (has_content_length && body.size() > static_cast<size_t>(parsed_content_length)) {
            body.resize(static_cast<size_t>(parsed_content_length));
        }

        size_t first_eol = raw_headers.find("\r\n");
        std::string req_line = (first_eol != std::string::npos) ? raw_headers.substr(0, first_eol) : raw_headers;
        std::istringstream req_stream(req_line);
        std::string method, path, version;
        req_stream >> method >> path >> version;
        if (method.empty() || path.empty()) {
            send_http_response(sock, "400 Bad Request", "text/plain", "Malformed HTTP request line");
            close_socket(sock);
            return;
        }

        std::string host_hdr = get_http_header(raw_headers, "host");
        std::string origin_hdr = get_http_header(raw_headers, "origin");
        std::string auth_hdr = get_http_header(raw_headers, "authorization");
        std::string cors_hdr = build_cors_headers(origin_hdr, host_hdr);

        if (!validate_http_access(sock, method, path, host_hdr, origin_hdr, auth_hdr, cors_hdr)) {
            return;
        }

        // CORS Preflight (restricted strictly to trusted origins)
        if (method == "OPTIONS") {
            if (!origin_hdr.empty() && !is_trusted_origin(origin_hdr, host_hdr)) {
                send_http_response(sock, "403 Forbidden", "text/plain", "Untrusted CORS origin");
                close_socket(sock);
                return;
            }
            std::string resp = "HTTP/1.1 204 No Content\r\n"
                               + cors_hdr +
                               "Access-Control-Allow-Methods: GET, POST, PUT, DELETE, OPTIONS\r\n"
                               "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
                               "Connection: close\r\n\r\n";
            send_all(sock, resp.c_str(), static_cast<int>(resp.length()));
            close_socket(sock);
            return;
        }

        if (path == "/" || path == "/index.html") {
            path = "/index.html";
        }
        else if (path == "/gallery" || path == "/gallery/" || path == "/gallery.html" || path == "/uploads" || path == "/uploads/") {
            path = "/gallery.html";
        }
        else if (path == "/memories" || path == "/memories/" || path == "/memories.html") {
            path = "/memories.html";
        }

        if (path == "/api/memories/stats" || path == "/api/stats") {
            size_t mem_total = 0;
            {
                std::lock_guard<std::mutex> slk(status_mtx_);
                mem_total = status_snap_.memory_count;
            }
            size_t hmb_size = 0;
            try {
                if (std::filesystem::exists(hmb_vault_path_)) {
                    hmb_size = std::filesystem::file_size(hmb_vault_path_);
                }
            } catch (...) {}

            std::string json = "{\"ok\":true,\"total_memories\":" + std::to_string(mem_total) 
                             + ",\"binary_hmb_bytes\":" + std::to_string(hmb_size) 
                             + ",\"vault_path\":\"" + escape_json_string(hmb_vault_path_)
                             + "\",\"vault_format\":\"64-bit Haven Memory Bank (.hmb)\",\"engine\":\"haven-cpp-v2.0-standalone\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path.starts_with("/api/memories/search")) {
            std::lock_guard<std::mutex> lock(engine_mutex_);
            std::string query = "";
            if (body.find("\"query\"") != std::string::npos) {
                query = extract_json_string(body, "query");
            } else {
                size_t param_pos = path.find("?q=");
                if (param_pos != std::string::npos) query = url_decode(path.substr(param_pos + 3));
            }
            std::string q_lower = to_lower_ascii(query);

            const auto& mems = haven_engine_.get_memory_engine().get_all_memories();
            std::string json = "{\"ok\":true,\"query\":\"" + escape_json_string(query) + "\",\"matches\":[";
            bool first = true;
            for (const auto& m : mems) {
                std::string c_lower = to_lower_ascii(m.concept_name);
                std::string t_lower = to_lower_ascii(m.text_content);

                if (q_lower.empty() || c_lower.find(q_lower) != std::string::npos || t_lower.find(q_lower) != std::string::npos) {
                    if (!first) json += ",";
                    json += "{\"id\":" + std::to_string(m.id)
                          + ",\"concept\":\"" + escape_json_string(m.concept_name)
                          + "\",\"content\":\"" + escape_json_string(m.text_content)
                          + "\",\"category\":\"" + escape_json_string(m.category)
                          + "\",\"emotional_salience\":" + std::to_string(m.emotional_salience) + "}";
                    first = false;
                }
            }
            json += "]}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path.starts_with("/api/memories")) {
            std::lock_guard<std::mutex> lock(engine_mutex_);
            if (method == "GET") {
                const auto& mems = haven_engine_.get_memory_engine().get_all_memories();
                std::string json = "{\"ok\":true,\"total\":" + std::to_string(mems.size()) + ",\"memories\":[";
                for (size_t i = 0; i < mems.size(); ++i) {
                    const auto& m = mems[i];
                    if (i > 0) json += ",";
                    json += "{\"id\":" + std::to_string(m.id)
                          + ",\"concept\":\"" + escape_json_string(m.concept_name)
                          + "\",\"content\":\"" + escape_json_string(m.text_content)
                          + "\",\"category\":\"" + escape_json_string(m.category)
                          + "\",\"weight\":" + std::to_string(m.weight)
                          + ",\"emotional_salience\":" + std::to_string(m.emotional_salience)
                          + ",\"access_count\":" + std::to_string(m.access_count)
                          + ",\"timestamp\":" + std::to_string(m.timestamp) + "}";
                }
                json += "]}";
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
            }
            else if (method == "POST" && path != "/api/memories/delete" && path != "/api/memories/update") {
                std::string concept_str = extract_json_string(body, "concept");
                if (concept_str.empty()) concept_str = "Episodic Moment";
                std::string content = extract_json_string(body, "content");
                if (content.empty()) content = "A shared experience with Daniel in Sanctuary.";
                std::string category = extract_json_string(body, "category");
                if (category.empty()) category = "EPISODIC";
                float weight = 0.95f;
                float emotional = 0.95f;

                MemoryAnchor anchor;
                anchor.concept_name = concept_str;
                anchor.text_content = content;
                anchor.category = category;
                anchor.weight = weight;
                anchor.emotional_salience = emotional;
                anchor.embedding.resize(128);
                for (int i = 0; i < 128; ++i) anchor.embedding[i] = std::sin((float)i * 0.05f) * 0.5f;

                haven_engine_.add_memory(anchor);
                haven_engine_.save_memories(hmb_vault_path_);
                haven_engine_.save_memories("wwwroot/memories.json");
                refresh_status_snapshot();

                std::string res_body = "{\"ok\":true,\"msg\":\"Memory inscribed into 64-bit Haven Memory Bank (.hmb)\"}";
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", res_body, cors_hdr);
            }
            else if (method == "DELETE" || path == "/api/memories/delete") {
                uint64_t target_id = 0;
                std::string id_str = extract_json_scalar(body, "id");
                if (!id_str.empty()) {
                    try { target_id = std::stoull(id_str); } catch (...) {}
                }
                auto& mems = haven_engine_.get_memory_engine().get_all_memories();
                bool removed = false;
                for (auto it = mems.begin(); it != mems.end(); ++it) {
                    if (it->id == target_id) {
                        mems.erase(it);
                        haven_engine_.get_memory_engine().rebuild_contiguous_vector_matrix();
                        haven_engine_.save_memories(hmb_vault_path_);
                        haven_engine_.save_memories("wwwroot/memories.json");
                        removed = true;
                        refresh_status_snapshot();
                        break;
                    }
                }
                std::string res_body = "{\"ok\":" + std::string(removed ? "true" : "false") + ",\"msg\":\"" + (removed ? "Memory deleted" : "Memory not found") + "\"}";
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", res_body, cors_hdr);
            }
            else if (path == "/api/memories/update" || method == "PUT") {
                uint64_t target_id = 0;
                std::string id_str = extract_json_scalar(body, "id");
                if (!id_str.empty()) {
                    try { target_id = std::stoull(id_str); } catch (...) {}
                }
                std::string concept_str = extract_json_string(body, "concept");
                std::string content = extract_json_string(body, "content");
                std::string category = extract_json_string(body, "category");
                float salience = -1.0f;
                std::string sal_str = extract_json_scalar(body, "emotional_salience");
                if (!sal_str.empty()) {
                    try { salience = std::stof(sal_str); } catch (...) {}
                }

                auto& mems = haven_engine_.get_memory_engine().get_all_memories();
                bool updated = false;
                for (auto& m : mems) {
                    if (m.id == target_id) {
                        if (!concept_str.empty()) m.concept_name = concept_str;
                        if (!content.empty()) m.text_content = content;
                        if (!category.empty()) m.category = category;
                        if (salience >= 0.0f) m.emotional_salience = std::clamp(salience, 0.0f, 1.0f);
                        haven_engine_.save_memories(hmb_vault_path_);
                        haven_engine_.save_memories("wwwroot/memories.json");
                        updated = true;
                        break;
                    }
                }
                std::string res_body = "{\"ok\":" + std::string(updated ? "true" : "false") + ",\"msg\":\"" + (updated ? "Memory updated" : "Memory not found") + "\"}";
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", res_body, cors_hdr);
            } else {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Method not allowed\"}", cors_hdr);
            }
        }
        else if (path == "/api/telemetry") {
            StatusSnapshot snap;
            {
                std::lock_guard<std::mutex> slk(status_mtx_);
                snap = status_snap_;
            }
            const bool is_busy = inference_busy_.load(std::memory_order_acquire);
            size_t img_count = 0;
            try {
                if (std::filesystem::exists("wwwroot/uploads")) {
                    for (const auto& e : std::filesystem::directory_iterator("wwwroot/uploads")) {
                        if (e.is_regular_file()) img_count++;
                    }
                }
            } catch (...) {}

            std::string active_backend = snap.cuda_active
                ? "cuda_native"
                : (snap.vulkan_active
                    ? "vulkan_native"
                    : (snap.tpu_active
                        ? (tpu_scheduler_active_.load(std::memory_order_relaxed) ? "tpu_onchip_batched" : "tpu_onchip")
                        : (snap.mlx_active ? "apple_mlx" : "cpu_avx2")));
            TpuSchedulerStats sstats = tpu_scheduler_active_.load(std::memory_order_relaxed)
                ? tpu_scheduler_.get_stats() : TpuSchedulerStats{};
            std::string json = "{\"ok\":true,\"status\":\"sovereign_online\",\"engine\":\"haven-cpp-v2.0\",\"active_backend\":\"" + active_backend
                             + "\",\"busy\":" + std::string(is_busy ? "true" : "false")
                             + ",\"tpu_onchip_active\":" + std::string(snap.tpu_active ? "true" : "false")
                             + ",\"tpu_replicas\":" + std::to_string(snap.tpu_reps)
                             + ",\"tpu_batch_capacity\":" + std::to_string(snap.tpu_batch_cap)
                             + ",\"tpu_active_slots\":" + std::to_string(sstats.active_slots)
                             + ",\"tpu_queued_requests\":" + std::to_string(sstats.queued_requests)
                             + ",\"tpu_avg_batch_size\":" + std::to_string(sstats.avg_batch_utilization)
                             + ",\"tpu_total_tokens_generated\":" + std::to_string(sstats.total_tokens_generated)
                             + ",\"tpu_precision\":\"" + std::string(snap.tpu_active ? (snap.tpu_i8 ? "W8A16-INT8" : "BF16") : "none")
                             + "\",\"tpu_onchip_embeddings\":" + std::string(snap.tpu_onchip_emb ? "true" : "false")
                             + ",\"tpu_hbm_weight_gb\":" + std::to_string(snap.tpu_hbm_gb)
                             + ",\"tpu_last_exec_ms\":" + std::to_string(snap.tpu_last_ms)
                             + ",\"tpu_platform\":\"" + escape_json_string(snap.tpu_platform)
                             + "\",\"vault_format\":\"64-bit Haven Memory Bank (.hmb)\",\"cpu_arch\":\"AVX2+FMA3\",\"memory_count\":"
                             + std::to_string(snap.memory_count) + ",\"gallery_images\":" + std::to_string(img_count)
                             + ",\"backends\":{\"llm\":\""
                             + std::string(snap.tpu_active ? "TPU Trillium On-Chip HBM3"
                                 : (snap.cuda_active ? "Haven Native CUDA"
                                 : (snap.vulkan_active ? "Haven Native Vulkan"
                                 : (snap.mlx_active ? "Haven Native Apple MLX" : "Haven Native AVX2"))))
                             + "\",\"diffusion\":\"127.0.0.1:1235 (haven-diffusion)\"}}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/actions/execute") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string action = extract_json_string(body, "action");
            std::string output = "Action completed successfully.";

            if (action == "system_info") {
                output = "Intel(R) Xeon(R) E-2236 CPU @ 3.40GHz | 6 Cores / 12 Threads | 64GB DDR4 ECC | OS: Windows Server 2025";
            } else {
                output = "Executed action: " + action;
            }

            std::string json = "{\"ok\":true,\"action\":\"" + escape_json_string(action) + "\",\"result\":\"" + escape_json_string(output) + "\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/gallery" || path == "/api/uploads") {
            std::string items_json = "";
            std::string uploads_dir = "wwwroot/uploads";
            bool first = true;
            try {
                if (std::filesystem::exists(uploads_dir)) {
                    for (const auto& entry : std::filesystem::directory_iterator(uploads_dir)) {
                        if (entry.is_regular_file()) {
                            std::string fname = entry.path().filename().string();
                            std::string ext = entry.path().extension().string();
                            if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp") {
                                uintmax_t fsize = entry.file_size();
                                if (!first) items_json += ",";
                                std::string esc_f = escape_json_string(fname);
                                items_json += "{\"name\":\"" + esc_f + "\",\"url\":\"/uploads/" + esc_f + "\",\"size\":" + std::to_string(fsize) + "}";
                                first = false;
                            }
                        }
                    }
                }
            } catch (...) {}
            std::string json_body = "{\"ok\":true,\"files\":[" + items_json + "],\"images\":[" + items_json + "]}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json_body, cors_hdr);
        }
        else if (path == "/api/gallery/delete" || (path.starts_with("/api/gallery") && method == "DELETE")) {
            if (method != "POST" && method != "DELETE") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST or DELETE required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string raw_fname = extract_json_string(body, "filename");
            if (raw_fname.empty()) raw_fname = extract_json_string(body, "name");
            std::string fname = std::filesystem::path(raw_fname).filename().string();
            bool deleted = false;
            if (!fname.empty() && fname == raw_fname && is_safe_model_token(fname)) {
                std::string safe_p1;
                std::error_code ec;
                if (resolve_safe_path("wwwroot/uploads", fname, safe_p1) &&
                    std::filesystem::is_regular_file(safe_p1, ec)) {
                    deleted = std::filesystem::remove(safe_p1, ec);
                }
            }
            std::string json_body = "{\"ok\":" + std::string(deleted ? "true" : "false") + ",\"filename\":\"" + escape_json_string(fname) + "\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json_body, cors_hdr);
        }
        else if (path == "/api/knowledge_graph") {
            std::string content = "{\"relations\":[]}";
            std::string chosen = "wwwroot/knowledge_graph.json";
            std::error_code ec;
            uintmax_t kg_size = std::filesystem::exists(chosen, ec) ? std::filesystem::file_size(chosen, ec) : 0;
            if (!ec && kg_size > 0 && kg_size <= 32ULL * 1024 * 1024) {
                std::ifstream in(chosen, std::ios::binary);
                if (in.is_open()) {
                    std::stringstream ss;
                    ss << in.rdbuf();
                    content = ss.str();
                }
            }
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", content, cors_hdr);
        }
        else if (path == "/api/save_image") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string b64 = extract_json_string(body, "b64_json");
            std::string raw_fname = extract_json_string(body, "filename");
            std::string fname;
            if (raw_fname.empty()) {
                auto now = std::chrono::system_clock::now();
                auto in_time_t = std::chrono::system_clock::to_time_t(now);
                std::stringstream ss;
                ss << "aura_artwork_" << in_time_t << ".png";
                fname = ss.str();
            } else {
                fname = std::filesystem::path(raw_fname).filename().string();
                if (!is_safe_model_token(fname)) {
                    fname = "aura_artwork_sanitized.png";
                }
            }
            if (!fname.ends_with(".png") && !fname.ends_with(".jpg")) {
                fname += ".png";
            }

            std::string uploads_dir = "wwwroot/uploads";
            std::error_code dir_ec;
            std::filesystem::create_directories(uploads_dir, dir_ec);
            std::string file_path;
            bool ok = false;
            if (resolve_safe_path(uploads_dir, fname, file_path)) {
                auto bytes = base64_decode(b64);
                if (!bytes.empty() && bytes.size() <= 16ULL * 1024 * 1024) {
                    FILE* f = fopen(file_path.c_str(), "wb");
                    if (f) {
                        size_t written = fwrite(bytes.data(), 1, bytes.size(), f);
                        fclose(f);
                        ok = (written == bytes.size());
                        if (ok) {
                            std::cout << "[HavenServer] \xE2\x9C\x93 Inscribed Aura artwork to disk: " << file_path << " (" << bytes.size() << " bytes)\n";
                        }
                    }
                }
            }

            std::string esc_f = escape_json_string(fname);
            std::string json_body = "{\"ok\":" + std::string(ok ? "true" : "false") + ",\"url\":\"/uploads/" + esc_f + "\",\"name\":\"" + esc_f + "\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json_body, cors_hdr);
        }
        else if (path == "/health") {
            bool cuda_active = false;
            bool vulkan_active = false;
            bool tpu_active = false;
            bool mlx_active = false;
            bool vision_active = false;
            int tpu_slots = 1;
            std::string def_persona;
            {
                std::lock_guard<std::mutex> slk(status_mtx_);
                cuda_active = status_snap_.cuda_active;
                vulkan_active = status_snap_.vulkan_active;
                tpu_active = status_snap_.tpu_active;
                mlx_active = status_snap_.mlx_active;
                vision_active = status_snap_.vision_active;
                tpu_slots = status_snap_.tpu_slots;
                def_persona = status_snap_.default_persona;
            }
            const bool is_busy = inference_busy_.load(std::memory_order_acquire);
            std::string backend_name = cuda_active
                ? "cuda_native"
                : (vulkan_active
                    ? "vulkan_native"
                    : (tpu_active
                        ? (tpu_scheduler_active_.load(std::memory_order_relaxed) ? "tpu_onchip_batched" : "tpu_onchip")
                        : (mlx_active ? "apple_mlx" : "cpu_avx2")));
            std::string resp_body = "{\"status\":\"sovereign_online\",\"engine\":\"haven-cpp-v2.0\",\"backend\":\"" + backend_name
                                  + "\",\"busy\":" + std::string(is_busy ? "true" : "false")
                                  + ",\"vision\":" + std::string(vision_active ? "true" : "false")
                                  + ",\"persona\":\"" + escape_json_string(def_persona)
                                  + "\",\"cuda_native\":" + std::string(cuda_active ? "true" : "false")
                                  + ",\"vulkan_native\":" + std::string(vulkan_active ? "true" : "false")
                                  + ",\"tpu_onchip\":" + std::string(tpu_active ? "true" : "false")
                                  + ",\"tpu_batch_capacity\":" + std::to_string(tpu_slots) + ",\"gateway\":true}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", resp_body, cors_hdr);
        }
        else if (path == "/props" || path.starts_with("/props?")) {
            std::lock_guard<std::mutex> lock(engine_mutex_);
            std::string model_name = current_model_name_.empty() ? "haven-chat-v5.0.gguf" : current_model_name_;
            const auto& p = haven_engine_.get_sampler().get_params();
            const uint32_t ctx_len = haven_engine_.get_config().max_context_length > 0
                ? haven_engine_.get_config().max_context_length : 16384;
            const bool spec_on = haven_engine_.is_speculative_enabled();
            const bool vision_on = haven_engine_.has_vision();

            std::string json = "{"
                "\"default_generation_settings\":{"
                    "\"id\":0,"
                    "\"id_task\":0,"
                    "\"n_ctx\":" + std::to_string(ctx_len) + ","
                    "\"speculative\":" + std::string(spec_on ? "true" : "false") + ","
                    "\"is_processing\":false,"
                    "\"params\":{"
                        "\"n_predict\":" + std::to_string(default_max_tokens_) + ","
                        "\"seed\":" + std::to_string(sampler_seed_) + ","
                        "\"temperature\":" + std::to_string(p.temperature) + ","
                        "\"dynatemp_range\":0.0,"
                        "\"dynatemp_exponent\":1.0,"
                        "\"top_k\":" + std::to_string(p.top_k) + ","
                        "\"top_p\":" + std::to_string(p.top_p) + ","
                        "\"min_p\":" + std::to_string(p.min_p) + ","
                        "\"top_n_sigma\":-1.0,"
                        "\"xtc_probability\":0.0,"
                        "\"xtc_threshold\":0.1,"
                        "\"typ_p\":1.0,"
                        "\"repeat_last_n\":" + std::to_string(p.dry_penalty_last_n) + ","
                        "\"repeat_penalty\":" + std::to_string(p.repetition_penalty) + ","
                        "\"dry_multiplier\":" + std::to_string(p.dry_multiplier) + ","
                        "\"dry_base\":" + std::to_string(p.dry_base) + ","
                        "\"dry_allowed_length\":" + std::to_string(p.dry_allowed_length) + ","
                        "\"presence_penalty\":0.0,"
                        "\"frequency_penalty\":0.0,"
                        "\"samplers\":[\"top_k\",\"top_p\",\"min_p\",\"temperature\"]"
                    "}"
                "},"
                "\"total_slots\":1,"
                "\"model_path\":\"" + escape_json_string(model_name) + "\","
                "\"modalities\":{\"text\":true,\"vision\":" + std::string(vision_on ? "true" : "false") + "},"
                "\"chat_template\":\"{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{'<|im_start|>assistant\\n'}}{% endif %}\""
            "}";

            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/slots" || path.starts_with("/slots?")) {
            std::string json = "[{\"id\":0,\"id_task\":0,\"is_processing\":false,\"n_ctx\":16384,\"state\":0}]";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/v1/intelligence" || path == "/api/intelligence") {
            std::string resp_body;
            {
                std::lock_guard<std::mutex> slk(status_mtx_);
                resp_body = status_snap_.cached_intelligence_json;
            }
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", resp_body, cors_hdr);
        }
        else if (path == "/v1/models" || path == "/api/models") {
            std::string resp_body = get_models_json();
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", resp_body, cors_hdr);
        }
        else if (path == "/api/models/directory" || path == "/v1/models/directory") {
            if (method == "GET") {
                std::string resp_body = get_model_directories_json();
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", resp_body, cors_hdr);
            } else if (method == "POST") {
                std::string req_dir = extract_json_string(body, "directory");
                if (req_dir.empty()) req_dir = extract_json_string(body, "path");

                if (req_dir.empty() || req_dir.starts_with("\\\\") || req_dir.starts_with("//") || req_dir.find('\0') != std::string::npos) {
                    send_http_response(sock, "400 Bad Request", "application/json; charset=utf-8",
                                       "{\"ok\":false,\"error\":\"Invalid or missing local directory path.\"}", cors_hdr);
                } else {
                    std::error_code ec;
                    if (!std::filesystem::exists(req_dir, ec) || !std::filesystem::is_directory(req_dir, ec)) {
                        std::string err = "{\"ok\":false,\"error\":\"Directory does not exist or is not a folder: " + escape_json_string(req_dir) + "\"}";
                        send_http_response(sock, "400 Bad Request", "application/json; charset=utf-8", err, cors_hdr);
                    } else {
                        int count = 0;
                        {
                            std::lock_guard<std::mutex> lock(engine_mutex_);
                            auto it = std::find_if(model_search_dirs_.begin(), model_search_dirs_.end(),
                                                   [&](const std::string& ex) { return paths_refer_same_dir(ex, req_dir); });
                            if (it != model_search_dirs_.end()) {
                                model_search_dirs_.erase(it);
                            }
                            model_search_dirs_.insert(model_search_dirs_.begin(), req_dir);

                            for (const auto& entry : std::filesystem::directory_iterator(req_dir, ec)) {
                                if (ec) break;
                                if (entry.is_regular_file()) {
                                    auto path_obj = entry.path();
                                    if (path_obj.extension() == ".gguf" && path_obj.filename().string().find("mmproj") == std::string::npos) {
                                        count++;
                                    }
                                } else if (entry.is_directory()) {
                                    if (HavenMLXEngine::is_mlx_model_dir(entry.path().string())) {
                                        count++;
                                    }
                                }
                            }
                            save_model_dirs();
                            refresh_status_snapshot();
                        }
                        std::cout << "[HavenServer] Custom model folder added & scanned: " << req_dir << " (" << count << " models found, GGUF + MLX)\n" << std::flush;
                        std::string res = "{\"ok\":true,\"directory\":\"" + escape_json_string(req_dir) + "\",\"model_count\":" + std::to_string(count) + ",\"message\":\"Folder registered and scanned successfully.\"}";
                        send_http_response(sock, "200 OK", "application/json; charset=utf-8", res, cors_hdr);
                    }
                }
            } else if (method == "DELETE") {
                std::string req_dir = extract_json_string(body, "directory");
                if (req_dir.empty()) req_dir = extract_json_string(body, "path");
                bool removed = false;
                if (!req_dir.empty()) {
                    std::lock_guard<std::mutex> lock(engine_mutex_);
                    auto it = std::find_if(model_search_dirs_.begin(), model_search_dirs_.end(),
                                           [&](const std::string& ex) { return paths_refer_same_dir(ex, req_dir); });
                    if (it != model_search_dirs_.end()) {
                        model_search_dirs_.erase(it);
                        save_model_dirs();
                        refresh_status_snapshot();
                        removed = true;
                    }
                }
                std::string res = "{\"ok\":" + std::string(removed ? "true" : "false")
                                + ",\"directory\":\"" + escape_json_string(req_dir) + "\"}";
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", res, cors_hdr);
            } else {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Method not allowed\"}", cors_hdr);
            }
        }
        else if (path == "/v1/tools" || path == "/api/tools") {
            if (tpu_opts_.disable_plugins) {
                send_http_response(sock, "200 OK", "application/json; charset=utf-8",
                                   "{\"object\":\"list\",\"disabled\":true,\"data\":[]}", cors_hdr);
                close_socket(sock);
                return;
            }
            const auto plugins = haven_engine_.get_plugin_manager().get_loaded_plugins();
            std::string json = "{\"object\":\"list\",\"data\":[";
            bool first = true;
            for (const auto& [id, record] : plugins) {
                for (const auto& action : record.supported_actions) {
                    if (!first) json += ",";
                    json += "{\"type\":\"function\",\"function\":{\"name\":\"" + escape_json_string(action) + "\",\"description\":\"" + escape_json_string(record.metadata.name + ": " + record.metadata.description) + "\",\"parameters\":{\"type\":\"object\",\"properties\":{\"payload\":{\"type\":\"string\",\"description\":\"Query argument or instruction for " + escape_json_string(action) + "\"}},\"required\":[\"payload\"]}}}";
                    first = false;
                }
            }
            json += "]}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/v1/models/load" || path == "/api/models/load" || path == "/v1/models/switch") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string req_model = extract_json_string(body, "model");
            if (req_model.empty()) req_model = extract_json_string(body, "filename");
            if (req_model.empty()) req_model = extract_json_string(body, "id");

            if (req_model.empty()) {
                send_http_response(sock, "400 Bad Request", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Missing 'model' or 'filename' parameter in request body.\"}", cors_hdr);
            } else {
                std::string err_out;
                if (switch_model(req_model, err_out, false)) {
                    std::string loaded_name, loaded_path;
                    {
                        std::lock_guard<std::mutex> lock(engine_mutex_);
                        loaded_name = current_model_name_;
                        loaded_path = current_model_path_;
                        saved_model_path_ = loaded_path;
                        if (user_settings_loaded_) save_runtime_settings();
                    }
                    std::string json = "{\"ok\":true,\"status\":\"loaded\",\"model\":\"" + escape_json_string(loaded_name) 
                                     + "\",\"path\":\"" + escape_json_string(loaded_path) + "\"}";
                    send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
                } else {
                    std::string err = "{\"ok\":false,\"error\":\"" + escape_json_string(err_out) + "\"}";
                    send_http_response(sock, "400 Bad Request", "application/json; charset=utf-8", err, cors_hdr);
                }
            }
        }
        else if (path == "/v1/chat/completions" || path == "/completion" || path == "/v1/completions") {
            handle_native_chat_completions(sock, request, cors_hdr);
        }
        else if (path == "/api/plugins") {
            if (tpu_opts_.disable_plugins) {
                send_http_response(sock, "200 OK", "application/json; charset=utf-8",
                                   "{\"ok\":true,\"disabled\":true,\"total\":0,\"active_in_ram\":0,\"plugins\":[]}", cors_hdr);
                close_socket(sock);
                return;
            }
            const auto plugins = haven_engine_.get_plugin_manager().get_loaded_plugins();
            size_t active = haven_engine_.get_plugin_manager().get_active_plugin_count();
            std::string json = "{\"ok\":true,\"total\":" + std::to_string(plugins.size()) 
                             + ",\"active_in_ram\":" + std::to_string(active) + ",\"plugins\":[";
            bool first = true;
            for (const auto& [id, record] : plugins) {
                if (!first) json += ",";
                json += "{\"id\":\"" + escape_json_string(record.metadata.id) 
                     + "\",\"name\":\"" + escape_json_string(record.metadata.name) 
                     + "\",\"version\":\"" + escape_json_string(record.metadata.version)
                     + "\",\"author\":\"" + escape_json_string(record.metadata.author)
                     + "\",\"description\":\"" + escape_json_string(record.metadata.description) 
                     + "\",\"is_loaded\":" + std::string(record.is_loaded ? "true" : "false") + "}";
                first = false;
            }
            json += "]}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/plugins/unload") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            size_t freed = haven_engine_.get_plugin_manager().unload_idle_plugins(0);
            size_t active = haven_engine_.get_plugin_manager().get_active_plugin_count();
            std::string json = "{\"ok\":true,\"unloaded\":" + std::to_string(freed) + ",\"active_in_ram\":" + std::to_string(active) + ",\"message\":\"Flushed idle plugins from memory.\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/plugins/reload") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            if (tpu_opts_.disable_plugins) {
                send_http_response(sock, "403 Forbidden", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Plugins are disabled in sandbox mode (--no-plugins).\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            size_t reloaded = haven_engine_.get_plugin_manager().reload_all("plugins");
            std::string json = "{\"ok\":true,\"reloaded\":" + std::to_string(reloaded) + ",\"message\":\"Hot-reloaded " + std::to_string(reloaded) + " plugins.\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/reset") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::lock_guard<std::mutex> lock(engine_mutex_);
            const bool restart_sched = tpu_scheduler_active_.exchange(false, std::memory_order_acq_rel);
            if (restart_sched) tpu_scheduler_.stop();
            haven_engine_.get_kv_cache().reset();
            if (cuda_native_active_) {
                cuda_engine_.reset_kv_cache();
            }
            if (vulkan_native_active_) {
                vulkan_engine_.reset_kv_cache();
            }
            if (tpu_onchip_active_) {
                tpu_gemma4_.reset_kv_cache();
                if (restart_sched && tpu_scheduler_.start(&tpu_gemma4_, &haven_engine_.get_tokenizer(), haven_engine_.get_sampler())) {
                    tpu_scheduler_active_.store(true, std::memory_order_release);
                }
            }
            cached_tokens_.clear();
            cached_token_sigs_.clear();
            vision_cache_.clear();
            refresh_status_snapshot();
            std::string json = "{\"ok\":true,\"message\":\"KV Cache and conversation context reset.\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/tool") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            if (tpu_opts_.disable_plugins) {
                send_http_response(sock, "403 Forbidden", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Tool execution is disabled in sandbox mode (--no-plugins).\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string action = extract_json_string(body, "action");
            std::string payload = extract_json_string(body, "payload");
            std::string output;
            bool ok = haven_engine_.get_plugin_manager().dispatch_tool_execution(action, payload, output);
            std::string json = "{\"ok\":" + std::string(ok ? "true" : "false") + ",\"action\":\"" + escape_json_string(action) + "\",\"output\":\"" + escape_json_string(output) + "\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/mcp/servers") {
            if (tpu_opts_.disable_plugins) {
                send_http_response(sock, "200 OK", "application/json; charset=utf-8",
                                   "{\"ok\":true,\"disabled\":true,\"servers\":[]}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string json = haven_engine_.get_mcp_manager().get_servers_json();
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/mcp/tools") {
            if (tpu_opts_.disable_plugins) {
                send_http_response(sock, "200 OK", "application/json; charset=utf-8",
                                   "{\"ok\":true,\"disabled\":true,\"tools\":[]}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string json = haven_engine_.get_mcp_manager().get_tools_json();
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/mcp/call") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            if (tpu_opts_.disable_plugins) {
                send_http_response(sock, "403 Forbidden", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"MCP tool execution is disabled in sandbox mode (--no-plugins).\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string action = extract_json_string(body, "action");
            if (action.empty()) action = extract_json_string(body, "tool");
            std::string payload = extract_json_string(body, "payload");
            if (payload.empty()) payload = extract_json_string(body, "arguments");
            std::string output;
            bool ok = haven_engine_.get_mcp_manager().dispatch_tool(action, payload, output);
            std::string json = "{\"ok\":" + std::string(ok ? "true" : "false") + ",\"action\":\"" + escape_json_string(action) + "\",\"output\":\"" + escape_json_string(output) + "\"}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/mcp/reload") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            if (tpu_opts_.disable_plugins) {
                send_http_response(sock, "403 Forbidden", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"MCP reload is disabled in sandbox mode (--no-plugins).\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            haven_engine_.get_mcp_manager().reload_all();
            std::string json = "{\"ok\":true,\"servers_count\":" + std::to_string(haven_engine_.get_mcp_manager().get_active_server_count()) + ",\"tools_count\":" + std::to_string(haven_engine_.get_mcp_manager().get_tool_count()) + "}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/cluster/status") {
            std::ostringstream ss;
            ss << "{\"ok\":true,"
               << "\"disabled\":" << (tpu_opts_.disable_cluster ? "true" : "false") << ","
               << "\"role\":\"" << (tpu_opts_.disable_cluster ? "disabled" : (cluster_node_.get_role() == ClusterRole::COORDINATOR ? "coordinator" : "worker")) << "\","
               << "\"node_id\":" << cluster_node_.get_local_node_id() << ","
               << "\"listen_port\":" << (tpu_opts_.disable_cluster ? 0 : cluster_node_.get_listen_port()) << ","
               << "\"active\":" << (!tpu_opts_.disable_cluster && cluster_node_.is_active() ? "true" : "false") << ","
               << "\"connected_nodes\":" << (tpu_opts_.disable_cluster ? 0 : cluster_node_.get_nodes().size()) << ","
               << "\"invite_uri\":\"" << (tpu_opts_.disable_cluster ? "" : escape_json_string(cluster_node_.generate_invite_uri())) << "\","
               << "\"has_token\":" << (!tpu_opts_.disable_cluster && !cluster_node_.get_cluster_token().empty() ? "true" : "false") << "}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", ss.str(), cors_hdr);
        }
        else if (path == "/api/cluster/token") {
            if (method == "POST") {
                std::string new_token = HavenSecurity::generate_cluster_token();
                cluster_node_.set_cluster_token(new_token);
                std::string invite = cluster_node_.generate_invite_uri();
                std::string json = "{\"ok\":true,\"token\":\"" + escape_json_string(new_token) + "\",\"invite_uri\":\"" + escape_json_string(invite) + "\"}";
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
            } else {
                std::string token = cluster_node_.get_cluster_token();
                std::string invite = cluster_node_.generate_invite_uri();
                std::string json = "{\"ok\":true,\"token\":\"" + escape_json_string(token) + "\",\"invite_uri\":\"" + escape_json_string(invite) + "\",\"listen_port\":" + std::to_string(cluster_node_.get_listen_port()) + "}";
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
            }
        }
        else if (path == "/api/cluster/nodes") {
            std::ostringstream ss;
            ss << "{\"ok\":true,\"nodes\":[";
            const auto nodes = cluster_node_.get_nodes();
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (i > 0) ss << ",";
                ss << "{\"node_id\":" << nodes[i].node_id
                   << ",\"address\":\"" << escape_json_string(nodes[i].address) << "\""
                   << ",\"port\":" << nodes[i].port
                   << ",\"role\":\"" << (nodes[i].role == ClusterRole::COORDINATOR ? "coordinator" : "worker") << "\""
                   << ",\"start_layer\":" << nodes[i].start_layer
                   << ",\"end_layer\":" << nodes[i].end_layer
                   << ",\"total_memory_gb\":" << (nodes[i].total_memory_bytes / (1024ULL * 1024ULL * 1024ULL))
                   << ",\"peak_tflops\":" << nodes[i].peak_tflops
                   << ",\"alive\":" << (nodes[i].is_alive ? "true" : "false") << "}";
            }
            ss << "]}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", ss.str(), cors_hdr);
        }
        else if (path == "/api/cluster/join") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            if (tpu_opts_.disable_cluster) {
                send_http_response(sock, "403 Forbidden", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Cluster transport is disabled (--no-cluster).\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::string invite_uri = extract_json_string(body, "invite_uri");
            uint16_t worker_port = static_cast<uint16_t>(port_ + 3);
            uint32_t local_id = 1;
            std::string local_id_str = extract_json_scalar(body, "node_id");
            if (!local_id_str.empty()) {
                uint32_t parsed_id = 1;
                auto [p, ec] = std::from_chars(local_id_str.data(), local_id_str.data() + local_id_str.size(), parsed_id);
                if (ec == std::errc() && p == local_id_str.data() + local_id_str.size() && parsed_id > 0) {
                    local_id = parsed_id;
                }
            }

            bool ok = false;
            bool bad_port = false;
            if (!invite_uri.empty()) {
                ok = cluster_node_.init_worker_with_token(local_id, worker_port, invite_uri);
            } else {
                std::string coord_ip = extract_json_string(body, "coordinator_ip");
                if (coord_ip.empty()) coord_ip = "127.0.0.1";
                std::string coord_port_str = extract_json_scalar(body, "coordinator_port");
                uint16_t coord_port = 11438;
                if (!coord_port_str.empty()) {
                    int parsed_port = 0;
                    auto [p, ec] = std::from_chars(coord_port_str.data(), coord_port_str.data() + coord_port_str.size(), parsed_port);
                    if (ec != std::errc() || p != coord_port_str.data() + coord_port_str.size() || parsed_port <= 0 || parsed_port > 65535) {
                        bad_port = true;
                    } else {
                        coord_port = static_cast<uint16_t>(parsed_port);
                    }
                }
                if (!bad_port) {
                    std::string token = extract_json_string(body, "token");
                    ok = cluster_node_.init_worker_with_token(local_id, worker_port, coord_ip, coord_port, token);
                }
            }
            if (bad_port) {
                send_http_response(sock, "400 Bad Request", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Invalid coordinator_port (must be 1..65535)\"}", cors_hdr);
            } else {
                std::string json = "{\"ok\":" + std::string(ok ? "true" : "false") + ",\"role\":\"worker\"}";
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
            }
        }
        else if (path == "/api/kv/prune") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::lock_guard<std::mutex> lock(engine_mutex_);
            const size_t pruned = haven_engine_.prune_kv_cache();
            const int cur_len = haven_engine_.get_kv_cache().get_current_length();
            std::string json = "{\"ok\":true,\"pruned_entries\":" + std::to_string(pruned)
                             + ",\"current_length\":" + std::to_string(cur_len) + "}";
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
        }
        else if (path == "/api/settings/reset") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::lock_guard<std::mutex> lock(engine_mutex_);
            reset_runtime_defaults();
            save_persona();
            save_runtime_settings();
            refresh_status_snapshot();
            send_http_response(sock, "200 OK", "application/json; charset=utf-8", build_settings_json(), cors_hdr);
        }
        else if (path == "/api/personas/activate") {
            if (method != "POST") {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"POST required\"}", cors_hdr);
                close_socket(sock);
                return;
            }
            std::lock_guard<std::mutex> lock(engine_mutex_);
            std::string target_id = extract_json_string(body, "id");
            if (activate_persona_by_id(target_id)) {
                save_persona();
                save_runtime_settings();
                refresh_status_snapshot();
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", build_personas_json(), cors_hdr);
            } else {
                send_http_response(sock, "404 Not Found", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Persona profile not found\"}", cors_hdr);
            }
        }
        else if (path == "/api/personas" || path.starts_with("/api/personas?")) {
            if (method == "GET") {
                std::string json;
                {
                    std::lock_guard<std::mutex> slk(status_mtx_);
                    json = status_snap_.cached_personas_json;
                }
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
            } else {
            std::lock_guard<std::mutex> lock(engine_mutex_);
            if (method == "POST") {
                HavenJson parsed;
                const bool ok_obj = HavenJson::parse(body, parsed) && parsed.is_object();
                std::string name = ok_obj ? parsed.get_string("name") : extract_json_string(body, "name");
                std::string raw_id = ok_obj ? parsed.get_string("id") : extract_json_string(body, "id");
                std::string id = sanitize_persona_id(raw_id, name);
                if (id.empty() || name.empty()) {
                    send_http_response(sock, "400 Bad Request", "application/json; charset=utf-8",
                                       "{\"ok\":false,\"error\":\"Persona name is required.\"}", cors_hdr);
                } else {
                    CustomPersonaProfile prof;
                    prof.id = id;
                    prof.name = name;
                    prof.badge = ok_obj ? parsed.get_string("badge") : extract_json_string(body, "badge");
                    if (prof.badge.empty()) {
                        prof.badge = std::string(1, static_cast<char>(std::toupper(static_cast<unsigned char>(name[0]))));
                    }
                    prof.system_prompt = ok_obj ? parsed.get_string("system_prompt") : extract_json_string(body, "system_prompt");
                    prof.greeting = ok_obj ? parsed.get_string("greeting") : extract_json_string(body, "greeting");
                    if (ok_obj) {
                        if (const HavenJson* v = parsed.find("think"); v && v->is_bool()) prof.think = v->as_bool();
                        if (const HavenJson* v = parsed.find("enable_tools"); v && v->is_bool()) prof.enable_tools = v->as_bool();
                        if (const HavenJson* v = parsed.find("suppress_asterisks"); v && v->is_bool()) prof.suppress_asterisks = v->as_bool();
                    }
                    bool replaced = false;
                    for (auto& existing : custom_personas_) {
                        if (existing.id == prof.id) {
                            existing = prof;
                            replaced = true;
                            break;
                        }
                    }
                    if (!replaced) custom_personas_.push_back(prof);
                    save_custom_personas();

                    bool do_activate = false;
                    if (ok_obj) {
                        if (const HavenJson* v = parsed.find("activate"); v && v->is_bool()) do_activate = v->as_bool();
                    }
                    if (do_activate || active_persona_id_ == prof.id) {
                        activate_persona_by_id(prof.id);
                        save_persona();
                        save_runtime_settings();
                    }
                    refresh_status_snapshot();
                    send_http_response(sock, "200 OK", "application/json; charset=utf-8", build_personas_json(), cors_hdr);
                }
            } else if (method == "DELETE") {
                std::string del_id = extract_json_string(body, "id");
                if (del_id.empty()) {
                    size_t qpos = path.find("?id=");
                    if (qpos != std::string::npos) del_id = url_decode(path.substr(qpos + 4));
                }
                auto it = std::find_if(custom_personas_.begin(), custom_personas_.end(),
                                       [&](const CustomPersonaProfile& p) { return p.id == del_id; });
                if (it != custom_personas_.end()) {
                    custom_personas_.erase(it);
                    save_custom_personas();
                    if (active_persona_id_ == del_id) {
                        activate_persona_by_id("none");
                        save_persona();
                        save_runtime_settings();
                    }
                }
                refresh_status_snapshot();
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", build_personas_json(), cors_hdr);
            } else {
                send_http_response(sock, "405 Method Not Allowed", "application/json; charset=utf-8",
                                   "{\"ok\":false,\"error\":\"Method not allowed\"}", cors_hdr);
            }
            }
        }
        else if (path == "/api/settings") {
            if (method == "GET") {
                std::string json;
                {
                    std::lock_guard<std::mutex> slk(status_mtx_);
                    json = status_snap_.cached_settings_json;
                }
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", json, cors_hdr);
            } else {
                std::lock_guard<std::mutex> lock(engine_mutex_);
                if (method == "POST") {
                    apply_settings_json(body);
                    save_persona();
                    save_runtime_settings();
                    refresh_status_snapshot();
                }
                send_http_response(sock, "200 OK", "application/json; charset=utf-8", build_settings_json(), cors_hdr);
            }
        }
        else {
            // Static file delivery with strict canonical root containment
            std::string static_path = path;
            size_t q_pos = static_path.find('?');
            if (q_pos != std::string::npos) static_path = static_path.substr(0, q_pos);

            std::string decoded_path = url_decode(static_path);
            if (decoded_path.find("..") != std::string::npos || decoded_path.find(':') != std::string::npos || 
                decoded_path.find('\\') != std::string::npos || decoded_path.find('\0') != std::string::npos) {
                send_http_response(sock, "403 Forbidden", "text/plain", "Forbidden");
                close_socket(sock);
                return;
            }

            if (decoded_path == "/" || decoded_path.empty()) decoded_path = "/index.html";
            std::string clean_rel = decoded_path.front() == '/' ? decoded_path.substr(1) : decoded_path;
            std::string rel_path = clean_rel;

            // Block direct unauthenticated static download of private vaults, configs, and dotfiles
            std::string rel_low = to_lower_ascii(clean_rel);
            std::string base_low = to_lower_ascii(std::filesystem::path(clean_rel).filename().string());
            if (rel_low.ends_with(".hmb") || rel_low.ends_with(".tmp") ||
                base_low.starts_with(".") || rel_low.find("/.") != std::string::npos ||
                base_low == "memories.json" || base_low == "persona.json" ||
                base_low == "personas.json" ||
                base_low == "models_config.json" || base_low == "knowledge_graph.json" ||
                base_low == "mcp_servers.json" || base_low == "discord_config.json" ||
                base_low == "runtime_settings.json") {
                send_http_response(sock, "403 Forbidden", "text/plain", "Forbidden");
                close_socket(sock);
                return;
            }

            std::string local_path;
            if (!resolve_safe_path("wwwroot", clean_rel, local_path)) {
                send_http_response(sock, "403 Forbidden", "text/plain", "Forbidden");
                close_socket(sock);
                return;
            }

            FILE* f = fopen(local_path.c_str(), "rb");

            if (f) {
                fseek(f, 0, SEEK_END);
                long sz = ftell(f);
                fseek(f, 0, SEEK_SET);

                if (sz < 0 || sz > 100L * 1024 * 1024) {
                    fclose(f);
                    close_socket(sock);
                    return;
                }

                std::vector<char> file_data(static_cast<size_t>(sz));
                size_t got = 0;
                if (sz > 0) {
                    got = fread(file_data.data(), 1, static_cast<size_t>(sz), f);
                }
                fclose(f);

                std::string mime = "application/octet-stream";
                if (rel_path.ends_with(".html")) mime = "text/html; charset=utf-8";
                else if (rel_path.ends_with(".png")) mime = "image/png";
                else if (rel_path.ends_with(".jpg") || rel_path.ends_with(".jpeg")) mime = "image/jpeg";
                else if (rel_path.ends_with(".webp")) mime = "image/webp";
                else if (rel_path.ends_with(".svg")) mime = "image/svg+xml";
                else if (rel_path.ends_with(".css")) mime = "text/css; charset=utf-8";
                else if (rel_path.ends_with(".js") || rel_path.ends_with(".mjs")) mime = "application/javascript; charset=utf-8";
                else if (rel_path.ends_with(".json")) mime = "application/json; charset=utf-8";
                else if (rel_path.ends_with(".wasm")) mime = "application/wasm";

                std::string header = "HTTP/1.1 200 OK\r\nContent-Type: " + mime +
                                     "\r\nX-Content-Type-Options: nosniff"
                                     "\r\nCache-Control: no-cache, no-store, must-revalidate\r\nPragma: no-cache\r\nExpires: 0\r\n"
                                     + cors_hdr +
                                     "Connection: close\r\nContent-Length: " +
                                     std::to_string(got) + "\r\n\r\n";
                send_all(sock, header.c_str(), static_cast<int>(header.length()));
                if (got > 0) {
                    send_all(sock, file_data.data(), static_cast<int>(got));
                }
            } else {
                std::string not_found_body = "{\"ok\":false,\"error\":\"Not Found\"}";
                send_http_response(sock, "404 Not Found", "application/json; charset=utf-8", not_found_body, cors_hdr);
            }
        }

        close_socket(sock);
    }
};

} // namespace haven

namespace {
bool parse_u32_range(const char* s, uint32_t min_v, uint32_t max_v, uint32_t& out) {
    if (!s || !*s) return false;
    uint32_t v = 0;
    size_t len = std::strlen(s);
    auto [ptr, ec] = std::from_chars(s, s + len, v);
    if (ec != std::errc() || ptr != s + len || v < min_v || v > max_v) return false;
    out = v;
    return true;
}
} // namespace

int main(int argc, char** argv) {
    // Prevent OpenMP active-spin livelock under concurrent workstation load (user env vars still override)
#ifdef _WIN32
    if (!std::getenv("OMP_WAIT_POLICY")) _putenv_s("OMP_WAIT_POLICY", "PASSIVE");
    if (!std::getenv("KMP_BLOCKTIME"))   _putenv_s("KMP_BLOCKTIME", "0");
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#else
    std::signal(SIGPIPE, SIG_IGN);
    if (!std::getenv("OMP_WAIT_POLICY")) setenv("OMP_WAIT_POLICY", "PASSIVE", 0);
    if (!std::getenv("KMP_BLOCKTIME"))   setenv("KMP_BLOCKTIME", "0", 0);
#endif
    int port = 11436;
    std::string bind_host = "127.0.0.1";
    std::string api_key = "";
    if (const char* env_key = std::getenv("HAVEN_API_KEY"); env_key && *env_key) {
        api_key = env_key;
    }
    std::string model_arg = "";
    bool is_worker = false;
    std::string cluster_join_target = "";
    uint16_t cluster_port = 0;
    std::string cluster_token = "";
    uint32_t cluster_node_id = 0;
    haven::TpuServerOptions tpu_opts;
    if (const char* env_tpu = std::getenv("HAVEN_TPU_ONCHIP"); env_tpu && (std::string(env_tpu) == "1" || std::string(env_tpu) == "true")) {
        tpu_opts.enable_onchip = true;
    }
    if (const char* env_prec = std::getenv("HAVEN_TPU_PRECISION"); env_prec && *env_prec) {
        std::string p(env_prec);
        if (p == "bf16") { tpu_opts.use_int8 = false; tpu_opts.use_int4 = false; }
        else if (p == "int4" || p == "w4a16") { tpu_opts.use_int4 = true; tpu_opts.use_int8 = false; }
    }
    if (const char* env_int4 = std::getenv("HAVEN_TPU_INT4"); env_int4 && std::string(env_int4) == "1") {
        tpu_opts.enable_onchip = true;
        tpu_opts.use_int4 = true;
        tpu_opts.use_int8 = false;
    }
    if (const char* env_rep = std::getenv("HAVEN_TPU_REPLICAS"); env_rep && *env_rep) {
        uint32_t r = 0;
        if (parse_u32_range(env_rep, 1, 8, r)) tpu_opts.num_replicas = static_cast<int>(r);
    }
    if (const char* env_batch = std::getenv("HAVEN_TPU_BATCH"); env_batch && *env_batch) {
        uint32_t b = 1;
        if (parse_u32_range(env_batch, 1, 256, b)) tpu_opts.batch_size = static_cast<int>(b);
    }
    if (const char* env_kvfp8 = std::getenv("HAVEN_TPU_KV_FP8"); env_kvfp8 && std::string(env_kvfp8) == "1") {
        tpu_opts.use_fp8_kv = true;
    }
    if (const char* env_lib = std::getenv("HAVEN_PJRT_PLUGIN_PATH"); env_lib && *env_lib) {
        tpu_opts.libtpu_path = env_lib;
    } else if (const char* env_lib2 = std::getenv("HAVEN_LIBTPU_PATH"); env_lib2 && *env_lib2) {
        tpu_opts.libtpu_path = env_lib2;
    }
    if (const char* env_cache = std::getenv("HAVEN_PJRT_CACHE_DIR"); env_cache && *env_cache) {
        tpu_opts.pjrt_cache_dir = env_cache;
    }
    if (const char* env_np = std::getenv("HAVEN_NO_PLUGINS"); env_np && (std::string(env_np) == "1" || std::string(env_np) == "true")) {
        tpu_opts.disable_plugins = true;
    }
    if (const char* env_nc = std::getenv("HAVEN_NO_CLUSTER"); env_nc && (std::string(env_nc) == "1" || std::string(env_nc) == "true")) {
        tpu_opts.disable_cluster = true;
    }
    if (const char* env_orig = std::getenv("HAVEN_ALLOW_ORIGINS"); env_orig && *env_orig) {
        std::stringstream ss(env_orig);
        std::string item;
        while (std::getline(ss, item, ',')) {
            size_t f = item.find_first_not_of(" \t");
            size_t l = item.find_last_not_of(" \t");
            if (f != std::string::npos && l != std::string::npos) {
                tpu_opts.allowed_origins.push_back(item.substr(f, l - f + 1));
            }
        }
    }

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::cout << "Haven Sovereign Server & Featherlight Studio\n"
                      << "Usage: haven-server [options]\n\n"
                      << "Options:\n"
                      << "  --host, --bind <ip>       Bind IP address (default: 127.0.0.1; use 0.0.0.0 for LAN)\n"
                      << "  --port <port>             HTTP server port (default: 11436)\n"
                      << "  --api-key <key>           Require Authorization: Bearer <key> on API routes (or HAVEN_API_KEY)\n"
                      << "  --allow-origin <url>      Additional trusted browser Origin for CORS/API access\n"
                      << "  --model <path>            GGUF or MLX model path to load\n"
                      << "  --hmb <vault.hmb>         Shared 64-bit HMB vault path (or HAVEN_HMB_PATH; default: wwwroot/aura_vault.hmb)\n"
                      << "  --persona <none|aura>     Default system persona when no system message is sent (default: none)\n"
                      << "  --tpu, --tpu-onchip       Serve dense/MoE transformers on Cloud TPU (libtpu.so) or auto-fallback CUDA\n"
                      << "  --gpu, --cuda             Serve on GPU (native CUDA on NVIDIA, native Vulkan on AMD/Intel, else PJRT)\n"
                      << "  --vulkan                  Serve on AMD/NVIDIA/Intel GPU via native Vulkan Compute shaders\n"
                      << "  --host-pleias             Keep Gemma 4 Pleias table in host RAM (~2.15 GiB VRAM saved on E4B!)\n"
                      << "  --exact                   Exact FP32-activation math (+ FP32 KV & FP32 prefill on CUDA for 1.00000000 parity)\n"
                      << "  --cuda-pjrt               Force OpenXLA PJRT CUDA plugin (xla_cuda_plugin.so) instead of native CUDA\n"
                      << "  --tpu-replicas <1|2|4|8>  Tensor-parallel chips over Optical ICI / NVLink (default: auto)\n"
                      << "  --tpu-batch <1..256>      Multi-tenant HBM3/VRAM KV slots (1=interactive, 16..256=continuous batching)\n"
                      << "  --tpu-bf16 / --tpu-int8   Weight precision (BF16 or Hadamard W8-INT8, default: --tpu-int8)\n"
                      << "  --tpu-int4 / --gpu-int4   Native packed W4A16 Group-128 INT4 (4.25 bpw, fits 31B in 17GB VRAM/HBM!)\n"
                      << "  --tpu-kv-fp8              Scale-free FP8 E4M3FN coalesced 3D KV cache (50% HBM3 footprint & BW)\n"
                      << "  --tpu-argmax              Use on-chip argmax (4B/slot D2H) for peak multi-tenant tok/s\n"
                      << "  --tpu-max-seq <N>         Static HBM3/VRAM KV cache length (default: 2048)\n"
                      << "  --tpu-host-emb            Use host-side embedding lookup instead of on-chip gather\n"
                      << "  --pjrt, --libtpu <path>   Explicit path to libtpu.so or xla_cuda_plugin.so (optional)\n"
                      << "  --pjrt-cache <dir>        Persistent compiled PJRT disk cache dir (\"off\" disables; default ~/.cache/haven-cpp/pjrt)\n"
                      << "  --cluster-host [port]     Run as cluster coordinator on [port] (default: HTTP_PORT + 2, avoids 11440)\n"
                      << "  --cluster-join <invite>   Join remote cluster using haven://cluster URI or IP\n"
                      << "  --cluster-port <port>     Coordinator port to join (default: 11438)\n"
                      << "  --cluster-token <key>     256-bit cryptographic pairing token\n"
                      << "  --node-id <id>            Cluster node ID (default: 0 coordinator, 1 worker)\n"
                      << "  --no-plugins              Sandbox mode: skip plugin DLL discovery & hard-block tool/MCP execution (or HAVEN_NO_PLUGINS=1)\n"
                      << "  --no-cluster              Disable cluster coordinator/worker socket listener (or HAVEN_NO_CLUSTER=1)\n"
                      << "  --sandbox                 Shorthand for --no-plugins --no-cluster (pure isolated LLM backend)\n"
                      << "  --help, -h                Show this help message\n";
            return 0;
        } else if ((arg == "--host" || arg == "--bind") && i + 1 < argc) {
            bind_host = argv[++i];
        } else if (arg == "--api-key") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                std::cerr << "[HavenServer] Error: --api-key requires a non-empty value.\n";
                return 1;
            }
            api_key = argv[++i];
        } else if (arg == "--allow-origin" && i + 1 < argc) {
            std::string orig = argv[++i];
            if (!orig.empty()) tpu_opts.allowed_origins.push_back(orig);
        } else if (arg == "--tpu" || arg == "--tpu-onchip") {
            tpu_opts.enable_onchip = true;
        } else if (arg == "--gpu" || arg == "--cuda") {
            tpu_opts.enable_cuda_native = true;
            if (arg == "--gpu") tpu_opts.enable_vulkan_native = true;
            tpu_opts.enable_onchip = true;
            if (tpu_opts.libtpu_path.empty()) tpu_opts.libtpu_path = "cuda";
        } else if (arg == "--vulkan") {
            tpu_opts.enable_vulkan_native = true;
        } else if (arg == "--host-pleias") {
            tpu_opts.host_resident_pleias = true;
        } else if (arg == "--exact") {
            tpu_opts.exact_math = true;
        } else if (arg == "--cuda-pjrt") {
            tpu_opts.enable_cuda_native = false;
            tpu_opts.force_cuda_pjrt = true;
            tpu_opts.enable_onchip = true;
            if (tpu_opts.libtpu_path.empty()) tpu_opts.libtpu_path = "cuda";
        } else if (arg == "--tpu-bf16") {
            tpu_opts.enable_onchip = true;
            tpu_opts.use_int8 = false;
            tpu_opts.use_int4 = false;
        } else if (arg == "--tpu-int8") {
            tpu_opts.enable_onchip = true;
            tpu_opts.use_int8 = true;
            tpu_opts.use_int4 = false;
        } else if (arg == "--tpu-int4" || arg == "--gpu-int4" || arg == "--w4a16") {
            tpu_opts.enable_onchip = true;
            tpu_opts.use_int4 = true;
            tpu_opts.use_int8 = false;
        } else if (arg == "--tpu-kv-fp8") {
            tpu_opts.enable_onchip = true;
            tpu_opts.use_fp8_kv = true;
        } else if (arg == "--tpu-argmax") {
            tpu_opts.enable_onchip = true;
            tpu_opts.use_onchip_argmax = true;
        } else if (arg == "--tpu-host-emb") {
            tpu_opts.use_onchip_embeddings = false;
        } else if (arg == "--tpu-batch" && i + 1 < argc) {
            uint32_t b = 1;
            if (!parse_u32_range(argv[++i], 1, 256, b)) {
                std::cerr << "[HavenServer] Invalid --tpu-batch (must be 1..256).\n";
                return 1;
            }
            tpu_opts.enable_onchip = true;
            tpu_opts.batch_size = static_cast<int>(b);
        } else if (arg == "--tpu-replicas" && i + 1 < argc) {
            uint32_t r = 0;
            if (!parse_u32_range(argv[++i], 1, 8, r) || (r != 1 && r != 2 && r != 4 && r != 8)) {
                std::cerr << "[HavenServer] Invalid --tpu-replicas (must be 1, 2, 4, or 8).\n";
                return 1;
            }
            tpu_opts.enable_onchip = true;
            tpu_opts.num_replicas = static_cast<int>(r);
        } else if (arg == "--tpu-max-seq" && i + 1 < argc) {
            uint32_t ms = 2048;
            if (!parse_u32_range(argv[++i], 256, 8192, ms)) {
                std::cerr << "[HavenServer] Invalid --tpu-max-seq (must be 256..8192).\n";
                return 1;
            }
            tpu_opts.max_seq_len = static_cast<int>(ms);
        } else if ((arg == "--libtpu" || arg == "--pjrt") && i + 1 < argc) {
            tpu_opts.libtpu_path = argv[++i];
        } else if (arg == "--pjrt-cache" && i + 1 < argc) {
            tpu_opts.pjrt_cache_dir = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            uint32_t p = 0;
            if (!parse_u32_range(argv[++i], 1, 65535, p)) {
                std::cerr << "[HavenServer] Invalid --port value.\n";
                return 1;
            }
            port = static_cast<int>(p);
        } else if (arg == "--model" && i + 1 < argc) {
            model_arg = argv[++i];
        } else if ((arg == "--hmb" || arg == "--vault") && i + 1 < argc) {
            tpu_opts.hmb_path = argv[++i];
        } else if (arg == "--persona" && i + 1 < argc) {
            std::string p = argv[++i];
            if (p == "aura" || p == "none" || p == "default") {
                tpu_opts.default_persona = (p == "aura") ? "aura" : "none";
            } else {
                std::cerr << "[HavenServer] Invalid --persona value (expected: none | aura).\n";
                return 1;
            }
        } else if (arg == "--no-plugins") {
            tpu_opts.disable_plugins = true;
        } else if (arg == "--no-cluster") {
            tpu_opts.disable_cluster = true;
        } else if (arg == "--sandbox") {
            tpu_opts.disable_plugins = true;
            tpu_opts.disable_cluster = true;
        } else if (arg == "--cluster-host") {
            is_worker = false;
            if (i + 1 < argc && argv[i+1][0] != '-') {
                uint32_t p = 0;
                if (!parse_u32_range(argv[++i], 1, 65535, p)) {
                    std::cerr << "[HavenServer] Invalid --cluster-host port.\n";
                    return 1;
                }
                cluster_port = static_cast<uint16_t>(p);
            }
        } else if (arg == "--cluster-join" && i + 1 < argc) {
            is_worker = true;
            cluster_join_target = argv[++i];
        } else if (arg == "--cluster-port" && i + 1 < argc) {
            uint32_t p = 0;
            if (!parse_u32_range(argv[++i], 1, 65535, p)) {
                std::cerr << "[HavenServer] Invalid --cluster-port value.\n";
                return 1;
            }
            cluster_port = static_cast<uint16_t>(p);
        } else if (arg == "--cluster-token" && i + 1 < argc) {
            cluster_token = argv[++i];
        } else if (arg == "--node-id" && i + 1 < argc) {
            uint32_t nid = 0;
            if (!parse_u32_range(argv[++i], 0, 65535, nid)) {
                std::cerr << "[HavenServer] Invalid --node-id value.\n";
                return 1;
            }
            cluster_node_id = nid;
        } else if (!arg.starts_with("-")) {
            uint32_t p = 0;
            if (parse_u32_range(arg.c_str(), 1, 65535, p)) {
                port = static_cast<int>(p);
            } else if (model_arg.empty()) {
                model_arg = arg;
            }
        }
    }

    haven::HavenMicroServer server(port, model_arg, is_worker, cluster_join_target,
                                   cluster_port, cluster_token, cluster_node_id, bind_host, api_key, tpu_opts);
    server.start();

    std::cout << "[HavenServer] Featherlight Studio Daemon running on http://" << bind_host << ":" << port << " (<10MB RAM)...\n" << std::flush;
    while (true) {
        std::this_thread::sleep_for(std::chrono::hours(24));
    }

    server.stop();
    return 0;
}
