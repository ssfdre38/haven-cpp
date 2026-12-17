#include "haven/haven_plugin.h"
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <chrono>
#include <filesystem>
#include <cstdlib>
#include <algorithm>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winhttp.h>
#endif

namespace haven {

class SDVisionArtPlugin : public IHavenPlugin {
public:
    PluginMetadata get_metadata() const override {
        PluginMetadata meta;
        meta.id = "haven.plugin.sd_art";
        meta.name = "Haven Diffusion C++ Creative Canvas & Art Generator";
        meta.version = "2.0.0";
        meta.author = "Haven Sovereign Core";
        meta.description = "Generates high-resolution artwork and visual scenes via bare-metal Haven Diffusion C++ (Port 1235, fallback 8085)";
        meta.capabilities = { PluginCapability::ActionTool, PluginCapability::SensoryInput };
        return meta;
    }

    bool on_load(PluginExecutionContext* ctx) override {
        (void)ctx;
        std::cout << "🎨 [SDArtPlugin] Haven Diffusion C++ creative bridge active on port " << get_diffusion_port() << " (fallback 8085).\n";
        return true;
    }

    void on_unload() override {
        std::cout << "🎨 [SDArtPlugin] Unloaded.\n";
    }

    bool can_handle_tool(const std::string& action) const override {
        return (action == "generate_artwork" ||
                action == "paint_scene" ||
                action == "sd_paint" ||
                action == "sd_status");
    }

    bool execute_tool(const std::string& action, const std::string& payload, std::string& output) override {
#ifdef _WIN32
        const int diff_port = get_diffusion_port();

        if (action == "sd_status") {
            std::string tel = http_get(L"127.0.0.1", diff_port, L"/api/telemetry", 3000);
            if (!tel.empty() && tel.find("haven-diffusion") != std::string::npos) {
                std::string mname = extract_json_string(tel, "model_name");
                std::string mfam = extract_json_string(tel, "model_family");
                output = "🎨 Haven Diffusion Engine (Port " + std::to_string(diff_port) + "): ONLINE & Ready!"
                       + (mname.empty() ? "" : (" Active checkpoint: " + mname + (mfam.empty() ? "" : " [" + mfam + "]")));
                return true;
            }
            std::string health = http_get(L"127.0.0.1", diff_port, L"/health", 3000);
            if (!health.empty() && health.find("\"status\"") != std::string::npos) {
                output = "🎨 Haven Diffusion Engine (Port " + std::to_string(diff_port) + "): ONLINE & Ready for Latent Synthesis!";
                return true;
            }
            std::string legacy = http_get(L"127.0.0.1", 8085, L"/health", 2000);
            if (!legacy.empty() && legacy.find('{') != std::string::npos) {
                output = "🎨 Legacy Stable Diffusion C++ Engine (Port 8085): ONLINE & Ready for Latent Synthesis!";
            } else {
                output = "🎨 Haven Diffusion Engine (Port " + std::to_string(diff_port) + "): OFFLINE or Standby";
            }
            return true;
        }

        if (action == "generate_artwork" || action == "paint_scene" || action == "sd_paint") {
            std::string prompt = payload.empty() ? "beautiful ethereal anime girl aura glowing violet hair masterpiece portrait in sanctuary" : payload;
            std::string escaped_prompt = escape_json(prompt);

            // Priority 1: Bare-metal Haven Diffusion C++ (haven-diff-server on port 1235)
            int active_port = diff_port;
            std::string req_json = "{\"prompt\":\"" + escaped_prompt + "\",\"width\":512,\"height\":512,\"steps\":6,\"autocap\":true,\"n\":1,\"response_format\":\"b64_json\"}";
            std::string resp = http_post_json(L"127.0.0.1", diff_port, L"/v1/images/generations", req_json, 300000);

            // Priority 2: Legacy sd-server on port 8085 (only if haven-diff-server is unreachable)
            if (resp.empty()) {
                active_port = 8085;
                std::string legacy_req = "{\"prompt\":\"" + escaped_prompt + "\",\"n\":1,\"size\":\"512x512\",\"response_format\":\"b64_json\"}";
                resp = http_post_json(L"127.0.0.1", 8085, L"/v1/images/generations", legacy_req, 300000);
                if (resp.empty()) {
                    legacy_req = "{\"prompt\":\"" + escaped_prompt + "\",\"width\":512,\"height\":512,\"steps\":8}";
                    resp = http_post_json(L"127.0.0.1", 8085, L"/txt2img", legacy_req, 300000);
                }
            }

            if (resp.empty()) {
                output = "🎨 [SDArtPlugin] Could not connect to Haven Diffusion (port " + std::to_string(diff_port) + ") or legacy sd-server (port 8085). Please ensure haven-diff-server is running.";
                return true;
            }

            // Extract base64 image data OR download returned /gallery/<file> PNG bytes
            std::vector<uint8_t> bytes;
            std::string b64 = extract_json_string(resp, "b64_json");
            if (b64.empty()) {
                b64 = extract_json_string(resp, "image");
            }
            if (!b64.empty()) {
                bytes = base64_decode(b64);
            } else {
                std::string rel_url = extract_json_string(resp, "url");
                if (!rel_url.empty() && rel_url[0] == '/') {
                    std::wstring wpath(rel_url.begin(), rel_url.end());
                    std::string raw_png = http_get(L"127.0.0.1", active_port, wpath, 30000);
                    if (!raw_png.empty()) {
                        bytes.assign(raw_png.begin(), raw_png.end());
                    }
                }
            }

            if (bytes.empty()) {
                output = "🎨 [SDArtPlugin] Diffusion backend responded on port " + std::to_string(active_port) + " but no image payload was returned:\n" + resp.substr(0, 300);
                return true;
            }

            auto now = std::chrono::system_clock::now();
            auto time_t_now = std::chrono::system_clock::to_time_t(now);
            std::stringstream ss;
            ss << "aura_art_" << time_t_now << ".png";
            std::string fname = ss.str();

            std::string uploads_dir = "wwwroot/uploads";
            std::error_code dir_ec;
            std::filesystem::create_directories(uploads_dir, dir_ec);
            std::string file_path = uploads_dir + "/" + fname;

            FILE* f = fopen(file_path.c_str(), "wb");
            if (f) {
                fwrite(bytes.data(), 1, bytes.size(), f);
                fclose(f);

                output = "🎨 Artwork Painted: \"" + prompt + "\"\n"
                       + "🖼️ Saved: " + file_path + " (" + std::to_string(bytes.size() / 1024) + " KB)\n"
                       + "🌐 URL: /uploads/" + fname + "\n"
                       + "![Artwork](/uploads/" + fname + ")";
                return true;
            } else {
                output = "🎨 [SDArtPlugin] Image generated successfully, but failed to write to " + file_path;
                return true;
            }
        }
#endif
        (void)action; (void)payload; (void)output;
        return false;
    }

private:
#ifdef _WIN32
    static std::string escape_json(const std::string& input) {
        std::string out;
        for (char c : input) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else out += c;
        }
        return out;
    }

    static std::string extract_json_string(const std::string& json, const std::string& key) {
        std::string search = "\"" + key + "\":";
        size_t pos = json.find(search);
        if (pos == std::string::npos) return "";
        size_t start = json.find("\"", pos + search.length());
        if (start == std::string::npos) return "";
        start++;
        size_t end = json.find("\"", start);
        if (end == std::string::npos) return "";
        return json.substr(start, end - start);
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

    static int get_diffusion_port() {
        if (const char* env_p = std::getenv("HAVEN_DIFFUSION_PORT"); env_p && *env_p) {
            int p = std::atoi(env_p);
            if (p > 0 && p <= 65535) return p;
        }
        return 1235;
    }

    static std::string http_request(const std::wstring& method, const std::wstring& host, int port, const std::wstring& path, const std::string* json_body, int timeout_ms) {
        HINTERNET hSession = WinHttpOpen(L"Haven-SD-Plugin/2.0", WINHTTP_ACCESS_TYPE_NO_PROXY, WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
        if (!hSession) return "";

        WinHttpSetTimeouts(hSession, 2000, 3000, 15000, timeout_ms);

        HINTERNET hConnect = WinHttpConnect(hSession, host.c_str(), (INTERNET_PORT)port, 0);
        if (!hConnect) {
            WinHttpCloseHandle(hSession);
            return "";
        }

        HINTERNET hRequest = WinHttpOpenRequest(hConnect, method.c_str(), path.c_str(), NULL, NULL, NULL, 0);
        if (!hRequest) {
            WinHttpCloseHandle(hConnect);
            WinHttpCloseHandle(hSession);
            return "";
        }

        std::wstring headers = json_body ? L"Content-Type: application/json\r\n" : L"";
        LPVOID body_ptr = json_body ? (LPVOID)json_body->data() : WINHTTP_NO_REQUEST_DATA;
        DWORD body_len = json_body ? (DWORD)json_body->size() : 0;
        BOOL sent = WinHttpSendRequest(
            hRequest,
            headers.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : headers.c_str(),
            headers.empty() ? 0 : (DWORD)headers.length(),
            body_ptr,
            body_len,
            body_len,
            0);

        std::string response;
        if (sent && WinHttpReceiveResponse(hRequest, NULL)) {
            DWORD status_code = 0;
            DWORD status_len = sizeof(status_code);
            WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &status_len, WINHTTP_NO_HEADER_INDEX);
            if (status_code >= 200 && status_code < 300) {
                DWORD bytes_available = 0;
                while (WinHttpQueryDataAvailable(hRequest, &bytes_available) && bytes_available > 0) {
                    std::vector<char> buffer(bytes_available);
                    DWORD bytes_read = 0;
                    if (WinHttpReadData(hRequest, buffer.data(), bytes_available, &bytes_read) && bytes_read > 0) {
                        response.append(buffer.data(), bytes_read);
                    }
                }
            }
        }

        WinHttpCloseHandle(hRequest);
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        return response;
    }

    static std::string http_get(const std::wstring& host, int port, const std::wstring& path, int timeout_ms = 3000) {
        return http_request(L"GET", host, port, path, nullptr, timeout_ms);
    }

    static std::string http_post_json(const std::wstring& host, int port, const std::wstring& path, const std::string& json_body, int timeout_ms = 300000) {
        return http_request(L"POST", host, port, path, &json_body, timeout_ms);
    }
#endif
};

} // namespace haven

HAVEN_PLUGIN_EXPORT haven::IHavenPlugin* create_haven_plugin() {
    return new haven::SDVisionArtPlugin();
}

HAVEN_PLUGIN_EXPORT void destroy_haven_plugin(haven::IHavenPlugin* plugin) {
    delete plugin;
}
