#include "haven/haven_engine.h"
#include "haven/haven_vision.h"
#include "haven/haven_reasoning.h"
#include "haven/haven_memory.h"
#include "haven/haven_test_check.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace haven;

namespace {

// Minimal 24-bit uncompressed BMP generator for zero-dependency in-memory decode verification
static std::vector<uint8_t> make_test_bmp_24(int w, int h) {
    const int row_stride = ((w * 3 + 3) / 4) * 4;
    const uint32_t img_bytes = static_cast<uint32_t>(row_stride * h);
    const uint32_t file_size = 54u + img_bytes;
    std::vector<uint8_t> bmp(file_size, 0);

    bmp[0] = 'B'; bmp[1] = 'M';
    std::memcpy(bmp.data() + 2,  &file_size, 4);
    const uint32_t data_off = 54u;
    std::memcpy(bmp.data() + 10, &data_off,  4);
    const uint32_t dib_size = 40u;
    std::memcpy(bmp.data() + 14, &dib_size,  4);
    const int32_t bw = w, bh = h;
    std::memcpy(bmp.data() + 18, &bw, 4);
    std::memcpy(bmp.data() + 22, &bh, 4);
    const uint16_t planes = 1u, bpp = 24u;
    std::memcpy(bmp.data() + 26, &planes, 2);
    std::memcpy(bmp.data() + 28, &bpp,    2);
    std::memcpy(bmp.data() + 34, &img_bytes, 4);

    // Bottom-up BGR rows: red on left half, blue on right half
    for (int y = 0; y < h; ++y) {
        uint8_t* row = bmp.data() + 54 + static_cast<size_t>(h - 1 - y) * static_cast<size_t>(row_stride);
        for (int x = 0; x < w; ++x) {
            const bool left = (x < w / 2);
            row[x * 3 + 0] = left ? 10 : 240; // B
            row[x * 3 + 1] = 20;              // G
            row[x * 3 + 2] = left ? 250 : 15; // R
        }
    }
    return bmp;
}

static std::string base64_encode(const std::vector<uint8_t>& data) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);
    size_t i = 0;
    while (i + 2 < data.size()) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back(kTab[(v >> 6) & 63]);
        out.push_back(kTab[v & 63]);
        i += 3;
    }
    if (i < data.size()) {
        uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < data.size()) v |= static_cast<uint32_t>(data[i + 1]) << 8;
        out.push_back(kTab[(v >> 18) & 63]);
        out.push_back(kTab[(v >> 12) & 63]);
        out.push_back((i + 1 < data.size()) ? kTab[(v >> 6) & 63] : '=');
        out.push_back('=');
    }
    return out;
}

static void test_aspect_ratio_sizing() {
    std::cout << "[1/6] Testing Gemma 4 aspect-ratio-preserving image sizing...\n";
    int h = 0, w = 0;

    // 1024x1024 square @ 280 soft tokens -> 768x768 (48x48 patches -> 16x16 = 256 soft tokens)
    HAVEN_CHECK(HavenVisionEncoder::compute_target_size(1024, 1024, 16, 280, 3, h, w));
    HAVEN_CHECK(h == 768 && w == 768);
    HAVEN_CHECK((h % 48) == 0 && (w % 48) == 0);
    HAVEN_CHECK((h / 48) * (w / 48) <= 280);

    // 1080x1920 (16:9 landscape) @ 280 soft tokens -> 576x1056 (12x22 = 264 soft tokens)
    HAVEN_CHECK(HavenVisionEncoder::compute_target_size(1080, 1920, 16, 280, 3, h, w));
    HAVEN_CHECK(h == 576 && w == 1056);
    HAVEN_CHECK((h / 48) * (w / 48) == 264);

    // 1920x1080 (9:16 portrait) @ 280 soft tokens -> 1056x576
    HAVEN_CHECK(HavenVisionEncoder::compute_target_size(1920, 1080, 16, 280, 3, h, w));
    HAVEN_CHECK(h == 1056 && w == 576);

    // Extreme aspect ratio (10x5000) must clamp safely without zero dimensions
    HAVEN_CHECK(HavenVisionEncoder::compute_target_size(10, 5000, 16, 280, 3, h, w));
    HAVEN_CHECK(h == 48 && w > 0 && (w % 48) == 0 && (h / 48) * (w / 48) <= 280);

    // All 5 official soft token budgets
    for (int budget : {70, 140, 280, 560, 1120}) {
        HAVEN_CHECK(HavenVisionEncoder::compute_target_size(600, 800, 16, budget, 3, h, w));
        HAVEN_CHECK(h > 0 && w > 0 && (h % 48) == 0 && (w % 48) == 0);
        HAVEN_CHECK((h / 48) * (w / 48) <= budget);
    }
    std::cout << "   ✓ Aspect-ratio sizing passed across all geometries & budgets.\n";
}

static void test_image_decode_and_resize() {
    std::cout << "[2/6] Testing zero-dep image decode, base64 data URI, SSRF/LFI guard & bicubic resize...\n";
    auto bmp = make_test_bmp_24(64, 48);
    const std::string uri = "data:image/bmp;base64," + base64_encode(bmp);

    VisionImageRGB img;
    std::string err;
    HAVEN_CHECK(HavenVisionEncoder::decode_data_uri_or_path(uri, img, err, false));
    HAVEN_CHECK(img.valid() && img.width == 64 && img.height == 48);
    // Top-left pixel should be red (250, 20, 10); top-right should be blue (15, 20, 240)
    HAVEN_CHECK(img.rgb[0] == 250 && img.rgb[1] == 20 && img.rgb[2] == 10);
    const size_t right_idx = static_cast<size_t>(63) * 3ULL;
    HAVEN_CHECK(img.rgb[right_idx + 0] == 15 && img.rgb[right_idx + 1] == 20 && img.rgb[right_idx + 2] == 240);

    // Security guard: HTTP mode (allow_local_paths = false) MUST reject local paths & http URLs
    VisionImageRGB blocked;
    HAVEN_CHECK(!HavenVisionEncoder::decode_data_uri_or_path("/etc/passwd", blocked, err, false));
    HAVEN_CHECK(!HavenVisionEncoder::decode_data_uri_or_path("C:\\Windows\\win.ini", blocked, err, false));
    HAVEN_CHECK(!HavenVisionEncoder::decode_data_uri_or_path("http://169.254.169.254/latest/meta-data", blocked, err, false));

    // Bicubic resize preserves uniform constant image exactly & keeps left/right color separation crisp
    VisionImageRGB uniform;
    uniform.width = 40;
    uniform.height = 30;
    uniform.rgb.resize(40 * 30 * 3);
    for (size_t i = 0; i < 40 * 30; ++i) {
        uniform.rgb[i * 3 + 0] = 123;
        uniform.rgb[i * 3 + 1] = 77;
        uniform.rgb[i * 3 + 2] = 211;
    }
    VisionImageRGB resized_u = HavenVisionEncoder::resize_bicubic(uniform, 96, 48);
    HAVEN_CHECK(resized_u.valid() && resized_u.width == 96 && resized_u.height == 48);
    for (size_t i = 0; i < 96 * 48; ++i) {
        HAVEN_CHECK(resized_u.rgb[i * 3 + 0] == 123);
        HAVEN_CHECK(resized_u.rgb[i * 3 + 1] == 77);
        HAVEN_CHECK(resized_u.rgb[i * 3 + 2] == 211);
    }

    VisionImageRGB resized_split = HavenVisionEncoder::resize_bicubic(img, 96, 48);
    HAVEN_CHECK(resized_split.valid());
    HAVEN_CHECK(resized_split.rgb[0] > 230 && resized_split.rgb[2] < 30);
    const size_t rr = static_cast<size_t>(95) * 3ULL;
    HAVEN_CHECK(resized_split.rgb[rr + 0] < 30 && resized_split.rgb[rr + 2] > 220);
    std::cout << "   ✓ Image decode, base64, LFI/SSRF guard & bicubic resizer passed.\n";
}

static void test_axial_rope_2d() {
    std::cout << "[3/6] Testing exact Gemma 4 2D Axial RoPE (theta=100.0)...\n";
    constexpr int H = 2;
    constexpr int HD = 64; // spatial_dim = 32, pairs = 16
    constexpr int N = 3;
    std::vector<float> orig(static_cast<size_t>(N * H * HD));
    for (size_t i = 0; i < orig.size(); ++i) {
        orig[i] = std::sin(static_cast<float>(i + 1) * 0.17f);
    }
    std::vector<float> x = orig;
    // Patch 0: (0, 0) -> identity
    // Patch 1: (5, 0) -> rotates ONLY [0..31], leaves [32..63] exact
    // Patch 2: (0, 7) -> leaves [0..31] exact, rotates ONLY [32..63]
    const int pos_xy[N * 2] = { 0, 0,  5, 0,  0, 7 };
    HavenVisionEncoder::apply_axial_rope_2d(x.data(), N, H, HD, pos_xy, 100.0f);

    // Patch 0: identity
    for (int i = 0; i < H * HD; ++i) {
        HAVEN_CHECK(std::fabs(x[static_cast<size_t>(i)] - orig[static_cast<size_t>(i)]) < 1e-6f);
    }
    // Patch 1: (5, 0) -> X-half matches exact cos/sin, Y-half untouched
    const int p1_base = 1 * H * HD;
    for (int i = 32; i < 64; ++i) {
        HAVEN_CHECK(std::fabs(x[static_cast<size_t>(p1_base + i)] - orig[static_cast<size_t>(p1_base + i)]) < 1e-6f);
    }
    const double angle_x0 = 5.0 * (1.0 / std::pow(100.0, 0.0 / 32.0));
    const float exp_x0 = static_cast<float>(orig[static_cast<size_t>(p1_base + 0)] * std::cos(angle_x0) -
                                            orig[static_cast<size_t>(p1_base + 16)] * std::sin(angle_x0));
    const float exp_x16 = static_cast<float>(orig[static_cast<size_t>(p1_base + 16)] * std::cos(angle_x0) +
                                             orig[static_cast<size_t>(p1_base + 0)] * std::sin(angle_x0));
    HAVEN_CHECK(std::fabs(x[static_cast<size_t>(p1_base + 0)] - exp_x0) < 1e-5f);
    HAVEN_CHECK(std::fabs(x[static_cast<size_t>(p1_base + 16)] - exp_x16) < 1e-5f);

    // Patch 2: (0, 7) -> X-half untouched, Y-half norm preserved & exact cos/sin
    const int p2_base = 2 * H * HD;
    for (int i = 0; i < 32; ++i) {
        HAVEN_CHECK(std::fabs(x[static_cast<size_t>(p2_base + i)] - orig[static_cast<size_t>(p2_base + i)]) < 1e-6f);
    }
    double norm_orig = 0.0, norm_rot = 0.0;
    for (int i = 0; i < HD; ++i) {
        norm_orig += static_cast<double>(orig[static_cast<size_t>(p2_base + i)]) * orig[static_cast<size_t>(p2_base + i)];
        norm_rot  += static_cast<double>(x[static_cast<size_t>(p2_base + i)]) * x[static_cast<size_t>(p2_base + i)];
    }
    HAVEN_CHECK(std::fabs(norm_orig - norm_rot) < 1e-4);
    std::cout << "   ✓ 2D Axial RoPE passed exact analytical & orthogonality checks.\n";
}

static void test_spatial_pooling() {
    std::cout << "[4/6] Testing Gemma 4 3x3 spatial pooling + sqrt(D) scaling...\n";
    constexpr int PH = 6, PW = 6, D = 16, K = 3;
    std::vector<float> patches(static_cast<size_t>(PH * PW * D), 0.0f);
    // Fill each 3x3 quadrant with a distinct constant: Q(0,0)=1, Q(0,1)=2, Q(1,0)=3, Q(1,1)=4
    for (int py = 0; py < PH; ++py) {
        for (int px = 0; px < PW; ++px) {
            const float val = static_cast<float>((py / K) * 2 + (px / K) + 1);
            float* dst = patches.data() + static_cast<size_t>(py * PW + px) * static_cast<size_t>(D);
            for (int d = 0; d < D; ++d) dst[d] = val;
        }
    }
    std::vector<float> soft(4 * D, 0.0f);
    HavenVisionEncoder::pool_spatial_2d(patches.data(), PH, PW, D, K, soft.data());
    const float root_d = std::sqrt(static_cast<float>(D)); // 4.0f
    for (int q = 0; q < 4; ++q) {
        const float expected = static_cast<float>(q + 1) * root_d;
        for (int d = 0; d < D; ++d) {
            HAVEN_CHECK(std::fabs(soft[static_cast<size_t>(q * D + d)] - expected) < 1e-5f);
        }
    }
    std::cout << "   ✓ 3x3 spatial pooling & sqrt(D) scaling passed.\n";
}

static void test_reasoning_parser() {
    std::cout << "[5/6] Testing Gemma 4 <|channel>thought...<channel|> streaming & batch parser...\n";
    // Case A: Non-thinking plain text streamed 1 byte at a time
    {
        Gemma4ReasoningParser p;
        const std::string raw = "Hello Daniel! Ready to roll.";
        std::string r_all, c_all;
        for (char ch : raw) p.feed(std::string(1, ch), r_all, c_all);
        p.flush(r_all, c_all);
        HAVEN_CHECK(r_all.empty());
        HAVEN_CHECK(c_all == raw);
    }
    // Case B: Full thought + answer streamed 1 byte at a time (worst-case split boundaries!)
    {
        Gemma4ReasoningParser p;
        const std::string raw = "<|channel>thought\nStep 1: 2+2=4.<channel|>\nThe answer is 4.";
        std::string r_all, c_all;
        for (char ch : raw) p.feed(std::string(1, ch), r_all, c_all);
        p.flush(r_all, c_all);
        HAVEN_CHECK(r_all == "Step 1: 2+2=4.");
        HAVEN_CHECK(c_all == "The answer is 4.");
    }
    // Case C: Empty thought block
    {
        std::string r, c;
        Gemma4ReasoningParser::split("<|channel>thought\n<channel|>Direct reply.", r, c);
        HAVEN_CHECK(r.empty());
        HAVEN_CHECK(c == "Direct reply.");
    }
    // Case D: False-alarm partial prefix `<|chan` -> falls back cleanly to visible content
    {
        Gemma4ReasoningParser p;
        std::string r, c;
        p.feed("<|chan", r, c);
        HAVEN_CHECK(r.empty() && c.empty()); // Held back while ambiguous
        p.feed("nel>other", r, c);
        p.flush(r, c);
        HAVEN_CHECK(r.empty());
        HAVEN_CHECK(c == "<|channel>other");
    }
    std::cout << "   ✓ Gemma 4 reasoning channel parser passed all streaming & batch edge cases.\n";
}

static void test_hmb_atomic_roundtrip() {
    std::cout << "[6/6] Testing crash-safe atomic 64-bit HMB vault save/reload round-trip...\n";
    const auto tmp_dir = std::filesystem::temp_directory_path() / "haven_hmb_atomic_test";
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string hmb_path = (tmp_dir / "test_vault.hmb").string();
    const std::string tmp_path = hmb_path + ".tmp";
    std::filesystem::remove(hmb_path, ec);
    std::filesystem::remove(tmp_path, ec);

    MemoryAttentionEngine writer;
    MemoryAnchor a;
    a.concept_name = "SigLIP Native Vision";
    a.text_content = "Zero-sidecar single-file Gemma 4 multimodal vision verified.";
    a.category = "SEMANTIC";
    a.weight = 0.99f;
    a.emotional_salience = 0.95f;
    a.embedding.assign(128, 0.25f);
    writer.add_memory(a);
    HAVEN_CHECK(writer.save_to_hmb(hmb_path));
    HAVEN_CHECK(std::filesystem::exists(hmb_path));
    HAVEN_CHECK(!std::filesystem::exists(tmp_path)); // Atomic rename must leave no .tmp residue!

    MemoryAttentionEngine reader;
    HAVEN_CHECK(reader.load_from_hmb(hmb_path));
    HAVEN_CHECK(reader.get_memory_count() == 1);
    const auto& loaded = reader.get_all_memories()[0];
    HAVEN_CHECK(loaded.concept_name == a.concept_name);
    HAVEN_CHECK(loaded.text_content == a.text_content);
    HAVEN_CHECK(loaded.category == a.category);

    std::filesystem::remove_all(tmp_dir, ec);
    std::cout << "   ✓ Atomic HMB vault round-trip & zero-tmp-residue check passed.\n";
}

static int run_dump_embeddings_mode(int argc, char** argv) {
    // --dump-embeddings <gguf_path> <patches_f32.bin> <patch_h> <patch_w> <out_f32.bin>
    if (argc < 7) {
        std::cerr << "Usage: test-vision-siglip --dump-embeddings <gguf> <patches_f32.bin> <patch_h> <patch_w> <out_f32.bin>\n";
        return 1;
    }
    const std::string gguf_path = argv[2];
    const std::string patches_path = argv[3];
    const int patch_h = std::atoi(argv[4]);
    const int patch_w = std::atoi(argv[5]);
    const std::string out_path = argv[6];

    GgufLoader loader;
    if (!loader.load_file(gguf_path)) {
        std::cerr << "Failed to load GGUF: " << gguf_path << "\n";
        return 1;
    }
    HavenVisionEncoder enc;
    if (!enc.load_from_gguf(loader)) {
        std::cerr << "No vision tower found in GGUF: " << gguf_path << "\n";
        return 1;
    }
    const auto& vc = enc.get_config();
    const int n_patches = patch_h * patch_w;
    const size_t patch_dim = static_cast<size_t>(vc.num_channels) * vc.patch_size * vc.patch_size;
    std::vector<float> patches(static_cast<size_t>(n_patches) * patch_dim);
    std::ifstream in(patches_path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(patches.data()), static_cast<std::streamsize>(patches.size() * sizeof(float)))) {
        std::cerr << "Failed reading patches binary: " << patches_path << "\n";
        return 1;
    }

    std::vector<int> pos_xy(static_cast<size_t>(n_patches) * 2ULL);
    for (int py = 0; py < patch_h; ++py) {
        for (int px = 0; px < patch_w; ++px) {
            const int p = py * patch_w + px;
            pos_xy[static_cast<size_t>(p) * 2ULL + 0] = px;
            pos_xy[static_cast<size_t>(p) * 2ULL + 1] = py;
        }
    }

    EncodedVisionImage out_img;
    std::string err;
    if (!enc.encode_patches_raw(patches.data(), pos_xy.data(), patch_h, patch_w, out_img, err)) {
        std::cerr << "encode_patches_raw failed: " << err << "\n";
        return 1;
    }

    std::ofstream out(out_path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(out_img.embeddings.data()),
              static_cast<std::streamsize>(out_img.embeddings.size() * sizeof(float)));
    std::cout << "DUMP_OK soft_tokens=" << out_img.num_soft_tokens
              << " llm_dim=" << out_img.llm_dim
              << " encode_ms=" << std::fixed << std::setprecision(1) << out_img.encode_ms << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--dump-embeddings") {
        return run_dump_embeddings_mode(argc, argv);
    }

    std::cout << "==================================================================\n";
    std::cout << "👁️  HAVEN-CPP: NATIVE SIGLIP VISION, REASONING & HMB TEST SUITE\n";
    std::cout << "==================================================================\n";

    test_aspect_ratio_sizing();
    test_image_decode_and_resize();
    test_axial_rope_2d();
    test_spatial_pooling();
    test_reasoning_parser();
    test_hmb_atomic_roundtrip();

    std::cout << "==================================================================\n";
    std::cout << "✅ ALL 6 NATIVE VISION, REASONING & ATOMIC HMB SUITES PASSED!\n";
    std::cout << "==================================================================\n";
    return 0;
}
