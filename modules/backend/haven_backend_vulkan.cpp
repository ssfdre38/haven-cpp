#include "haven/haven_module_abi.h"
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

static const HavenModuleDescriptor kDesc = {
    HAVEN_MODULE_ABI_VERSION,
    HAVEN_MOD_BACKEND,
    "haven_backend_vulkan",
    "Haven Native Cross-Vendor Vulkan Compute Backend Module",
    "1.0.0",
    "vulkan,gpu,amd,radeon,intel,nvidia",
    HAVEN_FEAT_ZERO_COMPILE | HAVEN_FEAT_TURBO_FWHT |
        HAVEN_FEAT_SWA | HAVEN_FEAT_K_EQ_V | HAVEN_FEAT_PLEIAS,
    95
};

} // namespace

HAVEN_MOD_EXPORT const HavenModuleDescriptor* haven_module_query_descriptor() {
    return &kDesc;
}

HAVEN_MOD_EXPORT int haven_backend_probe_runtime(HavenBackendProbeResult* out) {
    if (!out) return 0;
    std::memset(out, 0, sizeof(*out));
    out->supported_features = kDesc.feature_flags;
    out->preference_score = 95;

#ifdef _WIN32
    HMODULE lib = LoadLibraryA("vulkan-1.dll");
    if (!lib) {
        std::snprintf(out->device_summary, sizeof(out->device_summary), "No Vulkan ICD loader (vulkan-1.dll absent)");
        return 1;
    }
    auto p_get = GetProcAddress(lib, "vkGetInstanceProcAddr");
    if (p_get) {
        out->available = 1u;
        out->device_count = 1u;
        std::snprintf(out->device_summary, sizeof(out->device_summary), "Vulkan 1.3 Compute Runtime Available (vulkan-1.dll)");
    } else {
        std::snprintf(out->device_summary, sizeof(out->device_summary), "vulkan-1.dll loaded without vkGetInstanceProcAddr");
    }
    FreeLibrary(lib);
#else
    void* lib = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) lib = dlopen("libvulkan.so", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) {
        std::snprintf(out->device_summary, sizeof(out->device_summary), "No Vulkan ICD loader (libvulkan.so.1 absent)");
        return 1;
    }
    auto p_get = dlsym(lib, "vkGetInstanceProcAddr");
    if (p_get) {
        out->available = 1u;
        out->device_count = 1u;
        std::snprintf(out->device_summary, sizeof(out->device_summary), "Vulkan 1.3 Compute Runtime Available (libvulkan.so.1)");
    } else {
        std::snprintf(out->device_summary, sizeof(out->device_summary), "libvulkan loaded without vkGetInstanceProcAddr");
    }
    dlclose(lib);
#endif
    return 1;
}
