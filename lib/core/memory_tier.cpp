/*
 * tensorcore — production memory tiering runtime (L0 / L1 / L3).
 *
 * Implements the public C ABI in include/tensorcore/memory_tier.h on top of
 * tc_buffer_discard_storage / tc_buffer_reallocate_storage:
 *
 *   L0 (TC_TIER_L0_DEVICE)     : active GPU / Metal / managed / host buffer
 *   L1 (TC_TIER_L1_HOST_RAM)   : host-RAM backing copy with L0 storage freed
 *   L3 (TC_TIER_L3_LOCAL_NVME) : unlinked local spill file ($TC_NVME_TIER_DIR
 *                                or tmpfile) with L0 storage freed
 *
 * Remote tiers (L2 RDMA peer RAM, L4 NVMe-oF) require an explicit remote
 * transport peer; demoting or promoting to them fails closed with
 * TC_ERR_UNSUPPORTED_DTYPE rather than silently claiming a remote transfer.
 */

#include "tensorcore/memory_tier.h"
#include "internal.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/statvfs.h>
#include <unistd.h>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace {

struct TierEntry {
    size_t                bytes = 0;
    tc_memory_tier_t      tier = TC_TIER_L0_DEVICE;
    tc_tier_hint_t        hint = TC_TIER_HINT_HOT;
    bool                  tracked_in_l0 = false;
    bool                  l0_backing_present = true;
    bool                  recomputing = false;
    std::vector<uint8_t>  host_copy;
    std::FILE*            spill_file = nullptr;
    std::mutex            mutex;

    ~TierEntry() {
        if (spill_file) {
            std::fclose(spill_file);
            spill_file = nullptr;
        }
    }
};

using TierEntryPtr = std::shared_ptr<TierEntry>;

std::mutex& registry_mutex() {
    static std::mutex m;
    return m;
}

std::unordered_map<const tc_buffer*, TierEntryPtr>& registry() {
    static std::unordered_map<const tc_buffer*, TierEntryPtr> r;
    return r;
}

std::atomic<uint64_t>& tier_resident_counter(tc_memory_tier_t tier) {
    static std::atomic<uint64_t> counters[5] = {0, 0, 0, 0, 0};
    return counters[static_cast<int>(tier)];
}

void sub_saturating(std::atomic<uint64_t>& counter, uint64_t delta) {
    uint64_t cur = counter.load(std::memory_order_relaxed);
    while (true) {
        const uint64_t next = (cur >= delta) ? (cur - delta) : 0;
        if (counter.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
            return;
        }
    }
}

bool valid_tier(tc_memory_tier_t tier) {
    return tier >= TC_TIER_L0_DEVICE && tier <= TC_TIER_L4_REMOTE_NVME;
}

bool valid_hint(tc_tier_hint_t hint) {
    return hint >= TC_TIER_HINT_HOT && hint <= TC_TIER_HINT_ICE;
}

bool is_remote_tier(tc_memory_tier_t tier) {
    return tier == TC_TIER_L2_REMOTE_RAM || tier == TC_TIER_L4_REMOTE_NVME;
}

uint64_t query_host_ram_bytes() {
#if defined(__APPLE__)
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        return memsize;
    }
    return 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX st;
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) {
        return static_cast<uint64_t>(st.ullTotalPhys);
    }
    return 0;
#else
    long pages = sysconf(_SC_PHYS_PAGES);
    long page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
    }
    return 0;
#endif
}

const char* nvme_tier_dir() {
    const char* env_dir = std::getenv("TC_NVME_TIER_DIR");
    if (env_dir && env_dir[0] != '\0') return env_dir;
#if defined(_WIN32)
    const char* tmp = std::getenv("TEMP");
    return (tmp && tmp[0] != '\0') ? tmp : ".";
#else
    return "/tmp";
#endif
}

uint64_t query_nvme_capacity_bytes() {
    const char* dir = nvme_tier_dir();
#if defined(_WIN32)
    ULARGE_INTEGER avail{}, total{}, free_total{};
    if (GetDiskFreeSpaceExA(dir, &avail, &total, &free_total)) {
        return static_cast<uint64_t>(avail.QuadPart);
    }
    return 0;
#else
    struct statvfs st;
    if (statvfs(dir, &st) == 0) {
        const uint64_t frsize = st.f_frsize ? (uint64_t)st.f_frsize : (uint64_t)st.f_bsize;
        return static_cast<uint64_t>(st.f_bavail) * frsize;
    }
    return 0;
#endif
}

std::FILE* open_spill_file() {
#if !defined(_WIN32)
    const char* env_dir = std::getenv("TC_NVME_TIER_DIR");
    if (env_dir && env_dir[0] != '\0') {
        std::string tmpl = std::string(env_dir) + "/tc_tier_XXXXXX";
        std::vector<char> path(tmpl.begin(), tmpl.end());
        path.push_back('\0');
        int fd = mkstemp(path.data());
        if (fd >= 0) {
            /* Unlink immediately so crash/exit leaves zero orphan files. */
            unlink(path.data());
            std::FILE* f = fdopen(fd, "w+b");
            if (f) return f;
            close(fd);
        }
        return nullptr;
    }
#endif
    return std::tmpfile();
}

TierEntryPtr get_or_create_entry(const tc_buffer* b) {
    std::lock_guard<std::mutex> lk(registry_mutex());
    auto it = registry().find(b);
    if (it != registry().end()) return it->second;
    auto entry = std::make_shared<TierEntry>();
    entry->bytes = tc_buffer_size(b);
    entry->tier = TC_TIER_L0_DEVICE;
    entry->hint = TC_TIER_HINT_HOT;
    entry->tracked_in_l0 = false;
    registry()[b] = entry;
    return entry;
}

TierEntryPtr lookup_entry(const tc_buffer* b) {
    std::lock_guard<std::mutex> lk(registry_mutex());
    auto it = registry().find(b);
    return (it != registry().end()) ? it->second : nullptr;
}

}  // namespace

extern "C" TC_INTERNAL_SYMBOL tc_status_t tc_checkpoint_change_storage(tc_buffer* buf, bool realize) {
    auto entry = lookup_entry(buf);
    if (!entry) return TC_ERR_INVALID_ARG;
    std::lock_guard<std::mutex> lk(entry->mutex);
    if (entry->tier != TC_TIER_L0_DEVICE || entry->recomputing) return TC_ERR_BUSY;
    const tc_status_t status = realize ? tc_buffer_reallocate_storage(buf)
                                       : tc_buffer_discard_storage(buf);
    if (status != TC_OK) return status;
    if (entry->tracked_in_l0 && entry->l0_backing_present != realize) {
        auto& counter = tier_resident_counter(TC_TIER_L0_DEVICE);
        if (realize) counter.fetch_add(entry->bytes, std::memory_order_relaxed);
        else sub_saturating(counter, entry->bytes);
    }
    entry->l0_backing_present = realize;
    entry->recomputing = realize;
    return TC_OK;
}

extern "C" TC_INTERNAL_SYMBOL void tc_checkpoint_end_recompute(tc_buffer* buf) {
    auto entry = lookup_entry(buf);
    if (entry) {
        std::lock_guard<std::mutex> lk(entry->mutex);
        entry->recomputing = false;
    }
}

extern "C" TC_INTERNAL_SYMBOL void tc_memory_tier_on_buffer_alloc(tc_buffer* b,
                                                                  size_t bytes) {
    if (!b || bytes == 0) return;
    std::lock_guard<std::mutex> lk(registry_mutex());
    auto entry = std::make_shared<TierEntry>();
    entry->bytes = bytes;
    entry->tier = TC_TIER_L0_DEVICE;
    entry->hint = TC_TIER_HINT_HOT;
    entry->tracked_in_l0 = true;
    registry()[b] = entry;
    tier_resident_counter(TC_TIER_L0_DEVICE).fetch_add(bytes, std::memory_order_relaxed);
}

extern "C" TC_INTERNAL_SYMBOL void tc_memory_tier_on_buffer_free(tc_buffer* b) {
    if (!b) return;
    TierEntryPtr entry;
    {
        std::lock_guard<std::mutex> lk(registry_mutex());
        auto it = registry().find(b);
        if (it == registry().end()) return;
        entry = it->second;
        registry().erase(it);
    }
    std::lock_guard<std::mutex> elk(entry->mutex);
    if (entry->tier == TC_TIER_L0_DEVICE) {
        if (entry->tracked_in_l0 && entry->l0_backing_present) {
            sub_saturating(tier_resident_counter(TC_TIER_L0_DEVICE), entry->bytes);
        }
    } else if (entry->tier == TC_TIER_L1_HOST_RAM ||
               entry->tier == TC_TIER_L3_LOCAL_NVME) {
        sub_saturating(tier_resident_counter(entry->tier), entry->bytes);
    }
    entry->host_copy.clear();
    entry->host_copy.shrink_to_fit();
    if (entry->spill_file) {
        std::fclose(entry->spill_file);
        entry->spill_file = nullptr;
    }
}

extern "C" tc_status_t tc_buffer_set_tier_hint(tc_buffer* b,
                                               tc_tier_hint_t hint) {
    if (!b || !valid_hint(hint)) return TC_ERR_INVALID_ARG;
    TierEntryPtr entry = get_or_create_entry(b);
    std::lock_guard<std::mutex> lk(entry->mutex);
    entry->hint = hint;
    return TC_OK;
}

extern "C" tc_status_t tc_buffer_get_tier(const tc_buffer* b,
                                          tc_memory_tier_t* out_tier) {
    if (!b || !out_tier) return TC_ERR_INVALID_ARG;
    TierEntryPtr entry = lookup_entry(b);
    if (!entry) {
        *out_tier = TC_TIER_L0_DEVICE;
        return TC_OK;
    }
    std::lock_guard<std::mutex> lk(entry->mutex);
    *out_tier = entry->tier;
    return TC_OK;
}

extern "C" tc_status_t tc_buffer_demote_async(tc_buffer* b,
                                              tc_memory_tier_t target_tier,
                                              tc_stream* stream) {
    if (!b || !valid_tier(target_tier)) return TC_ERR_INVALID_ARG;
    if (is_remote_tier(target_tier)) return TC_ERR_UNSUPPORTED_DTYPE;

    if (stream) {
        tc_status_t ss = tc_stream_sync(stream);
        if (ss != TC_OK) return ss;
    }

    TierEntryPtr entry = get_or_create_entry(b);
    std::lock_guard<std::mutex> lk(entry->mutex);

    if (entry->recomputing || !entry->l0_backing_present) return TC_ERR_BUSY;
    if (entry->tier >= target_tier) return TC_OK;

    const size_t bytes = entry->bytes ? entry->bytes : tc_buffer_size(b);
    if (bytes == 0) return TC_ERR_INVALID_ARG;
    entry->bytes = bytes;

    if (entry->tier == TC_TIER_L0_DEVICE) {
        void* src = nullptr;
        tc_status_t ms = tc_buffer_map(b, &src);
        if (ms != TC_OK || !src) return (ms != TC_OK) ? ms : TC_ERR_INVALID_ARG;

        if (target_tier == TC_TIER_L1_HOST_RAM) {
            std::vector<uint8_t> copy;
            try {
                copy.resize(bytes);
            } catch (...) {
                return TC_ERR_ALLOC;
            }
            std::memcpy(copy.data(), src, bytes);

            tc_status_t ds = tc_buffer_discard_storage(b);
            if (ds != TC_OK) return ds;

            entry->host_copy = std::move(copy);
            entry->tier = TC_TIER_L1_HOST_RAM;
            if (entry->tracked_in_l0) {
                sub_saturating(tier_resident_counter(TC_TIER_L0_DEVICE), bytes);
            }
            tier_resident_counter(TC_TIER_L1_HOST_RAM).fetch_add(bytes, std::memory_order_relaxed);
            return TC_OK;
        }

        if (target_tier == TC_TIER_L3_LOCAL_NVME) {
            std::FILE* f = open_spill_file();
            if (!f) return TC_ERR_ALLOC;
            if (std::fwrite(src, 1, bytes, f) != bytes || std::fflush(f) != 0) {
                std::fclose(f);
                return TC_ERR_INTERNAL;
            }
            tc_status_t ds = tc_buffer_discard_storage(b);
            if (ds != TC_OK) {
                std::fclose(f);
                return ds;
            }
            entry->spill_file = f;
            entry->tier = TC_TIER_L3_LOCAL_NVME;
            if (entry->tracked_in_l0) {
                sub_saturating(tier_resident_counter(TC_TIER_L0_DEVICE), bytes);
            }
            tier_resident_counter(TC_TIER_L3_LOCAL_NVME).fetch_add(bytes, std::memory_order_relaxed);
            return TC_OK;
        }
    } else if (entry->tier == TC_TIER_L1_HOST_RAM &&
               target_tier == TC_TIER_L3_LOCAL_NVME) {
        if (entry->host_copy.size() != bytes) return TC_ERR_INTERNAL;
        std::FILE* f = open_spill_file();
        if (!f) return TC_ERR_ALLOC;
        if (std::fwrite(entry->host_copy.data(), 1, bytes, f) != bytes ||
            std::fflush(f) != 0) {
            std::fclose(f);
            return TC_ERR_INTERNAL;
        }
        entry->spill_file = f;
        entry->host_copy.clear();
        entry->host_copy.shrink_to_fit();
        entry->tier = TC_TIER_L3_LOCAL_NVME;
        sub_saturating(tier_resident_counter(TC_TIER_L1_HOST_RAM), bytes);
        tier_resident_counter(TC_TIER_L3_LOCAL_NVME).fetch_add(bytes, std::memory_order_relaxed);
        return TC_OK;
    }

    return TC_ERR_UNSUPPORTED_DTYPE;
}

extern "C" tc_status_t tc_buffer_promote_async(tc_buffer* b,
                                               tc_memory_tier_t target_tier,
                                               tc_stream* stream) {
    if (!b || !valid_tier(target_tier)) return TC_ERR_INVALID_ARG;
    if (is_remote_tier(target_tier)) return TC_ERR_UNSUPPORTED_DTYPE;

    if (stream) {
        tc_status_t ss = tc_stream_sync(stream);
        if (ss != TC_OK) return ss;
    }

    TierEntryPtr entry = lookup_entry(b);
    if (!entry) {
        /* Untracked live buffer is already in L0. */
        return TC_OK;
    }
    std::lock_guard<std::mutex> lk(entry->mutex);

    if (entry->recomputing || !entry->l0_backing_present) return TC_ERR_BUSY;
    if (entry->tier <= target_tier) return TC_OK;

    const size_t bytes = entry->bytes;
    if (bytes == 0) return TC_ERR_INTERNAL;

    if (target_tier == TC_TIER_L0_DEVICE) {
        tc_status_t rs = tc_buffer_reallocate_storage(b);
        if (rs != TC_OK) return rs;

        void* dst = nullptr;
        tc_status_t ms = tc_buffer_map(b, &dst);
        if (ms != TC_OK || !dst) {
            tc_buffer_discard_storage(b);
            return (ms != TC_OK) ? ms : TC_ERR_INTERNAL;
        }

        if (entry->tier == TC_TIER_L1_HOST_RAM) {
            if (entry->host_copy.size() != bytes) {
                tc_buffer_discard_storage(b);
                return TC_ERR_INTERNAL;
            }
            std::memcpy(dst, entry->host_copy.data(), bytes);
            entry->host_copy.clear();
            entry->host_copy.shrink_to_fit();
            sub_saturating(tier_resident_counter(TC_TIER_L1_HOST_RAM), bytes);
        } else if (entry->tier == TC_TIER_L3_LOCAL_NVME) {
            if (!entry->spill_file ||
                std::fseek(entry->spill_file, 0, SEEK_SET) != 0 ||
                std::fread(dst, 1, bytes, entry->spill_file) != bytes) {
                tc_buffer_discard_storage(b);
                return TC_ERR_INTERNAL;
            }
            std::fclose(entry->spill_file);
            entry->spill_file = nullptr;
            sub_saturating(tier_resident_counter(TC_TIER_L3_LOCAL_NVME), bytes);
        } else {
            tc_buffer_discard_storage(b);
            return TC_ERR_INTERNAL;
        }

        entry->tier = TC_TIER_L0_DEVICE;
        if (entry->tracked_in_l0) {
            tier_resident_counter(TC_TIER_L0_DEVICE).fetch_add(bytes, std::memory_order_relaxed);
        }
        return TC_OK;
    }

    if (entry->tier == TC_TIER_L3_LOCAL_NVME &&
        target_tier == TC_TIER_L1_HOST_RAM) {
        if (!entry->spill_file) return TC_ERR_INTERNAL;
        std::vector<uint8_t> copy;
        try {
            copy.resize(bytes);
        } catch (...) {
            return TC_ERR_ALLOC;
        }
        if (std::fseek(entry->spill_file, 0, SEEK_SET) != 0 ||
            std::fread(copy.data(), 1, bytes, entry->spill_file) != bytes) {
            return TC_ERR_INTERNAL;
        }
        std::fclose(entry->spill_file);
        entry->spill_file = nullptr;
        entry->host_copy = std::move(copy);
        entry->tier = TC_TIER_L1_HOST_RAM;
        sub_saturating(tier_resident_counter(TC_TIER_L3_LOCAL_NVME), bytes);
        tier_resident_counter(TC_TIER_L1_HOST_RAM).fetch_add(bytes, std::memory_order_relaxed);
        return TC_OK;
    }

    return TC_ERR_UNSUPPORTED_DTYPE;
}

extern "C" tc_status_t tc_buffer_tier_sync(tc_buffer* b) {
    if (!b) return TC_ERR_INVALID_ARG;
    TierEntryPtr entry = lookup_entry(b);
    if (entry) {
        std::lock_guard<std::mutex> lk(entry->mutex);
    }
    return TC_OK;
}

extern "C" tc_status_t tc_memory_tier_usage(tc_context* ctx,
                                            tc_memory_tier_t tier,
                                            uint64_t* out_bytes_resident,
                                            uint64_t* out_bytes_capacity) {
    if (!ctx) return TC_ERR_NOT_INITIALIZED;
    if (!valid_tier(tier)) return TC_ERR_INVALID_ARG;

    uint64_t resident = tier_resident_counter(tier).load(std::memory_order_relaxed);
    uint64_t capacity = 0;

    switch (tier) {
    case TC_TIER_L0_DEVICE: {
        tc_device_info info{};
        if (tc_device_info_get(ctx, &info) == TC_OK &&
            info.recommended_working_set_bytes > 0) {
            capacity = info.recommended_working_set_bytes;
        } else {
            capacity = query_host_ram_bytes();
        }
        break;
    }
    case TC_TIER_L1_HOST_RAM:
        capacity = query_host_ram_bytes();
        break;
    case TC_TIER_L3_LOCAL_NVME:
        capacity = query_nvme_capacity_bytes();
        break;
    case TC_TIER_L2_REMOTE_RAM:
    case TC_TIER_L4_REMOTE_NVME:
        resident = 0;
        capacity = 0;
        break;
    }

    if (out_bytes_resident) *out_bytes_resident = resident;
    if (out_bytes_capacity) *out_bytes_capacity = capacity;
    return TC_OK;
}
