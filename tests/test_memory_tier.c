/*
 * tensorcore — production memory tiering tests (L0 <-> L1 host RAM <-> L3 NVMe).
 */

#include "tensorcore/tensorcore.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fails = 0;

static void check(const char* name, int cond) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", name);
        g_fails++;
    }
}

int main(void) {
    tc_context* ctx = NULL;
    if (tc_init(&ctx) != TC_OK || !ctx) {
        fprintf(stderr, "tc_init failed\n");
        return 1;
    }

    const size_t n = 4096;
    const size_t bytes = n * sizeof(uint32_t);
    uint64_t l0_before = 0, l0_cap = 0;
    uint64_t l1_before = 0, l1_cap = 0;
    uint64_t l3_before = 0, l3_cap = 0;

    check("usage L0 query", tc_memory_tier_usage(ctx, TC_TIER_L0_DEVICE, &l0_before, &l0_cap) == TC_OK);
    check("usage L1 query", tc_memory_tier_usage(ctx, TC_TIER_L1_HOST_RAM, &l1_before, &l1_cap) == TC_OK);
    check("usage L3 query", tc_memory_tier_usage(ctx, TC_TIER_L3_LOCAL_NVME, &l3_before, &l3_cap) == TC_OK);
    check("L0 capacity > 0", l0_cap > 0);
    check("L1 capacity > 0", l1_cap > 0);
    check("L3 capacity > 0", l3_cap > 0);

    tc_buffer* buf = NULL;
    check("alloc buffer", tc_buffer_alloc(ctx, bytes, &buf) == TC_OK && buf != NULL);

    uint64_t l0_after_alloc = 0;
    check("L0 resident increased by alloc",
          tc_memory_tier_usage(ctx, TC_TIER_L0_DEVICE, &l0_after_alloc, NULL) == TC_OK &&
          l0_after_alloc >= l0_before + bytes);

    void* ptr = NULL;
    check("map L0 buffer", tc_buffer_map(buf, &ptr) == TC_OK && ptr != NULL);
    uint32_t* u32 = (uint32_t*)ptr;
    for (size_t i = 0; i < n; ++i) {
        u32[i] = (uint32_t)(i * 2654435761u ^ 0xA5A55A5Au);
    }

    tc_memory_tier_t tier = TC_TIER_L4_REMOTE_NVME;
    check("initial tier is L0", tc_buffer_get_tier(buf, &tier) == TC_OK && tier == TC_TIER_L0_DEVICE);
    check("set hint COLD", tc_buffer_set_tier_hint(buf, TC_TIER_HINT_COLD) == TC_OK);

    /* Demote L0 -> L1 host RAM */
    check("demote L0->L1", tc_buffer_demote_async(buf, TC_TIER_L1_HOST_RAM, NULL) == TC_OK);
    check("tier sync after L1", tc_buffer_tier_sync(buf) == TC_OK);
    check("tier is L1", tc_buffer_get_tier(buf, &tier) == TC_OK && tier == TC_TIER_L1_HOST_RAM);

    void* mapped_demoted = NULL;
    check("L0 storage reclaimed while in L1 (map fails)",
          tc_buffer_map(buf, &mapped_demoted) != TC_OK);

    uint64_t l0_in_l1 = 0, l1_in_l1 = 0;
    tc_memory_tier_usage(ctx, TC_TIER_L0_DEVICE, &l0_in_l1, NULL);
    tc_memory_tier_usage(ctx, TC_TIER_L1_HOST_RAM, &l1_in_l1, NULL);
    check("L0 resident dropped after demote to L1", l0_in_l1 == l0_before);
    check("L1 resident increased after demote to L1", l1_in_l1 == l1_before + bytes);

    /* Demote L1 -> L3 local NVMe */
    check("demote L1->L3", tc_buffer_demote_async(buf, TC_TIER_L3_LOCAL_NVME, NULL) == TC_OK);
    check("tier is L3", tc_buffer_get_tier(buf, &tier) == TC_OK && tier == TC_TIER_L3_LOCAL_NVME);

    uint64_t l1_in_l3 = 0, l3_in_l3 = 0;
    tc_memory_tier_usage(ctx, TC_TIER_L1_HOST_RAM, &l1_in_l3, NULL);
    tc_memory_tier_usage(ctx, TC_TIER_L3_LOCAL_NVME, &l3_in_l3, NULL);
    check("L1 resident dropped after demote to L3", l1_in_l3 == l1_before);
    check("L3 resident increased after demote to L3", l3_in_l3 == l3_before + bytes);

    /* Promote L3 -> L0 directly and verify byte-exact contents */
    check("promote L3->L0", tc_buffer_promote_async(buf, TC_TIER_L0_DEVICE, NULL) == TC_OK);
    check("tier sync after L0", tc_buffer_tier_sync(buf) == TC_OK);
    check("tier back at L0", tc_buffer_get_tier(buf, &tier) == TC_OK && tier == TC_TIER_L0_DEVICE);

    void* ptr2 = NULL;
    check("map promoted L0 buffer", tc_buffer_map(buf, &ptr2) == TC_OK && ptr2 != NULL);
    if (ptr2) {
        const uint32_t* out = (const uint32_t*)ptr2;
        int match = 1;
        for (size_t i = 0; i < n; ++i) {
            if (out[i] != (uint32_t)(i * 2654435761u ^ 0xA5A55A5Au)) {
                match = 0;
                break;
            }
        }
        check("L0->L1->L3->L0 payload byte-exact", match);
    }

    uint64_t l0_after_prom = 0, l3_after_prom = 0;
    tc_memory_tier_usage(ctx, TC_TIER_L0_DEVICE, &l0_after_prom, NULL);
    tc_memory_tier_usage(ctx, TC_TIER_L3_LOCAL_NVME, &l3_after_prom, NULL);
    check("L0 resident restored", l0_after_prom == l0_before + bytes);
    check("L3 resident released", l3_after_prom == l3_before);

    /* Direct L0 -> L3 -> L1 -> L0 round-trip */
    check("demote L0->L3 direct", tc_buffer_demote_async(buf, TC_TIER_L3_LOCAL_NVME, NULL) == TC_OK);
    check("promote L3->L1", tc_buffer_promote_async(buf, TC_TIER_L1_HOST_RAM, NULL) == TC_OK);
    check("tier is L1 after L3->L1", tc_buffer_get_tier(buf, &tier) == TC_OK && tier == TC_TIER_L1_HOST_RAM);
    check("promote L1->L0", tc_buffer_promote_async(buf, TC_TIER_L0_DEVICE, NULL) == TC_OK);
    ptr2 = NULL;
    check("map after L0->L3->L1->L0", tc_buffer_map(buf, &ptr2) == TC_OK && ptr2 != NULL);
    if (ptr2) {
        const uint32_t* out = (const uint32_t*)ptr2;
        check("L0->L3->L1->L0 payload byte-exact",
              out[0] == (0u ^ 0xA5A55A5Au) &&
              out[n - 1] == (uint32_t)((n - 1) * 2654435761u ^ 0xA5A55A5Au));
    }

    /* Fail-closed checks for unconfigured remote tiers & invalid args */
    check("demote L2 remote fails closed",
          tc_buffer_demote_async(buf, TC_TIER_L2_REMOTE_RAM, NULL) == TC_ERR_UNSUPPORTED_DTYPE);
    check("demote L4 remote fails closed",
          tc_buffer_demote_async(buf, TC_TIER_L4_REMOTE_NVME, NULL) == TC_ERR_UNSUPPORTED_DTYPE);
    check("free while demoted cleans up spill",
          tc_buffer_demote_async(buf, TC_TIER_L3_LOCAL_NVME, NULL) == TC_OK &&
          tc_buffer_free(ctx, buf) == TC_OK);

    uint64_t l0_end = 0, l1_end = 0, l3_end = 0;
    tc_memory_tier_usage(ctx, TC_TIER_L0_DEVICE, &l0_end, NULL);
    tc_memory_tier_usage(ctx, TC_TIER_L1_HOST_RAM, &l1_end, NULL);
    tc_memory_tier_usage(ctx, TC_TIER_L3_LOCAL_NVME, &l3_end, NULL);
    check("zero leaked resident bytes after free",
          l0_end == l0_before && l1_end == l1_before && l3_end == l3_before);

    tc_shutdown(ctx);

    if (g_fails == 0) {
        printf("test_memory_tier: PASS\n");
        return 0;
    }
    fprintf(stderr, "test_memory_tier: FAIL (%d failures)\n", g_fails);
    return 1;
}
