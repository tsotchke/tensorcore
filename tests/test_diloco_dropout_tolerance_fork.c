/* Kill a rank mid-outer-step and prove the epoch survives it.
 *
 * The existing test_diloco_async_failure_fork proves a Gloo peer loss is
 * *observable*. This one proves it can be *tolerated*: with
 * tc_diloco_config.tolerate_dropouts the anchor re-forms the group without
 * the lost peer under a new topology epoch and commits the inner-step-
 * weighted average over the deltas that arrived.
 *
 * Four scenarios, each in its own forked process so rank 0 is always a
 * process that had not touched a device before it forked its peers:
 *
 *   1. tolerate_dropouts = false: the loss still fails the round, nothing
 *      commits, and live parameters are untouched. The old contract is
 *      preserved exactly.
 *   2. tolerate_dropouts = true, three ranks, rank 2 killed: the anchor
 *      commits, the committed global equals the two-rank inner-step-
 *      weighted average computed independently here (bit for bit, same
 *      compression path), the round metadata records arrived/dropped/
 *      quorum/topology_epoch, outer_steps_completed goes to exactly 1, and
 *      the dropped rank's delta is nowhere in the result.
 *   3. The same with top-k sparse payloads, so the mesh's actual
 *      compression path is the one under test.
 *   4. Anchor plus zero others, below the quorum floor of anchor plus one:
 *      no commit, FAILED, and the reason is quorum.
 */

#include "tensorcore/tensorcore.h"

#if defined(_WIN32)
int main(void) { return 77; }
#else

#include <arpa/inet.h>
#include <math.h>
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

/* Small enough to reason about by hand; two parameters so a round is a
 * multi-step conversation a peer can vanish in the middle of. */
#define N_ELEMS 16
#define N_PARAMS 2

/* Inner-step counts for the round. Deliberately unequal: with equal counts
 * the weighted average collapses to the plain average and the test could
 * not tell the two apart. */
#define W_ANCHOR 3
#define W_PEER   7
#define W_DOOMED 5

#define SKIP_RC 77

static int fail(const char* scenario, const char* what) {
    fprintf(stderr, "diloco_dropout[%s]: FAIL: %s\n", scenario, what);
    return 1;
}

static int reserve_loopback_port(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    socklen_t len = sizeof(addr);
    if (getsockname(fd, (struct sockaddr*)&addr, &len) != 0) {
        close(fd);
        return -1;
    }
    const int port = (int)ntohs(addr.sin_port);
    close(fd);
    return port;
}

/* The anchor every rank registers, and each rank's local drift away from
 * it. All values are exactly representable in fp32 so the only rounding in
 * play is the one the runtime performs. */
static void fill_base(float* out, size_t param_index) {
    for (size_t i = 0; i < N_ELEMS; ++i) {
        out[i] = 1.0f + (float)i * 0.25f + (float)param_index;
    }
}

static void fill_delta(float* out, size_t param_index, int rank) {
    for (size_t i = 0; i < N_ELEMS; ++i) {
        const float sign = (rank % 2 == 0) ? 1.0f : -1.0f;
        out[i] = sign * (0.5f + (float)i * 0.125f) +
                 (float)rank * 0.0625f + (float)param_index * 0.03125f;
    }
}

/* The doomed rank's drift is enormous, so if any part of it reached the
 * committed weights the comparison below could not miss it. */
static void fill_doomed_delta(float* out, size_t param_index) {
    for (size_t i = 0; i < N_ELEMS; ++i) {
        out[i] = 1024.0f + (float)i + (float)param_index;
    }
}

/* The inner-step-weighted average, then one outer SGD step at lr = 1.0.
 * The operation order mirrors the runtime exactly: accumulate weight *
 * value in ascending rank order, scale once by the reciprocal of the
 * weight total, then add to the anchor. */
static void expected_committed_dense(const float* base,
                                     const float* delta_anchor,
                                     const float* delta_peer,
                                     float* out) {
    const float inverse = 1.0f / (float)(W_ANCHOR + W_PEER);
    for (size_t i = 0; i < N_ELEMS; ++i) {
        float accumulator = 0.0f;
        accumulator += (float)W_ANCHOR * delta_anchor[i];
        accumulator += (float)W_PEER * delta_peer[i];
        out[i] = base[i] + accumulator * inverse;
    }
}

/* ------------------------------------------------------------------------
 * Top-k reference. With N_ELEMS = 16 and keep_fraction = 0.01 the runtime
 * keeps K = max(1, 0) = 1 entry, so the reference is "the single largest
 * magnitude, round-tripped through fp16". Everything else is carried in
 * error feedback and contributes nothing to this round.
 * ------------------------------------------------------------------------ */

static uint16_t reference_f32_to_f16(float value) {
    union { float f; uint32_t u; } x;
    x.f = value;
    const uint32_t bits = x.u;
    const uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);
    const uint32_t exponent = (bits >> 23) & 0xffu;
    uint32_t mantissa = bits & 0x7fffffu;
    if (exponent == 0xffu) {
        return (uint16_t)(sign | (mantissa ? 0x7e00u : 0x7c00u));
    }
    int half_exponent = (int)exponent - 127 + 15;
    if (half_exponent >= 31) return (uint16_t)(sign | 0x7c00u);
    if (half_exponent <= 0) {
        if (half_exponent < -10) return sign;
        mantissa |= 0x800000u;
        const int shift = 14 - half_exponent;
        const uint32_t rounded = mantissa + ((1u << (shift - 1)) - 1u) +
                                 ((mantissa >> shift) & 1u);
        return (uint16_t)(sign | (rounded >> shift));
    }
    uint32_t rounded = mantissa + 0x0fffu + ((mantissa >> 13) & 1u);
    if (rounded & 0x800000u) {
        rounded = 0;
        ++half_exponent;
        if (half_exponent >= 31) return (uint16_t)(sign | 0x7c00u);
    }
    return (uint16_t)(sign |
                      ((uint32_t)half_exponent << 10) | (rounded >> 13));
}

static float reference_f16_to_f32(uint16_t half) {
    const uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
    uint32_t exponent = (half >> 10) & 0x1fu;
    uint32_t mantissa = half & 0x03ffu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            float result;
            memcpy(&result, &sign, 4);
            return result;
        }
        int e = -14;
        while ((mantissa & 0x0400u) == 0) { mantissa <<= 1; --e; }
        mantissa &= 0x03ffu;
        bits = sign | (uint32_t)((e + 127) << 23) | (mantissa << 13);
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }
    float result;
    memcpy(&result, &bits, 4);
    return result;
}

/* Mask a delta to its single largest-magnitude entry and round that entry
 * through fp16, which is what a top-k round actually puts on the wire. */
static void reference_topk_wire(const float* delta, float* out) {
    size_t best = 0;
    for (size_t i = 1; i < N_ELEMS; ++i) {
        if (fabsf(delta[i]) > fabsf(delta[best])) best = i;
    }
    for (size_t i = 0; i < N_ELEMS; ++i) out[i] = 0.0f;
    out[best] = reference_f16_to_f32(reference_f32_to_f16(delta[best]));
}

static void expected_committed_topk(const float* base,
                                    const float* delta_anchor,
                                    const float* delta_peer,
                                    float* out) {
    float wire_anchor[N_ELEMS];
    float wire_peer[N_ELEMS];
    reference_topk_wire(delta_anchor, wire_anchor);
    reference_topk_wire(delta_peer, wire_peer);
    const float inverse = 1.0f / (float)(W_ANCHOR + W_PEER);
    for (size_t i = 0; i < N_ELEMS; ++i) {
        float accumulator = 0.0f;
        accumulator += (float)W_ANCHOR * wire_anchor[i];
        accumulator += (float)W_PEER * wire_peer[i];
        out[i] = base[i] + accumulator * inverse;
    }
}

/* ------------------------------------------------------------------------
 * A rank, run in a forked child.
 * ------------------------------------------------------------------------ */

/* What a peer does after the rendezvous. */
typedef enum {
    /* Runs the whole outer step and, when asked, checks the committed
     * result against the same expectation the anchor uses. */
    ROLE_ACTIVE = 0,
    /* Shuts down cleanly on the go signal. Used to reproduce the existing
     * peer-loss contract with the flag off. */
    ROLE_LEAVE = 1,
    /* Runs the inner steps, launches the outer step so its delta is on the
     * wire or about to be, announces that, and then hangs until it is
     * killed. This is the preempted rank. */
    ROLE_DOOMED = 2,
    /* Runs the outer step against an anchor that has already gone. Checks
     * that losing the group is reported as such, keeps its own weights,
     * and counts no outer step. */
    ROLE_LOSS_OBSERVER = 3,
} peer_role;

typedef struct {
    const char*          url;
    int                  world_size;
    int                  rank;
    int                  inner_steps;
    int                  ready_fd;
    int                  go_fd;
    int                  submitted_fd;   /* ROLE_DOOMED only */
    int                  hang_fd;        /* ROLE_DOOMED only */
    bool                 tolerate;
    tc_diloco_compress_t compress;
    peer_role            role;
    /* When non-NULL the rank checks its own committed parameters against
     * this expectation, so a surviving peer proves it converged too. */
    void (*expected)(const float*, const float*, const float*, float*);
} rank_plan;

static int run_rank(const rank_plan* plan) {
    tc_context* ctx = NULL;
    tc_dist_ctx* dist = NULL;
    tc_diloco_ctx* d = NULL;
    tc_buffer* theta[N_PARAMS];
    float* values[N_PARAMS];
    float base[N_PARAMS][N_ELEMS];
    float delta[N_PARAMS][N_ELEMS];
    char token = 'R';
    int rc = 0;

    for (size_t p = 0; p < N_PARAMS; ++p) { theta[p] = NULL; values[p] = NULL; }

    if (tc_init(&ctx) != TC_OK) return 1;
    if (tc_dist_init(ctx, TC_DIST_GLOO, plan->world_size, plan->rank,
                     plan->url, &dist) != TC_OK) {
        tc_shutdown(ctx);
        return 1;
    }
    /* Rendezvous is complete: tell the anchor this rank exists. */
    if (write(plan->ready_fd, &token, 1) != 1) rc = 1;
    if (!rc && read(plan->go_fd, &token, 1) != 1) rc = 1;

    if (!rc && plan->role == ROLE_LEAVE) {
        /* Leave the group cleanly; the anchor sees the socket close. */
        if (dist) tc_dist_finalize(dist);
        tc_shutdown(ctx);
        return 0;
    }

    tc_diloco_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.inner_steps = 1;
    cfg.outer_lr = 1.0f;
    cfg.outer_optimizer = TC_DILOCO_OUTER_SGD;
    cfg.compress = plan->compress;
    cfg.async_overlap = true;
    cfg.tolerate_dropouts = plan->tolerate;

    if (!rc && tc_diloco_init(dist, &cfg, &d) != TC_OK) rc = 1;
    for (size_t p = 0; !rc && p < N_PARAMS; ++p) {
        fill_base(base[p], p);
        if (plan->rank == 2) {
            fill_doomed_delta(delta[p], p);
        } else {
            fill_delta(delta[p], p, plan->rank);
        }
        if (tc_buffer_alloc(ctx, N_ELEMS * sizeof(float), &theta[p]) != TC_OK ||
            tc_buffer_map(theta[p], (void**)&values[p]) != TC_OK) {
            rc = 1;
            break;
        }
        memcpy(values[p], base[p], sizeof(base[p]));
        char name[16];
        snprintf(name, sizeof(name), "p%zu", p);
        if (tc_diloco_add_parameter(d, name, theta[p], N_ELEMS,
                                    TC_DTYPE_F32) != TC_OK) {
            rc = 1;
        }
    }

    /* Local inner work: theta drifts away from the registered anchor, and
     * this rank's inner-step count becomes its weight in the average. */
    if (!rc) {
        for (size_t p = 0; p < N_PARAMS; ++p) {
            for (size_t i = 0; i < N_ELEMS; ++i) {
                values[p][i] = base[p][i] + delta[p][i];
            }
        }
        for (int step = 0; step < plan->inner_steps; ++step) {
            bool pending = false;
            if (tc_diloco_step(d, &pending) != TC_OK) { rc = 1; break; }
        }
    }

    if (!rc && tc_diloco_apply_outer(d) != TC_OK) rc = 1;

    if (!rc && plan->role == ROLE_LOSS_OBSERVER) {
        /* The anchor is gone. This rank is still running, so the state it
         * is left in is something a caller has to be able to read. */
        const tc_status_t background = tc_diloco_async_wait(d);
        tc_diloco_round_membership membership;
        memset(&membership, 0, sizeof(membership));
        if (background != TC_ERR_MEMBERSHIP_LOST) rc = 1;
        if (!rc && !tc_diloco_membership_lost(d)) rc = 1;
        if (!rc && tc_diloco_round_membership_get(
                       d, &membership, sizeof(membership)) != TC_OK) {
            rc = 1;
        }
        if (!rc && (membership.outcome != TC_DILOCO_ROUND_MEMBERSHIP_LOST ||
                    membership.membership_lost != 1)) {
            rc = 1;
        }
        if (!rc && tc_diloco_outer_steps_completed(d) != 0) rc = 1;
        /* Its inner work is discarded, not committed: the live parameters
         * are exactly where the inner loop left them, and only a rejoin at
         * a checkpoint boundary can move them. */
        for (size_t p = 0; !rc && p < N_PARAMS; ++p) {
            for (size_t i = 0; i < N_ELEMS; ++i) {
                const float want = base[p][i] + delta[p][i];
                if (memcmp(&values[p][i], &want, sizeof(float)) != 0) {
                    rc = 1;
                    break;
                }
            }
        }
        if (!rc && tc_diloco_async_commit(d) != TC_ERR_MEMBERSHIP_LOST) rc = 1;
        tc_diloco_finalize(d);
        for (size_t p = 0; p < N_PARAMS; ++p) {
            if (theta[p]) tc_buffer_free(ctx, theta[p]);
        }
        if (dist) tc_dist_finalize(dist);
        tc_shutdown(ctx);
        return rc;
    }

    if (plan->role == ROLE_DOOMED) {
        /* The delta is on the wire, or the worker is about to put it
         * there. Say so, then wait to be preempted. Whatever partial work
         * reaches the anchor from here must not survive into the weights. */
        char token = 'S';
        (void)write(plan->submitted_fd, &token, 1);
        for (;;) {
            char ignored = 0;
            if (read(plan->hang_fd, &ignored, 1) <= 0) break;
        }
        _exit(0);
    }

    if (!rc) {
        (void)tc_diloco_async_wait(d);
        if (tc_diloco_async_commit(d) != TC_OK) rc = 1;
    }

    if (!rc && plan->expected) {
        float anchor_delta[N_ELEMS];
        float peer_delta[N_ELEMS];
        float want[N_ELEMS];
        for (size_t p = 0; !rc && p < N_PARAMS; ++p) {
            fill_delta(anchor_delta, p, 0);
            fill_delta(peer_delta, p, 1);
            plan->expected(base[p], anchor_delta, peer_delta, want);
            for (size_t i = 0; i < N_ELEMS; ++i) {
                if (memcmp(&values[p][i], &want[i], sizeof(float)) != 0) {
                    rc = 1;
                    break;
                }
            }
        }
    }

    if (d) tc_diloco_finalize(d);
    for (size_t p = 0; p < N_PARAMS; ++p) {
        if (theta[p]) tc_buffer_free(ctx, theta[p]);
    }
    if (dist) tc_dist_finalize(dist);
    tc_shutdown(ctx);
    return rc;
}

/* ------------------------------------------------------------------------
 * Scenario driver. The caller is already a forked process, so it may
 * safely fork peers and then become rank 0 itself.
 * ------------------------------------------------------------------------ */

typedef struct {
    const char*          name;
    int                  world_size;
    bool                 tolerate;
    tc_diloco_compress_t compress;
    /* Rank that submits and is then preempted, or 0 for none. */
    int                  doomed_rank;
    /* Rank that leaves cleanly after the rendezvous, or 0 for none. */
    int                  leave_rank;
    /* When true the anchor itself leaves and a surviving peer reports what
     * losing the group looks like. Rank 0 is then a forked child too. */
    bool                 anchor_leaves;
} scenario;

/* The anchor leaves and a peer is left holding a round nobody will answer.
 * Rank 0 is a forked child here too, so the driver can order the departure
 * and still reap both ranks. */
static int scenario_run_anchor_leaves(const scenario* s) {
    const int port = reserve_loopback_port();
    if (port <= 0) {
        fprintf(stderr, "diloco_dropout[%s]: SKIP: no loopback port\n", s->name);
        return SKIP_RC;
    }
    char url[96];
    snprintf(url, sizeof(url), "gloo+tcp://127.0.0.1:%d", port);

    int ready_pipe[2];
    int go_pipe[2][2];
    if (pipe(ready_pipe) != 0 || pipe(go_pipe[0]) != 0 ||
        pipe(go_pipe[1]) != 0) {
        return fail(s->name, "pipe");
    }

    pid_t ranks[2];
    for (int r = 0; r < 2; ++r) {
        const pid_t child = fork();
        if (child < 0) return fail(s->name, "fork");
        if (child == 0) {
            alarm(90);
            close(ready_pipe[0]);
            rank_plan plan;
            memset(&plan, 0, sizeof(plan));
            plan.url = url;
            plan.world_size = 2;
            plan.rank = r;
            plan.inner_steps = W_PEER;
            plan.ready_fd = ready_pipe[1];
            plan.go_fd = go_pipe[r][0];
            plan.tolerate = true;
            plan.compress = s->compress;
            plan.role = (r == 0) ? ROLE_LEAVE : ROLE_LOSS_OBSERVER;
            _exit(run_rank(&plan) ? 1 : 0);
        }
        ranks[r] = child;
    }
    close(ready_pipe[1]);
    close(go_pipe[0][0]);
    close(go_pipe[1][0]);

    int rc = 0;
    for (int r = 0; !rc && r < 2; ++r) {
        char token = 0;
        if (read(ready_pipe[0], &token, 1) != 1) {
            rc |= fail(s->name, "rank ready");
        }
    }
    close(ready_pipe[0]);

    /* The anchor goes first and is fully gone before the peer starts its
     * outer step, so "no answer is coming" is a fact and not a race. */
    char token = 'G';
    if (!rc && write(go_pipe[0][1], &token, 1) != 1) {
        rc |= fail(s->name, "release anchor");
    }
    int status = 0;
    if (!rc && (waitpid(ranks[0], &status, 0) < 0 || !WIFEXITED(status) ||
                WEXITSTATUS(status) != 0)) {
        rc |= fail(s->name, "anchor departure");
    }
    if (!rc && write(go_pipe[1][1], &token, 1) != 1) {
        rc |= fail(s->name, "release peer");
    }
    if (!rc && (waitpid(ranks[1], &status, 0) < 0 || !WIFEXITED(status))) {
        rc |= fail(s->name, "peer did not exit");
    } else if (!rc && WEXITSTATUS(status) != 0) {
        rc |= fail(s->name, "peer did not report losing the group");
    }
    close(go_pipe[0][1]);
    close(go_pipe[1][1]);
    return rc ? 1 : 0;
}

static int scenario_run(const scenario* s) {
    if (s->anchor_leaves) return scenario_run_anchor_leaves(s);
    const int port = reserve_loopback_port();
    if (port <= 0) {
        fprintf(stderr, "diloco_dropout[%s]: SKIP: no loopback port\n", s->name);
        return SKIP_RC;
    }
    char url[96];
    snprintf(url, sizeof(url), "gloo+tcp://127.0.0.1:%d", port);

    const int peer_count = s->world_size - 1;
    /* One go pipe per peer: a shared pipe lets one peer consume another's
     * release byte, and this test depends on knowing exactly which rank is
     * where when the loss lands. */
    int ready_pipe[2];
    int submitted_pipe[2];
    int go_pipe[8][2];
    int hang_pipe[8][2];
    if (pipe(ready_pipe) != 0 || pipe(submitted_pipe) != 0) {
        return fail(s->name, "pipe");
    }
    for (int r = 0; r < peer_count; ++r) {
        if (pipe(go_pipe[r]) != 0 || pipe(hang_pipe[r]) != 0) {
            return fail(s->name, "peer pipe");
        }
    }

    pid_t peers[8];
    for (int r = 1; r <= peer_count; ++r) {
        const pid_t child = fork();
        if (child < 0) return fail(s->name, "fork");
        if (child == 0) {
            alarm(90);
            close(ready_pipe[0]);
            close(submitted_pipe[0]);
            rank_plan plan;
            memset(&plan, 0, sizeof(plan));
            plan.url = url;
            plan.world_size = s->world_size;
            plan.rank = r;
            plan.inner_steps = (r == s->doomed_rank) ? W_DOOMED : W_PEER;
            plan.ready_fd = ready_pipe[1];
            plan.go_fd = go_pipe[r - 1][0];
            plan.submitted_fd = submitted_pipe[1];
            plan.hang_fd = hang_pipe[r - 1][0];
            plan.tolerate = s->tolerate;
            plan.compress = s->compress;
            if (r == s->doomed_rank) {
                plan.role = ROLE_DOOMED;
            } else if (r == s->leave_rank) {
                plan.role = ROLE_LEAVE;
            } else {
                plan.role = ROLE_ACTIVE;
                /* A surviving peer checks the same expectation the anchor
                 * does, so "the anchor committed" is not the whole story. */
                if (s->tolerate) {
                    plan.expected = (s->compress == TC_DILOCO_COMPRESS_NONE)
                                        ? expected_committed_dense
                                        : expected_committed_topk;
                }
            }
            _exit(run_rank(&plan) ? 1 : 0);
        }
        peers[r - 1] = child;
    }
    close(ready_pipe[1]);
    close(submitted_pipe[1]);
    for (int r = 0; r < peer_count; ++r) close(go_pipe[r][0]);
    for (int r = 0; r < peer_count; ++r) close(hang_pipe[r][0]);

    int rc = 0;
    tc_context* ctx = NULL;
    tc_dist_ctx* dist = NULL;
    tc_diloco_ctx* d = NULL;
    tc_buffer* theta[N_PARAMS];
    float* values[N_PARAMS];
    float base[N_PARAMS][N_ELEMS];
    float delta[N_PARAMS][N_ELEMS];
    for (size_t p = 0; p < N_PARAMS; ++p) { theta[p] = NULL; values[p] = NULL; }

    if (tc_init(&ctx) != TC_OK) rc |= fail(s->name, "tc_init");
    if (!rc && tc_dist_init(ctx, TC_DIST_GLOO, s->world_size, 0, url,
                            &dist) != TC_OK) {
        rc |= fail(s->name, "anchor dist init");
    }

    /* Wait for every peer to finish the rendezvous before disturbing it. */
    for (int r = 0; !rc && r < peer_count; ++r) {
        char token = 0;
        if (read(ready_pipe[0], &token, 1) != 1) {
            rc |= fail(s->name, "peer ready");
        }
    }
    close(ready_pipe[0]);

    /* Release every peer. */
    for (int r = 0; !rc && r < peer_count; ++r) {
        char token = 'G';
        if (write(go_pipe[r][1], &token, 1) != 1) {
            rc |= fail(s->name, "peer release");
        }
    }

    if (!rc && s->leave_rank > 0) {
        int status = 0;
        if (waitpid(peers[s->leave_rank - 1], &status, 0) < 0 ||
            !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            rc |= fail(s->name, "peer clean shutdown");
        }
    }

    /* Take the doomed rank away only once it says its delta is on the wire.
     * The anchor has not started reading yet, so whatever of that delta
     * reached the socket is partial work that must not survive. */
    if (!rc && s->doomed_rank > 0) {
        char token = 0;
        if (read(submitted_pipe[0], &token, 1) != 1) {
            rc |= fail(s->name, "doomed peer never submitted");
        }
        if (!rc && kill(peers[s->doomed_rank - 1], SIGKILL) != 0) {
            rc |= fail(s->name, "kill doomed peer");
        }
        int status = 0;
        if (!rc && waitpid(peers[s->doomed_rank - 1], &status, 0) < 0) {
            rc |= fail(s->name, "reap doomed peer");
        }
    }
    close(submitted_pipe[0]);

    tc_diloco_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.inner_steps = 1;
    cfg.outer_lr = 1.0f;
    cfg.outer_optimizer = TC_DILOCO_OUTER_SGD;
    cfg.compress = s->compress;
    cfg.async_overlap = true;
    cfg.tolerate_dropouts = s->tolerate;

    if (!rc && tc_diloco_init(dist, &cfg, &d) != TC_OK) {
        rc |= fail(s->name, "anchor diloco init");
    }
    /* Bind the round to a non-zero starting topology epoch so "the re-form
     * incremented it" is a statement about this round, not about zero. */
    if (!rc && tc_diloco_state_set_epochs(d, 7, 3) != TC_OK) {
        rc |= fail(s->name, "set epochs");
    }

    for (size_t p = 0; !rc && p < N_PARAMS; ++p) {
        fill_base(base[p], p);
        fill_delta(delta[p], p, 0);
        if (tc_buffer_alloc(ctx, N_ELEMS * sizeof(float), &theta[p]) != TC_OK ||
            tc_buffer_map(theta[p], (void**)&values[p]) != TC_OK) {
            rc |= fail(s->name, "anchor buffer");
            break;
        }
        memcpy(values[p], base[p], sizeof(base[p]));
        char name[16];
        snprintf(name, sizeof(name), "p%zu", p);
        if (tc_diloco_add_parameter(d, name, theta[p], N_ELEMS,
                                    TC_DTYPE_F32) != TC_OK) {
            rc |= fail(s->name, "anchor add parameter");
        }
    }
    if (!rc) {
        for (size_t p = 0; p < N_PARAMS; ++p) {
            for (size_t i = 0; i < N_ELEMS; ++i) {
                values[p][i] = base[p][i] + delta[p][i];
            }
        }
        for (int step = 0; step < W_ANCHOR; ++step) {
            bool pending = false;
            if (tc_diloco_step(d, &pending) != TC_OK) {
                rc |= fail(s->name, "anchor inner step");
                break;
            }
        }
    }
    if (!rc && tc_diloco_apply_outer(d) != TC_OK) {
        rc |= fail(s->name, "anchor launch");
    }

    const tc_status_t background = rc ? TC_OK : tc_diloco_async_wait(d);
    tc_diloco_async_state_t state = TC_DILOCO_ASYNC_IDLE;
    tc_status_t polled = TC_OK;
    uint64_t round_id = 0;
    if (!rc && tc_diloco_async_poll(d, &state, &polled, &round_id) != TC_OK) {
        rc |= fail(s->name, "poll");
    }

    tc_diloco_round_membership membership;
    memset(&membership, 0, sizeof(membership));
    if (!rc && tc_diloco_round_membership_get(
                   d, &membership, sizeof(membership)) != TC_OK) {
        rc |= fail(s->name, "membership query");
    }

    /* ---------------- scenario-specific assertions ---------------- */

    if (!rc && !s->tolerate) {
        /* The preserved contract: a lost peer still fails the round. */
        if (background == TC_OK) {
            rc |= fail(s->name, "peer loss was reported as success");
        }
        if (!rc && state != TC_DILOCO_ASYNC_FAILED) {
            rc |= fail(s->name, "intolerant round did not fail");
        }
        if (!rc && tc_diloco_outer_steps_completed(d) != 0) {
            rc |= fail(s->name, "intolerant failed round was counted");
        }
        for (size_t p = 0; !rc && p < N_PARAMS; ++p) {
            for (size_t i = 0; i < N_ELEMS; ++i) {
                const float want = base[p][i] + delta[p][i];
                if (memcmp(&values[p][i], &want, sizeof(float)) != 0) {
                    rc |= fail(s->name, "intolerant failure moved parameters");
                    break;
                }
            }
        }
        if (!rc && tc_diloco_async_commit(d) != background) {
            rc |= fail(s->name, "intolerant commit did not acknowledge");
        }
    } else if (!rc && s->world_size == 2) {
        /* Anchor plus zero others is below the anchor-plus-one floor. */
        if (state != TC_DILOCO_ASYNC_FAILED || background != TC_ERR_QUORUM) {
            rc |= fail(s->name, "below-quorum round did not fail on quorum");
        }
        if (!rc && membership.outcome != TC_DILOCO_ROUND_QUORUM_LOST) {
            rc |= fail(s->name, "below-quorum outcome not recorded");
        }
        if (!rc && (membership.arrived_ranks != 1 ||
                    membership.dropped_ranks != 1 ||
                    membership.quorum != TC_DILOCO_QUORUM_FLOOR_DEFAULT)) {
            rc |= fail(s->name, "below-quorum counts");
        }
        if (!rc && tc_diloco_outer_steps_completed(d) != 0) {
            rc |= fail(s->name, "below-quorum round was counted");
        }
        for (size_t p = 0; !rc && p < N_PARAMS; ++p) {
            for (size_t i = 0; i < N_ELEMS; ++i) {
                const float want = base[p][i] + delta[p][i];
                if (memcmp(&values[p][i], &want, sizeof(float)) != 0) {
                    rc |= fail(s->name, "below-quorum round moved parameters");
                    break;
                }
            }
        }
        if (!rc && tc_diloco_async_commit(d) != TC_ERR_QUORUM) {
            rc |= fail(s->name, "below-quorum commit did not return quorum");
        }
    } else if (!rc) {
        /* The tolerated drop. */
        if (background != TC_OK || state != TC_DILOCO_ASYNC_READY) {
            rc |= fail(s->name, "tolerated round did not reach READY");
        }
        if (!rc && round_id != 1) rc |= fail(s->name, "round identity");
        if (!rc && tc_diloco_async_commit(d) != TC_OK) {
            rc |= fail(s->name, "tolerated commit");
        }
        if (!rc && tc_diloco_outer_steps_completed(d) != 1) {
            rc |= fail(s->name, "tolerated round not counted exactly once");
        }
        if (!rc && tc_diloco_round_membership_get(
                       d, &membership, sizeof(membership)) != TC_OK) {
            rc |= fail(s->name, "membership query after commit");
        }
        if (!rc && (membership.arrived_ranks != 2 ||
                    membership.dropped_ranks != 1 ||
                    membership.arrived_mask != 0x3u ||
                    membership.dropped_mask != 0x4u)) {
            rc |= fail(s->name, "arrived/dropped record");
        }
        if (!rc && membership.quorum != TC_DILOCO_QUORUM_FLOOR_DEFAULT) {
            rc |= fail(s->name, "quorum record");
        }
        if (!rc && membership.outcome != TC_DILOCO_ROUND_TOLERATED_DROP) {
            rc |= fail(s->name, "outcome record");
        }
        if (!rc && membership.membership_lost != 0) {
            rc |= fail(s->name, "anchor reported itself as lost");
        }
        if (!rc && membership.topology_epoch != 8) {
            rc |= fail(s->name, "re-form did not increment topology epoch");
        }
        if (!rc &&
            membership.inner_step_weight_total != (W_ANCHOR + W_PEER)) {
            rc |= fail(s->name, "inner-step weight total");
        }
        if (!rc && membership.world_size != 3) {
            rc |= fail(s->name, "world size record");
        }

        /* The committed global, computed here from the two deltas that
         * arrived, under the same compression path. */
        float want[N_ELEMS];
        float anchor_delta[N_ELEMS];
        float peer_delta[N_ELEMS];
        for (size_t p = 0; !rc && p < N_PARAMS; ++p) {
            fill_delta(anchor_delta, p, 0);
            fill_delta(peer_delta, p, 1);
            if (s->compress == TC_DILOCO_COMPRESS_NONE) {
                expected_committed_dense(base[p], anchor_delta, peer_delta, want);
            } else {
                expected_committed_topk(base[p], anchor_delta, peer_delta, want);
            }
            for (size_t i = 0; i < N_ELEMS; ++i) {
                if (memcmp(&values[p][i], &want[i], sizeof(float)) != 0) {
                    fprintf(stderr,
                            "diloco_dropout[%s]: param %zu elem %zu got %.9g "
                            "want %.9g\n",
                            s->name, p, i, (double)values[p][i], (double)want[i]);
                    rc |= fail(s->name,
                               "committed global is not the weighted average "
                               "of the arrived deltas");
                    break;
                }
            }
        }

        /* The dropped rank's delta is enormous; if any fraction of it had
         * entered the average the committed value would exceed the anchor
         * by orders of magnitude. Assert that directly as well, so the
         * claim does not rest only on the bitwise comparison. */
        for (size_t p = 0; !rc && p < N_PARAMS; ++p) {
            for (size_t i = 0; i < N_ELEMS; ++i) {
                if (values[p][i] > base[p][i] + 64.0f) {
                    rc |= fail(s->name, "dropped rank's delta reached the weights");
                    break;
                }
            }
        }

        /* The membership record is checkpoint state, not just a runtime
         * readout: a tolerant context refuses the older wire versions that
         * cannot carry it, and v3 writes it under the payload digest. */
        if (!rc) {
            size_t v2_size = 0;
            if (tc_diloco_state_size(d, TC_DILOCO_STATE_ABI_VERSION_2,
                                     &v2_size) != TC_ERR_ABI_MISMATCH) {
                rc |= fail(s->name,
                           "a tolerant context emitted a v2 blob that cannot "
                           "carry the membership record");
            }
        }
        if (!rc) {
            size_t blob_size = 0;
            if (tc_diloco_state_size(d, TC_DILOCO_STATE_ABI_VERSION_3,
                                     &blob_size) != TC_OK) {
                rc |= fail(s->name, "v3 state size");
            } else {
                unsigned char* blob = (unsigned char*)malloc(blob_size);
                size_t written = 0;
                if (!blob ||
                    tc_diloco_state_serialize(d, TC_DILOCO_STATE_ABI_VERSION_3,
                                              blob, blob_size,
                                              &written) != TC_OK ||
                    written != blob_size ||
                    memcmp(blob, "TCDLSTA3", 8) != 0) {
                    rc |= fail(s->name, "v3 state serialize");
                }
                free(blob);
            }
        }
    }

    if (d) {
        if (!rc) {
            if (tc_diloco_finalize(d) != TC_OK) rc |= fail(s->name, "finalize");
        } else {
            (void)tc_diloco_async_commit(d);
            (void)tc_diloco_finalize(d);
        }
    }
    for (size_t p = 0; p < N_PARAMS; ++p) {
        if (theta[p]) tc_buffer_free(ctx, theta[p]);
    }
    if (dist) tc_dist_finalize(dist);
    if (ctx) tc_shutdown(ctx);

    /* Reap the survivors. A surviving peer that disagreed with the anchor
     * about the committed weights exits non-zero. */
    for (int r = 1; r <= peer_count; ++r) {
        if (r == s->doomed_rank || r == s->leave_rank) continue;
        int status = 0;
        if (waitpid(peers[r - 1], &status, 0) < 0 || !WIFEXITED(status)) {
            rc |= fail(s->name, "surviving peer did not exit");
        } else if (WEXITSTATUS(status) != 0) {
            rc |= fail(s->name, "surviving peer disagreed or failed");
        }
    }
    for (int r = 0; r < peer_count; ++r) {
        close(go_pipe[r][1]);
        close(hang_pipe[r][1]);
    }
    return rc ? 1 : 0;
}

/* Three-rank deterministic regression for a late result-write failure:
 * rank 2 sends its full Round 1 contribution and exits before reading the
 * broadcast reply, forcing the anchor's reply write to fail and invoke
 * stop_elastic_peer(). Both surviving ranks (0 and 1) must still agree on
 * Round 1's committed state and epoch, and then cleanly negotiate rank 2's
 * drop in Round 2 with bitwise-identical weights and metadata. */
static void expected_committed_dense_3(const float* base,
                                       const float* d0,
                                       const float* d1,
                                       const float* d2,
                                       float* out) {
    const float inv = 1.0f / (float)(W_ANCHOR + W_PEER + W_DOOMED);
    for (size_t i = 0; i < N_ELEMS; ++i) {
        const float sum = (float)W_ANCHOR * d0[i] +
                          (float)W_PEER * d1[i] +
                          (float)W_DOOMED * d2[i];
        out[i] = base[i] + sum * inv;
    }
}

static int run_late_write_peer(const char* url, int rank,
                               int ready_fd, int go_fd, int sent_fd) {
    tc_context* ctx = NULL;
    tc_dist_ctx* dist = NULL;
    tc_diloco_ctx* d = NULL;
    tc_buffer* theta = NULL;
    float* values = NULL;
    float base[N_ELEMS];
    float d0[N_ELEMS];
    float d1[N_ELEMS];
    float d2[N_ELEMS];
    float r1_want[N_ELEMS];
    float r2_want[N_ELEMS];
    int rc = 0;

    if (tc_init(&ctx) != TC_OK) return 1;
    if (tc_dist_init(ctx, TC_DIST_GLOO, 3, rank, url, &dist) != TC_OK) {
        tc_shutdown(ctx);
        return 1;
    }

    char token = 'R';
    if (write(ready_fd, &token, 1) != 1) rc = 1;

    tc_diloco_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.inner_steps = 1;
    cfg.outer_lr = 1.0f;
    cfg.outer_optimizer = TC_DILOCO_OUTER_SGD;
    cfg.compress = TC_DILOCO_COMPRESS_NONE;
    cfg.async_overlap = true;
    cfg.tolerate_dropouts = true;
    cfg.quorum_floor = 2;

    if (!rc && tc_diloco_init_ex(dist, &cfg, TC_DILOCO_CONFIG_V2_SIZE,
                                 TC_DILOCO_CONFIG_ABI_VERSION_2, &d) != TC_OK) {
        rc = 1;
    }

    if (!rc) {
        fill_base(base, 0);
        fill_delta(d0, 0, 0);
        fill_delta(d1, 0, 1);
        fill_delta(d2, 0, 2);
        expected_committed_dense_3(base, d0, d1, d2, r1_want);
        {
            float d0_r2[N_ELEMS], d1_r2[N_ELEMS];
            for (size_t i = 0; i < N_ELEMS; ++i) {
                d0_r2[i] = (r1_want[i] + d0[i]) - r1_want[i];
                d1_r2[i] = (r1_want[i] + d1[i]) - r1_want[i];
            }
            expected_committed_dense(r1_want, d0_r2, d1_r2, r2_want);
        }
        if (tc_buffer_alloc(ctx, N_ELEMS * sizeof(float), &theta) != TC_OK ||
            tc_buffer_map(theta, (void**)&values) != TC_OK) {
            rc = 1;
        } else {
            memcpy(values, base, sizeof(base));
            if (tc_diloco_add_parameter(d, "p0", theta, N_ELEMS,
                                        TC_DTYPE_F32) != TC_OK) {
                rc = 1;
            }
        }
    }

    if (!rc) {
        char go = 0;
        if (read(go_fd, &go, 1) != 1) rc = 1;
    }

    /* Round 1 local drift and inner steps. */
    const int my_w = (rank == 1) ? W_PEER : W_DOOMED;
    if (!rc) {
        const float* my_d = (rank == 1) ? d1 : d2;
        for (size_t i = 0; i < N_ELEMS; ++i) {
            values[i] = base[i] + my_d[i];
        }
        for (int s = 0; s < my_w; ++s) {
            bool pending = false;
            if (tc_diloco_step(d, &pending) != TC_OK) { rc = 1; break; }
        }
    }
    if (!rc && tc_diloco_apply_outer(d) != TC_OK) rc = 1;

    if (rank == 2) {
        /* Let the async worker flush the single-param Round 1 request into
         * rank 0's receive buffer while rank 1 is still held, then exit before
         * reading the broadcast reply so rank 0 hits stop_elastic_peer(). */
        usleep(80000);
        char sent = 'S';
        (void)write(sent_fd, &sent, 1);
        _exit(0);
    }

    /* Rank 1: commit Round 1 and verify full 3-rank consensus. */
    if (!rc) {
        if (tc_diloco_async_wait(d) != TC_OK ||
            tc_diloco_async_commit(d) != TC_OK) {
            rc = 1;
        }
    }
    if (!rc) {
        tc_diloco_round_membership m;
        memset(&m, 0, sizeof(m));
        if (tc_diloco_outer_steps_completed(d) != 1 ||
            tc_diloco_round_membership_get(d, &m, sizeof(m)) != TC_OK ||
            m.arrived_ranks != 3 || m.dropped_ranks != 0 ||
            m.arrived_mask != 0x7u || m.dropped_mask != 0u ||
            m.outcome != TC_DILOCO_ROUND_COMPLETE ||
            m.topology_epoch != 0) {
            rc = 1;
        }
        for (size_t i = 0; !rc && i < N_ELEMS; ++i) {
            if (memcmp(&values[i], &r1_want[i], sizeof(float)) != 0) {
                rc = 1;
                break;
            }
        }
    }

    /* Round 2: rank 1 and anchor must both negotiate rank 2's drop cleanly
     * with identical epoch, masks, and bitwise-identical weights. */
    if (!rc) {
        for (size_t i = 0; i < N_ELEMS; ++i) {
            values[i] = r1_want[i] + d1[i];
        }
        for (int s = 0; s < W_PEER; ++s) {
            bool pending = false;
            if (tc_diloco_step(d, &pending) != TC_OK) { rc = 1; break; }
        }
    }
    if (!rc && (tc_diloco_apply_outer(d) != TC_OK ||
                tc_diloco_async_wait(d) != TC_OK ||
                tc_diloco_async_commit(d) != TC_OK)) {
        rc = 1;
    }
    if (!rc) {
        tc_diloco_round_membership m;
        memset(&m, 0, sizeof(m));
        if (tc_diloco_outer_steps_completed(d) != 2 ||
            tc_diloco_round_membership_get(d, &m, sizeof(m)) != TC_OK ||
            m.arrived_ranks != 2 || m.dropped_ranks != 1 ||
            m.arrived_mask != 0x3u || m.dropped_mask != 0x4u ||
            m.outcome != TC_DILOCO_ROUND_TOLERATED_DROP ||
            m.topology_epoch != 1 ||
            m.inner_step_weight_total != (W_ANCHOR + W_PEER)) {
            rc = 1;
        }
        for (size_t i = 0; !rc && i < N_ELEMS; ++i) {
            if (memcmp(&values[i], &r2_want[i], sizeof(float)) != 0) {
                rc = 1;
                break;
            }
        }
    }

    if (d) tc_diloco_finalize(d);
    if (theta) tc_buffer_free(ctx, theta);
    if (dist) tc_dist_finalize(dist);
    tc_shutdown(ctx);
    return rc;
}

static int scenario_run_late_write_drop(void) {
    const char* name = "late-write-drop";
    const int port = reserve_loopback_port();
    if (port <= 0) {
        fprintf(stderr, "diloco_dropout[%s]: SKIP: no loopback port\n", name);
        return SKIP_RC;
    }
    char url[96];
    snprintf(url, sizeof(url), "gloo+tcp://127.0.0.1:%d", port);

    int ready_pipe[2], r1_go[2], r2_go[2], r2_sent[2];
    if (pipe(ready_pipe) != 0 || pipe(r1_go) != 0 ||
        pipe(r2_go) != 0 || pipe(r2_sent) != 0) {
        return fail(name, "pipe");
    }

    pid_t peer1 = fork();
    if (peer1 < 0) return fail(name, "fork peer1");
    if (peer1 == 0) {
        alarm(90);
        close(ready_pipe[0]); close(r1_go[1]);
        close(r2_go[0]); close(r2_go[1]); close(r2_sent[0]); close(r2_sent[1]);
        usleep(60000);
        _exit(run_late_write_peer(url, 1, ready_pipe[1], r1_go[0], -1));
    }

    pid_t peer2 = fork();
    if (peer2 < 0) return fail(name, "fork peer2");
    if (peer2 == 0) {
        alarm(90);
        close(ready_pipe[0]); close(r2_go[1]); close(r2_sent[0]);
        close(r1_go[0]); close(r1_go[1]);
        usleep(120000);
        _exit(run_late_write_peer(url, 2, ready_pipe[1], r2_go[0], r2_sent[1]));
    }

    close(ready_pipe[1]); close(r1_go[0]); close(r2_go[0]); close(r2_sent[1]);

    tc_context* ctx = NULL;
    tc_dist_ctx* dist = NULL;
    tc_diloco_ctx* d = NULL;
    tc_buffer* theta = NULL;
    float* values = NULL;
    float base[N_ELEMS];
    float d0[N_ELEMS];
    float d1[N_ELEMS];
    float d2[N_ELEMS];
    float r1_want[N_ELEMS];
    float r2_want[N_ELEMS];
    int rc = 0;

    if (tc_init(&ctx) != TC_OK) rc |= fail(name, "tc_init");
    if (!rc && tc_dist_init(ctx, TC_DIST_GLOO, 3, 0, url, &dist) != TC_OK) {
        rc |= fail(name, "tc_dist_init");
    }

    for (int i = 0; !rc && i < 2; ++i) {
        char token = 0;
        if (read(ready_pipe[0], &token, 1) != 1) rc |= fail(name, "ready sync");
    }

    tc_diloco_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.inner_steps = 1;
    cfg.outer_lr = 1.0f;
    cfg.outer_optimizer = TC_DILOCO_OUTER_SGD;
    cfg.compress = TC_DILOCO_COMPRESS_NONE;
    cfg.async_overlap = true;
    cfg.tolerate_dropouts = true;
    cfg.quorum_floor = 2;

    if (!rc && tc_diloco_init_ex(dist, &cfg, TC_DILOCO_CONFIG_V2_SIZE,
                                 TC_DILOCO_CONFIG_ABI_VERSION_2, &d) != TC_OK) {
        rc |= fail(name, "tc_diloco_init_ex");
    }

    if (!rc) {
        fill_base(base, 0);
        fill_delta(d0, 0, 0);
        fill_delta(d1, 0, 1);
        fill_delta(d2, 0, 2);
        expected_committed_dense_3(base, d0, d1, d2, r1_want);
        {
            float d0_r2[N_ELEMS], d1_r2[N_ELEMS];
            for (size_t i = 0; i < N_ELEMS; ++i) {
                d0_r2[i] = (r1_want[i] + d0[i]) - r1_want[i];
                d1_r2[i] = (r1_want[i] + d1[i]) - r1_want[i];
            }
            expected_committed_dense(r1_want, d0_r2, d1_r2, r2_want);
        }
        if (tc_buffer_alloc(ctx, N_ELEMS * sizeof(float), &theta) != TC_OK ||
            tc_buffer_map(theta, (void**)&values) != TC_OK) {
            rc |= fail(name, "alloc/map");
        } else {
            memcpy(values, base, sizeof(base));
            if (tc_diloco_add_parameter(d, "p0", theta, N_ELEMS,
                                        TC_DTYPE_F32) != TC_OK) {
                rc |= fail(name, "add_parameter");
            }
        }
    }

    /* Release rank 2 first so it queues its Round 1 request and exits before
     * rank 0 and rank 1 run Round 1 broadcast. */
    if (!rc) {
        char go = 'G';
        if (write(r2_go[1], &go, 1) != 1) rc |= fail(name, "release rank 2");
        char sent = 0;
        if (!rc && read(r2_sent[0], &sent, 1) != 1) {
            rc |= fail(name, "wait rank 2 sent");
        }
        int st2 = 0;
        (void)waitpid(peer2, &st2, 0);
        if (!rc && write(r1_go[1], &go, 1) != 1) rc |= fail(name, "release rank 1");
    }

    /* Anchor Round 1. */
    if (!rc) {
        for (size_t i = 0; i < N_ELEMS; ++i) {
            values[i] = base[i] + d0[i];
        }
        for (int s = 0; s < W_ANCHOR; ++s) {
            bool pending = false;
            if (tc_diloco_step(d, &pending) != TC_OK) { rc |= fail(name, "r1 step"); break; }
        }
    }
    if (!rc && (tc_diloco_apply_outer(d) != TC_OK ||
                tc_diloco_async_wait(d) != TC_OK ||
                tc_diloco_async_commit(d) != TC_OK)) {
        rc |= fail(name, "anchor Round 1 commit");
    }
    if (!rc) {
        tc_diloco_round_membership m;
        memset(&m, 0, sizeof(m));
        if (tc_diloco_outer_steps_completed(d) != 1 ||
            tc_diloco_round_membership_get(d, &m, sizeof(m)) != TC_OK ||
            m.arrived_ranks != 3 || m.dropped_ranks != 0 ||
            m.arrived_mask != 0x7u || m.dropped_mask != 0u ||
            m.outcome != TC_DILOCO_ROUND_COMPLETE ||
            m.topology_epoch != 0) {
            rc |= fail(name, "anchor Round 1 membership/epoch diverged");
        }
        for (size_t i = 0; !rc && i < N_ELEMS; ++i) {
            if (memcmp(&values[i], &r1_want[i], sizeof(float)) != 0) {
                rc |= fail(name, "anchor Round 1 weights mismatch");
                break;
            }
        }
    }

    /* Anchor Round 2: must cleanly drop rank 2 in lockstep with rank 1. */
    if (!rc) {
        for (size_t i = 0; i < N_ELEMS; ++i) {
            values[i] = r1_want[i] + d0[i];
        }
        for (int s = 0; s < W_ANCHOR; ++s) {
            bool pending = false;
            if (tc_diloco_step(d, &pending) != TC_OK) { rc |= fail(name, "r2 step"); break; }
        }
    }
    if (!rc && (tc_diloco_apply_outer(d) != TC_OK ||
                tc_diloco_async_wait(d) != TC_OK ||
                tc_diloco_async_commit(d) != TC_OK)) {
        rc |= fail(name, "anchor Round 2 commit");
    }
    if (!rc) {
        tc_diloco_round_membership m;
        memset(&m, 0, sizeof(m));
        if (tc_diloco_outer_steps_completed(d) != 2 ||
            tc_diloco_round_membership_get(d, &m, sizeof(m)) != TC_OK ||
            m.arrived_ranks != 2 || m.dropped_ranks != 1 ||
            m.arrived_mask != 0x3u || m.dropped_mask != 0x4u ||
            m.outcome != TC_DILOCO_ROUND_TOLERATED_DROP ||
            m.topology_epoch != 1 ||
            m.inner_step_weight_total != (W_ANCHOR + W_PEER)) {
            rc |= fail(name, "anchor Round 2 membership/epoch mismatch");
        }
        for (size_t i = 0; !rc && i < N_ELEMS; ++i) {
            if (memcmp(&values[i], &r2_want[i], sizeof(float)) != 0) {
                rc |= fail(name, "anchor Round 2 weights mismatch");
                break;
            }
        }
    }

    if (d) {
        if (!rc) {
            if (tc_diloco_finalize(d) != TC_OK) rc |= fail(name, "finalize");
        } else {
            (void)tc_diloco_async_commit(d);
            (void)tc_diloco_finalize(d);
        }
    }
    if (theta) tc_buffer_free(ctx, theta);
    if (dist) tc_dist_finalize(dist);
    if (ctx) tc_shutdown(ctx);

    int st1 = 0;
    if (waitpid(peer1, &st1, 0) < 0 || !WIFEXITED(st1) || WEXITSTATUS(st1) != 0) {
        rc |= fail(name, "surviving peer 1 failed or disagreed across rounds");
    }
    close(ready_pipe[0]); close(r1_go[1]); close(r2_go[1]); close(r2_sent[0]);
    return rc ? 1 : 0;
}

int main(void) {
    const scenario scenarios[] = {
        /* The old contract, still enforced. */
        {"intolerant", 2, false, TC_DILOCO_COMPRESS_NONE, 0, 1, false},
        /* Three ranks, one preempted, dense deltas. */
        {"tolerated-dense", 3, true, TC_DILOCO_COMPRESS_NONE, 2, 0, false},
        /* Three ranks, one preempted, top-k sparse deltas: the mesh's own
         * compression path. */
        {"tolerated-topk", 3, true, TC_DILOCO_COMPRESS_TOPK_1PCT, 2, 0, false},
        /* Anchor alone, below the quorum floor. */
        {"below-quorum", 2, true, TC_DILOCO_COMPRESS_NONE, 1, 0, false},
        /* The other side of a split: a rank that is still running but has
         * lost the group. */
        {"membership-lost", 2, true, TC_DILOCO_COMPRESS_NONE, 0, 0, true},
    };
    const size_t scenario_count = sizeof(scenarios) / sizeof(scenarios[0]);

    int rc = 0;
    int skipped = 0;
    for (size_t i = 0; i < scenario_count; ++i) {
        /* Each scenario gets a process that has not initialized a device,
         * so it can fork its peers safely. */
        const pid_t child = fork();
        if (child < 0) return fail("driver", "fork scenario");
        if (child == 0) {
            alarm(90);
            _exit(scenario_run(&scenarios[i]));
        }
        int status = 0;
        if (waitpid(child, &status, 0) < 0 || !WIFEXITED(status)) {
            rc |= fail(scenarios[i].name, "scenario did not exit");
            continue;
        }
        const int scenario_rc = WEXITSTATUS(status);
        if (scenario_rc == SKIP_RC) {
            ++skipped;
        } else if (scenario_rc != 0) {
            rc = 1;
        } else {
            printf("diloco_dropout[%s]: OK\n", scenarios[i].name);
        }
    }

    /* Dedicated 3-rank late result-write failure + Round 2 survivor convergence. */
    {
        const pid_t child = fork();
        if (child < 0) return fail("driver", "fork late-write-drop");
        if (child == 0) {
            alarm(90);
            _exit(scenario_run_late_write_drop());
        }
        int status = 0;
        if (waitpid(child, &status, 0) < 0 || !WIFEXITED(status)) {
            rc |= fail("late-write-drop", "scenario did not exit");
        } else {
            const int scenario_rc = WEXITSTATUS(status);
            if (scenario_rc == SKIP_RC) {
                ++skipped;
            } else if (scenario_rc != 0) {
                rc = 1;
            } else {
                printf("diloco_dropout[late-write-drop]: OK\n");
            }
        }
    }

    if (!rc && skipped == (int)scenario_count + 1) {
        printf("diloco_dropout: SKIP\n");
        return SKIP_RC;
    }
    printf("diloco_dropout: %s\n", rc ? "FAIL" : "OK");
    return rc ? 1 : 0;
}

#endif
