// SwarmLLM patch (FUTURE_WORK #366 (5)): a layer's experts kept in system
// memory, the ones it uses lately copied into a fixed bank of slots on the card.
//
// Everything is decided ON the card, so a decoded step stays one CUDA graph
// with no host round trip (llama.cpp's first expert cache read the router's
// ids back each layer and could not be replayed; its in-graph mode, SGLang's
// Paged Experts, SeqMoE and Betelgeuse's `k_cache_plan` / `k_fetch` decide on
// the card, as here):
//
//   moe_bank_decide  one warp: marks the slots this step's experts already
//                    hold, then gives each missing expert the least recently
//                    used slot no pick of this step holds, and lists the copy.
//   moe_bank_fill    copies each listed expert from mapped host memory into
//                    its slot; its grid is fixed (one row per possible copy)
//                    and a row past the count the decide wrote returns at once.
//   moe_bank_gather  the same copy for a prompt: each expert the prompt picks,
//                    from wherever `where` says it is (a slot: card to card;
//                    host memory: over the bus), into a whole stack the prompt
//                    kernel reads — the bank itself is left as it is.
//
// The products read each expert's weights through `where[p * E + e]`, the
// address of expert e's projection p — its slot when it has one, its place in
// host memory otherwise. The table is valid at every moment: a missing expert
// with no slot to take (more distinct experts in a step than slots) is read in
// place over the bus, and nothing is ever skipped.
//
// State, all on the card at fixed addresses (made once at load):
//   slot_expert[K]   expert held by slot s, or -1
//   expert_slot[E]   slot holding expert e, or -1
//   stamp[K]         the step that last used slot s (0: never)
//   clock[1]         steps so far
//   where[3E]        address read for (projection, expert)
//   host[3E]         that expert's address in mapped host memory (constant)
//   slot_base[3]     each projection's bank; slot s of projection p is at
//                    slot_base[p] + s * bytes[p]
//   fetch[2 * n_ids] (expert, slot) pairs to copy this step, count in nfetch[0]
//   counts[5]        totals: picks found in a slot, copies, picks read in place;
//                    a prompt stack's experts taken from a slot, and from host
#include <cstdint>
#include <cuda_runtime.h>

namespace swarm_bank {

constexpr int WARP = 32;

__global__ void moe_bank_decide(
    const int32_t* __restrict__ ids, int n_ids, int n_experts, int n_slots,
    int32_t* slot_expert, int32_t* expert_slot, uint32_t* stamp, uint32_t* clock,
    unsigned long long* where, const unsigned long long* __restrict__ host,
    const unsigned long long* __restrict__ slot_base, const unsigned long long* __restrict__ bytes,
    int32_t* fetch, int32_t* nfetch, unsigned long long* counts) {
    const int lane = threadIdx.x;
    const uint32_t now = clock[0] + 1;
    // Every pick already in a slot: that slot is used this step.
    unsigned long long found = 0;
    for (int i = lane; i < n_ids; i += WARP) {
        const int e = ids[i];
        if (e < 0 || e >= n_experts) continue;
        const int s = expert_slot[e];
        if (s >= 0) {
            stamp[s] = now;
            found++;
        }
    }
    __syncwarp();
    // Each missing expert, in pick order, one at a time: the warp finds the
    // least recently used slot not used this step, lane 0 moves it.
    int n_fetch = 0;
    unsigned long long in_place = 0;
    for (int i = 0; i < n_ids; i++) {
        const int e = ids[i];
        if (e < 0 || e >= n_experts || expert_slot[e] >= 0) continue;
        uint32_t best = 0xffffffffu;
        int best_slot = -1;
        for (int s = lane; s < n_slots; s += WARP) {
            const uint32_t t = stamp[s];
            if (t < now && t < best) {
                best = t;
                best_slot = s;
            }
        }
        for (int off = WARP / 2; off > 0; off /= 2) {
            const uint32_t t = __shfl_down_sync(0xffffffffu, best, off);
            const int s = __shfl_down_sync(0xffffffffu, best_slot, off);
            if (s >= 0 && (best_slot < 0 || t < best || (t == best && s < best_slot))) {
                best = t;
                best_slot = s;
            }
        }
        best_slot = __shfl_sync(0xffffffffu, best_slot, 0);
        if (best_slot < 0) {
            // Every slot holds an expert this step uses: read this one in place.
            in_place++;
            continue;
        }
        if (lane == 0) {
            const int old = slot_expert[best_slot];
            if (old >= 0) {
                expert_slot[old] = -1;
                for (int p = 0; p < 3; p++) where[p * n_experts + old] = host[p * n_experts + old];
            }
            slot_expert[best_slot] = e;
            expert_slot[e] = best_slot;
            stamp[best_slot] = now;
            for (int p = 0; p < 3; p++)
                where[p * n_experts + e] = slot_base[p] + (unsigned long long)best_slot * bytes[p];
            fetch[2 * n_fetch] = e;
            fetch[2 * n_fetch + 1] = best_slot;
        }
        n_fetch++;
        __syncwarp();
    }
    for (int off = WARP / 2; off > 0; off /= 2) found += __shfl_down_sync(0xffffffffu, found, off);
    if (lane == 0) {
        nfetch[0] = n_fetch;
        clock[0] = now;
        counts[0] += found;
        counts[1] += n_fetch;
        counts[2] += in_place;
    }
}

// One copy per row of the grid; the row's blocks share its three projections.
__global__ void moe_bank_fill(
    const int32_t* __restrict__ fetch, const int32_t* __restrict__ nfetch, int n_experts,
    const unsigned long long* __restrict__ host, const unsigned long long* __restrict__ slot_base,
    const unsigned long long* __restrict__ bytes) {
    const int f = blockIdx.y;
    if (f >= nfetch[0]) return;
    const int e = fetch[2 * f];
    const int s = fetch[2 * f + 1];
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t first = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (int p = 0; p < 3; p++) {
        const size_t n = bytes[p];
        const char* src = (const char*)host[p * n_experts + e];
        char* dst = (char*)(slot_base[p] + (unsigned long long)s * n);
        if ((((uintptr_t)src | (uintptr_t)dst | n) & 15) == 0) {
            const uint4* s4 = (const uint4*)src;
            uint4* d4 = (uint4*)dst;
            const size_t n4 = n / 16;
            // Four reads in flight a thread: a read over the bus waits ~1 µs.
            size_t i = first;
            for (; i + 3 * stride < n4; i += 4 * stride) {
                const uint4 a = s4[i], b = s4[i + stride], c = s4[i + 2 * stride], d = s4[i + 3 * stride];
                d4[i] = a;
                d4[i + stride] = b;
                d4[i + 2 * stride] = c;
                d4[i + 3 * stride] = d;
            }
            for (; i < n4; i += stride) d4[i] = s4[i];
        } else {
            for (size_t i = first; i < n; i += stride) dst[i] = src[i];
        }
    }
}

// A prompt stack's experts, told apart before the copy: those a slot holds
// (`where` is not their host address) and those that cross the bus — the
// proof the gather read the slots (counts[3], counts[4]).
__global__ void moe_bank_tally(
    const int32_t* __restrict__ fetch, int n_used, int n_experts,
    const unsigned long long* __restrict__ where, const unsigned long long* __restrict__ host,
    unsigned long long* counts) {
    const int lane = threadIdx.x;
    unsigned long long from_slot = 0, from_host = 0;
    for (int i = lane; i < n_used; i += WARP) {
        const int e = fetch[2 * i];
        if (e < 0 || e >= n_experts) continue;
        if (where[e] != host[e]) {
            from_slot++;
        } else {
            from_host++;
        }
    }
    for (int off = WARP / 2; off > 0; off /= 2) {
        from_slot += __shfl_down_sync(0xffffffffu, from_slot, off);
        from_host += __shfl_down_sync(0xffffffffu, from_host, off);
    }
    if (lane == 0) {
        counts[3] += from_slot;
        counts[4] += from_host;
    }
}

}  // namespace swarm_bank

// The two launches for one layer's step, on `stream`: `ids` [n_ids] are the
// step's picks (every token's top-k), `state` the bank's buffers as listed above.
extern "C" void moe_bank_place(
    const int32_t* ids, int n_ids, int n_experts, int n_slots,
    int32_t* slot_expert, int32_t* expert_slot, uint32_t* stamp, uint32_t* clock,
    unsigned long long* where, const unsigned long long* host,
    const unsigned long long* slot_base, const unsigned long long* bytes,
    int32_t* fetch, int32_t* nfetch, unsigned long long* counts,
    int fill_blocks, cudaStream_t stream) {
    swarm_bank::moe_bank_decide<<<1, swarm_bank::WARP, 0, stream>>>(
        ids, n_ids, n_experts, n_slots, slot_expert, expert_slot, stamp, clock, where, host,
        slot_base, bytes, fetch, nfetch, counts);
    dim3 grid(fill_blocks, n_ids, 1);
    swarm_bank::moe_bank_fill<<<grid, 256, 0, stream>>>(fetch, nfetch, n_experts, host, slot_base,
                                                         bytes);
}

// A prompt's stack, on `stream`: `fetch` [2 * n_used] lists (expert, entry)
// pairs, `nfetch[0]` = n_used; expert e's projection p is copied from
// `where[p * E + e]` to `dst_base[p] + entry * bytes[p]` — `moe_bank_fill` with
// the `where` table for its source and the stack for its bank — after
// `moe_bank_tally` counts where they came from.
extern "C" void moe_bank_gather(
    const int32_t* fetch, const int32_t* nfetch, int n_used, int n_experts,
    const unsigned long long* where, const unsigned long long* host,
    const unsigned long long* dst_base, const unsigned long long* bytes,
    unsigned long long* counts, int fill_blocks, cudaStream_t stream) {
    if (n_used <= 0) return;
    swarm_bank::moe_bank_tally<<<1, swarm_bank::WARP, 0, stream>>>(fetch, n_used, n_experts, where,
                                                                    host, counts);
    dim3 grid(fill_blocks, n_used, 1);
    swarm_bank::moe_bank_fill<<<grid, 256, 0, stream>>>(fetch, nfetch, n_experts, where, dst_base,
                                                         bytes);
}
