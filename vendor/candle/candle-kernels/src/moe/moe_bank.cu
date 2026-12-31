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
// A miss need not hold the step up (2026-12-31). The copy of one expert is 0.27 ms
// on a 6 GB/s link, 42 of them a word of a 30B-A3B on an 8 GB card: 11 of its
// 24 ms, all on the path of the step. Where the processor answers:
//
//   moe_bank_ask     one block, in place of the decide: gives a missing expert
//                    its slot, QUEUES the copy, and writes the step's rows, the
//                    missing picks and their weights to mapped host memory
//                    under a number of its own. The products run the picks the
//                    card holds (`card_ids`, the asked ones -1: skipped).
//   (the processor)  a thread that watches the numbers multiplies those picks'
//                    experts, which lie in its own memory, and writes back one
//                    summed row a token under the same number.
//   moe_bank_answer  one block, after the products: waits for that number, for
//                    a bounded time, and adds the rows. Late: it lists the asked
//                    picks in `late_ids`, and a second pass of the products reads
//                    them in place over the bus. A step is never wrong, and never
//                    waits for a processor that is busy elsewhere for long.
//   moe_bank_fill_queued  on a stream of its OWN, launched by the host whenever
//                    copies are queued: takes them piece by piece until none is
//                    left. A slot is read once `coming[s]` is 0.
//
// The fill beside the step has few threads on purpose: the answers cross the
// same link, behind every read already queued. 42 copies a step beside 48
// answered layers (RTX 3070 Laptop, WSL2): 2 blocks copy at 5.8 GB/s and leave
// the step as it is (6.77 ms against 6.78), 8 at 6.9 GB/s and 9.1 ms, 32 (the
// fill inside the step) 13.0 ms.
//
// Prior art: Ostinato (arXiv 2611.11533) and unslothai/llama.cpp #677 answer a
// miss the same way (a publishing kernel, a host thread, a kernel that waits);
// both copy inside the step. The rows and the numbers are written as NCCL's
// and NVIDIA's own message passing is: the data, `__threadfence_system`, then
// the number ("aligned loads and stores ... on mapped memory are atomic", CUDA
// C++ memory model). Neither side may rely on the other running, so every wait
// here is bounded and every queue may be left for the next launch.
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
//   coming[K]        pieces of slot s's copy still to come (0: it has arrived)
//   counts[7]        totals: picks found in a slot, copies, picks read in place;
//                    a prompt stack's experts taken from a slot, and from host;
//                    picks the processor was asked, and layers it was late for
// and, one for all of a model's banks, `Queue` and the table of its banks.
#include <cstdint>
#include <cuda_runtime.h>

namespace swarm_bank {

constexpr int WARP = 32;

__global__ void moe_bank_decide(
    const int32_t* __restrict__ ids, int n_ids, int n_experts, int n_slots,
    int32_t* slot_expert, int32_t* expert_slot, uint32_t* stamp, uint32_t* clock,
    unsigned long long* where, const unsigned long long* __restrict__ host,
    const unsigned long long* __restrict__ slot_base, const unsigned long long* __restrict__ bytes,
    const volatile uint32_t* coming, int32_t* fetch, int32_t* nfetch, unsigned long long* counts) {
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
            // Copied beside an earlier step (`moe_bank_ask`): read there once whole.
            if (coming[s] == 0)
                for (int p = 0; p < 3; p++)
                    where[p * n_experts + e] = slot_base[p] + (unsigned long long)s * bytes[p];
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
            if (t < now && t < best && coming[s] == 0) {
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

// Copies waiting to be made beside the steps of all of a model's banks: entry i
// is `ring[i % RING]` = (bank, expert, slot). The asks write an entry, then move
// `tail`; the fill takes the next piece by moving `head` (entry << 32 | piece).
constexpr uint32_t RING = 4096;
constexpr uint32_t PIECE = 16 * 1024;
struct Queue {
    unsigned long long head;
    uint32_t tail;
    uint32_t hold;  // asks still to be answered by reading in place, after a late one
    uint4 ring[RING];
};

// What the fill needs of a bank.
struct Bank {
    const unsigned long long* host;
    const unsigned long long* slot_base;
    const unsigned long long* bytes;
    uint32_t* coming;
    int n_experts;
    int pad;
};

__host__ __device__ inline uint32_t pieces_of(const unsigned long long* bytes) {
    uint32_t n = 0;
    for (int p = 0; p < 3; p++) n += (uint32_t)((bytes[p] + PIECE - 1) / PIECE);
    return n;
}

// An ask, in mapped host memory: written here, read by the processor.
struct Asked {
    int32_t tokens;
    int32_t topk;
    int32_t n_asked;
    int32_t pad;
    // then ids [tokens * topk] (-1: not asked), weights, rows [tokens, hidden]
};

__global__ void moe_bank_ask(
    const int32_t* __restrict__ ids, const float* __restrict__ weights, const float* __restrict__ rows,
    int tokens, int topk, int hidden, int bank, int n_experts, int n_slots,
    int32_t* slot_expert, int32_t* expert_slot, uint32_t* stamp, uint32_t* clock,
    unsigned long long* where, const unsigned long long* __restrict__ host,
    const unsigned long long* __restrict__ slot_base, const unsigned long long* __restrict__ bytes,
    volatile uint32_t* coming, Queue* queue, int32_t* __restrict__ card_ids,
    int32_t* __restrict__ late_ids, int32_t* n_asked, unsigned long long* counts,
    Asked* asked, int32_t* asked_ids, float* asked_weights, float* asked_rows,
    volatile uint32_t* number, volatile uint32_t* queued, uint32_t most_queued) {
    const int lane = threadIdx.x;
    const int n_ids = tokens * topk;
    __shared__ int missing;
    if (lane < WARP) {
        const uint32_t now = clock[0] + 1;
        unsigned long long found = 0;
        // A pick whose slot is whole: the card's. The rest is marked missing.
        for (int i = lane; i < n_ids; i += WARP) {
            const int e = ids[i];
            card_ids[i] = -1;
            late_ids[i] = -1;
            if (e < 0 || e >= n_experts) continue;
            const int s = expert_slot[e];
            if (s < 0) continue;
            stamp[s] = now;
            if (coming[s] != 0) continue;
            for (int p = 0; p < 3; p++)
                where[p * n_experts + e] = slot_base[p] + (unsigned long long)s * bytes[p];
            card_ids[i] = e;
            found++;
        }
        __syncwarp();
        const uint32_t pieces = pieces_of(bytes);
        uint32_t tail = queue->tail;
        // The fill moves `head` meanwhile: one lane's reading, for every lane.
        const uint32_t taken = __shfl_sync(
            0xffffffffu, (uint32_t)(((volatile unsigned long long&)queue->head) >> 32), 0);
        int n_fetch = 0, n_missing = 0;
        for (int i = 0; i < n_ids; i++) {
            const int e = ids[i];
            if (e < 0 || e >= n_experts || card_ids[i] >= 0) continue;
            n_missing++;
            if (expert_slot[e] >= 0) continue;          // its copy is under way
            // A copy that would wait behind too many takes a slot from an expert
            // in use for one that does not come in time: this miss earns none.
            if (tail - taken >= most_queued) continue;
            uint32_t best = 0xffffffffu;
            int best_slot = -1;
            for (int s = lane; s < n_slots; s += WARP) {
                const uint32_t t = stamp[s];
                if (t < now && t < best && coming[s] == 0) {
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
            if (best_slot < 0) continue;  // every slot is this step's, or being filled
            if (lane == 0) {
                const int old = slot_expert[best_slot];
                if (old >= 0) {
                    expert_slot[old] = -1;
                    for (int p = 0; p < 3; p++) where[p * n_experts + old] = host[p * n_experts + old];
                }
                slot_expert[best_slot] = e;
                expert_slot[e] = best_slot;
                stamp[best_slot] = now;
                coming[best_slot] = pieces;
                queue->ring[tail % RING] = make_uint4(bank, e, best_slot, 0);
                __threadfence();
                ((volatile uint32_t&)queue->tail) = tail + 1;
            }
            tail++;
            n_fetch++;
            __syncwarp();
        }
        for (int off = WARP / 2; off > 0; off /= 2) found += __shfl_down_sync(0xffffffffu, found, off);
        // The processor was late a moment ago: these are read in place, unasked.
        const bool held = queue->hold > 0;
        __syncwarp();
        for (int i = lane; i < n_ids; i += WARP) {
            const int e = ids[i];
            const bool miss = e >= 0 && e < n_experts && card_ids[i] < 0;
            if (held) {
                if (miss) late_ids[i] = e;
            } else if (n_missing > 0) {
                asked_ids[i] = miss ? e : -1;
                asked_weights[i] = weights[i];
            }
        }
        __syncwarp();
        if (lane == 0) {
            // The host launches the fill for these, whether or not anybody is asked.
            if (n_fetch > 0) {
                __threadfence_system();
                *queued = tail;
                __threadfence_system();
            }
            if (held) queue->hold--;
            missing = held ? 0 : n_missing;
            n_asked[0] = missing;
            clock[0] = now;
            counts[0] += found;
            counts[1] += n_fetch;
            counts[held ? 2 : 5] += n_missing;
            if (missing > 0) {
                asked->tokens = tokens;
                asked->topk = topk;
                asked->n_asked = missing;
            }
        }
    }
    __syncthreads();
    if (missing == 0) return;
    for (int i = lane; i < tokens * hidden; i += blockDim.x) asked_rows[i] = rows[i];
    __threadfence_system();
    __syncthreads();
    if (lane == 0) {
        *number = clock[0];
        __threadfence_system();
    }
}

__global__ void moe_bank_answer(
    float* __restrict__ sums, int tokens, int topk, int hidden, const uint32_t* clock,
    const int32_t* n_asked, const int32_t* __restrict__ ids, const int32_t* __restrict__ card_ids,
    int32_t* __restrict__ late_ids, Queue* queue, unsigned long long* counts,
    const volatile uint32_t* answered, const float* __restrict__ answer_rows,
    volatile uint32_t* lates, long long patience, long long patience_each, int hold) {
    const int lane = threadIdx.x;
    if (n_asked[0] == 0) return;
    __shared__ int there;
    if (lane == 0) {
        const uint32_t want = clock[0];
        const long long most = patience + patience_each * n_asked[0], began = clock64();
        there = 1;
        while (*answered != want) {
            if (clock64() - began > most) {
                there = 0;
                break;
            }
        }
        __threadfence_system();
        if (!there) {
            queue->hold = hold;
            counts[2] += n_asked[0];
            counts[6] += 1;
            *lates = *lates + 1;
            __threadfence_system();
        }
    }
    __syncthreads();
    if (there) {
        for (int i = lane; i < tokens * hidden; i += blockDim.x) sums[i] += answer_rows[i];
    } else {
        for (int i = lane; i < tokens * topk; i += blockDim.x)
            late_ids[i] = card_ids[i] < 0 ? ids[i] : -1;
    }
}

__global__ void moe_bank_fill_queued(Queue* queue, const Bank* __restrict__ banks) {
    __shared__ uint4 job;
    __shared__ uint32_t piece;
    __shared__ int more;
    const int lane = threadIdx.x;
    for (;;) {
        if (lane == 0) {
            more = 0;
            unsigned long long at = *(volatile unsigned long long*)&queue->head;
            while ((uint32_t)(at >> 32) != *(volatile uint32_t*)&queue->tail) {
                __threadfence();
                const uint32_t entry = (uint32_t)(at >> 32);
                piece = (uint32_t)at;
                // Read before the piece is taken: an entry is written over only once all of it has been.
                job = queue->ring[entry % RING];
                const uint32_t all = pieces_of(banks[job.x].bytes);
                const unsigned long long next =
                    piece + 1 == all ? (unsigned long long)(entry + 1) << 32 : at + 1;
                const unsigned long long was = atomicCAS(&queue->head, at, next);
                if (was == at) {
                    more = 1;
                    break;
                }
                at = was;
            }
        }
        __syncthreads();
        if (!more) return;
        const Bank& b = banks[job.x];
        uint32_t left = piece;
        int p = 0;
        for (; p < 2; p++) {
            const uint32_t n = (uint32_t)((b.bytes[p] + PIECE - 1) / PIECE);
            if (left < n) break;
            left -= n;
        }
        const size_t first = (size_t)left * PIECE;
        const size_t len = b.bytes[p] - first < PIECE ? b.bytes[p] - first : PIECE;
        const char* src = (const char*)b.host[p * b.n_experts + job.y] + first;
        char* dst = (char*)(b.slot_base[p] + (unsigned long long)job.z * b.bytes[p]) + first;
        if ((((uintptr_t)src | (uintptr_t)dst | len) & 15) == 0) {
            for (size_t i = lane; i < len / 16; i += blockDim.x) ((uint4*)dst)[i] = ((const uint4*)src)[i];
        } else {
            for (size_t i = lane; i < len; i += blockDim.x) dst[i] = src[i];
        }
        __threadfence();
        __syncthreads();
        if (lane == 0) atomicSub(b.coming + job.z, 1u);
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
// `from` [3E] lists where the copies are read: `host`, or, for the experts a
// prompt leaves in the slots, the stack it has just read them from on the card.
extern "C" void moe_bank_place(
    const int32_t* ids, int n_ids, int n_experts, int n_slots,
    int32_t* slot_expert, int32_t* expert_slot, uint32_t* stamp, uint32_t* clock,
    unsigned long long* where, const unsigned long long* host,
    const unsigned long long* slot_base, const unsigned long long* bytes, const uint32_t* coming,
    int32_t* fetch, int32_t* nfetch, unsigned long long* counts,
    const unsigned long long* from, int fill_blocks, cudaStream_t stream) {
    swarm_bank::moe_bank_decide<<<1, swarm_bank::WARP, 0, stream>>>(
        ids, n_ids, n_experts, n_slots, slot_expert, expert_slot, stamp, clock, where, host,
        slot_base, bytes, coming, fetch, nfetch, counts);
    dim3 grid(fill_blocks, n_ids, 1);
    swarm_bank::moe_bank_fill<<<grid, 256, 0, stream>>>(fetch, nfetch, n_experts, from, slot_base,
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

// The size of a model's queue of copies, zeroed when it is made.
extern "C" unsigned long long moe_bank_queue_bytes() { return sizeof(swarm_bank::Queue); }

// One layer's step with its missing experts asked of the processor: before the
// products (`moe_bank_ask`), on the step's `stream`. `asked` is the bank's block
// of mapped memory, its ids, weights and rows laid out behind the header for
// `most_ids` picks; `number` the word the processor watches, `queued` the one the
// host's launches of the copies follow (the queue's tail). `most_queued`: copies
// that may wait at once, all of a model's banks together.
extern "C" void moe_bank_ask_step(
    const int32_t* ids, const float* weights, const float* rows, int tokens, int topk, int hidden,
    int bank, int n_experts, int n_slots, int32_t* slot_expert, int32_t* expert_slot,
    uint32_t* stamp, uint32_t* clock, unsigned long long* where, const unsigned long long* host,
    const unsigned long long* slot_base, const unsigned long long* bytes, uint32_t* coming,
    void* queue, int32_t* card_ids, int32_t* late_ids, int32_t* n_asked,
    unsigned long long* counts, void* asked, int most_ids, uint32_t* number, uint32_t* queued,
    int most_queued, cudaStream_t stream) {
    int32_t* asked_ids = (int32_t*)((swarm_bank::Asked*)asked + 1);
    float* asked_weights = (float*)(asked_ids + most_ids);
    float* asked_rows = asked_weights + most_ids;
    swarm_bank::moe_bank_ask<<<1, 256, 0, stream>>>(
        ids, weights, rows, tokens, topk, hidden, bank, n_experts, n_slots, slot_expert,
        expert_slot, stamp, clock, where, host, slot_base, bytes, coming,
        (swarm_bank::Queue*)queue, card_ids, late_ids, n_asked, counts,
        (swarm_bank::Asked*)asked, asked_ids, asked_weights, asked_rows, number, queued,
        most_queued < 1 ? 1u : min((uint32_t)most_queued, swarm_bank::RING - 8));
}

// ... and after them: the processor's rows added to `sums` [tokens, hidden].
extern "C" void moe_bank_answer_step(
    float* sums, int tokens, int topk, int hidden, const uint32_t* clock, const int32_t* n_asked,
    const int32_t* ids, const int32_t* card_ids, int32_t* late_ids, void* queue,
    unsigned long long* counts, const uint32_t* answered, const float* answer_rows,
    uint32_t* lates, long long patience, long long patience_each, int hold, cudaStream_t stream) {
    swarm_bank::moe_bank_answer<<<1, 256, 0, stream>>>(
        sums, tokens, topk, hidden, clock, n_asked, ids, card_ids, late_ids,
        (swarm_bank::Queue*)queue, counts, answered, answer_rows, lates, patience, patience_each,
        hold);
}

// The copies queued, on a stream of their own.
extern "C" void moe_bank_fill_beside(void* queue, const void* banks, int blocks, cudaStream_t stream) {
    swarm_bank::moe_bank_fill_queued<<<blocks, 256, 0, stream>>>(
        (swarm_bank::Queue*)queue, (const swarm_bank::Bank*)banks);
}
