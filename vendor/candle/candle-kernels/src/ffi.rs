use core::ffi::c_void;
#[allow(dead_code)]
extern "C" {
    // for unquntized models
    pub fn moe_gemm_wmma(
        input: *const c_void,         // device pointer [size_m, size_k]
        weights: *const c_void,       // device pointer [num_experts, size_n, size_k]
        sorted_token_ids: *const i32, // device pointer [size_m]
        expert_ids: *const i32,       // host array [size_m] (expert id per sorted token)
        topk_weights: *const f32,
        output: *mut c_void,      // device pointer [size_m, size_n]
        expert_counts: *mut i32,  // pre-allocated buffer [num_experts]
        expert_offsets: *mut i32, // pre-allocated buffer [num_experts + 1]
        num_experts: i32,
        topk: i32,
        size_m: i32,
        size_n: i32,
        size_k: i32,
        dtype: i32, // 0=float16, 1=bf16 (for input/output)
        is_prefill: bool,
        stream: i64,
    );

    pub fn moe_gemm_gguf(
        input: *const f32,      // input [size_m, size_k]
        weights: *const c_void, // weights [num_experts, size_n, size_k]
        sorted_token_ids: *const i32,
        expert_ids: *const i32,
        topk_weights: *const f32, // device ptr or nullptr
        output: *mut c_void,      // float output [size_m, size_n]
        num_experts: i32,
        topk: i32,
        size_m: i32,
        size_n: i32,
        size_k: i32,
        gguf_dtype: i32,
        stream: i64,
    );

    // SwarmLLM patch (#366 (5)): `moe_gemm_gguf` reading expert `e` at
    // `expert_where[e]` (device-readable addresses, an expert bank's `where`
    // row), or — null — at `weights + e * stride`. `moe_gemm_gguf` keeps
    // candle-nn's signature. A null `sorted_token_ids` reads pair `m` as
    // row `m` (pairs in pick order, unsorted).
    pub fn moe_gemm_gguf_where(
        input: *const f32,      // input [size_m, size_k]
        weights: *const c_void, // weights [num_experts, size_n, size_k]
        expert_where: *const u64,
        sorted_token_ids: *const i32,
        expert_ids: *const i32,
        topk_weights: *const f32, // device ptr or nullptr
        output: *mut c_void,      // float output [size_m, size_n]
        num_experts: i32,
        topk: i32,
        size_m: i32,
        size_n: i32,
        size_k: i32,
        gguf_dtype: i32, // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5, and (SwarmLLM patch) Q4_0: 15, Q4_1: 16, Q5_0: 17, Q5_1: 18  (for weights)
        stream: i64,
    );

    pub fn moe_gemm_gguf_prefill(
        input: *const c_void, // input [size_m, size_k]
        weights: *const u8,   // weights [num_experts, size_n, size_k]
        sorted_token_ids: *const i32,
        expert_ids: *const i32,   //must be host ptr
        topk_weights: *const f32, // device ptr or nullptr
        output: *mut c_void,      // float output [size_m, size_n]
        num_experts: i32,
        topk: i32,
        size_m: i32,
        size_n: i32,
        size_k: i32,
        input_dtype: i32, // 0=f16, 1=bf16 (for inputs)
        gguf_dtype: i32,  //Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5, and (SwarmLLM patch) Q4_0: 15, Q4_1: 16, Q5_0: 17, Q5_1: 18  (for weights)
        stream: i64,
    );

    // SwarmLLM patch: a card layer's routing helpers (`src/moe/moe_route.cu`):
    // each row's k highest scores' indices, highest first (n <= 512), and the
    // sum over a token's k picks as candle's `fast_sum` adds them (k <= 16).
    // SwarmLLM patch: a decode step's gate and up products and their SiLU
    // product in one launch (`moe_gguf.cu`, `moe_gemm_gguf_silu_kernel`):
    // output [size_m, size_n] = silu(gate) * up, pair r's input row r / topk.
    pub fn moe_gemm_gguf_silu_where(
        input: *const f32,
        gate_weights: *const c_void,
        gate_where: *const u64,
        up_weights: *const c_void,
        up_where: *const u64,
        expert_ids: *const i32,
        output: *mut f32,
        gate_bias: *const f32,
        up_bias: *const f32,
        oai_limit: f32,
        num_experts: i32,
        topk: i32,
        size_m: i32,
        size_n: i32,
        size_k: i32,
        gguf_dtype: i32,
        stream: i64,
    );
    // SwarmLLM patch: a decode step's down product and the sum over each
    // token's picks in one launch (`moe_gguf.cu`, `moe_gemm_gguf_sum_kernel`):
    // output [tokens, size_n], topk <= 16.
    pub fn moe_gemm_gguf_sum_where(
        input: *const f32,
        weights: *const c_void,
        expert_where: *const u64,
        expert_ids: *const i32,
        topk_weights: *const f32,
        output: *mut f32,
        bias: *const f32,
        num_experts: i32,
        topk: i32,
        tokens: i32,
        size_n: i32,
        size_k: i32,
        gguf_dtype: i32,
        add: i32,
        stream: i64,
    );
    pub fn moe_topk_rows(
        scores: *const f32,
        ids: *mut u32,
        weights: *mut f32,
        rows: i32,
        n: i32,
        k: i32,
        stream: i64,
    );
    pub fn moe_sum_picks(
        x: *const f32,
        weights: *const f32,
        out: *mut f32,
        tokens: i32,
        k: i32,
        hidden: i32,
        stream: i64,
    );

    // SwarmLLM patch (FUTURE_WORK #366 (5)): one layer's step through its
    // expert bank — the decide and the fill of `src/moe/moe_bank.cu`, which
    // names every buffer. `stream` is the caller's `CUstream`.
    pub fn moe_bank_place(
        ids: *const i32,
        n_ids: i32,
        n_experts: i32,
        n_slots: i32,
        slot_expert: *mut i32,
        expert_slot: *mut i32,
        stamp: *mut u32,
        clock: *mut u32,
        where_: *mut u64,
        host: *const u64,
        slot_base: *const u64,
        bytes: *const u64,
        coming: *const u32,
        fetch: *mut i32,
        nfetch: *mut i32,
        counts: *mut u64,
        from: *const u64,
        fill_blocks: i32,
        stream: i64,
    );

    // SwarmLLM patch: the same step with its missing experts asked of the
    // processor and their copies made beside it (`moe_bank.cu`).
    pub fn moe_bank_queue_bytes() -> u64;
    pub fn moe_bank_ask_step(
        ids: *const i32,
        weights: *const f32,
        rows: *const f32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        bank: i32,
        n_experts: i32,
        n_slots: i32,
        slot_expert: *mut i32,
        expert_slot: *mut i32,
        stamp: *mut u32,
        clock: *mut u32,
        where_: *mut u64,
        host: *const u64,
        slot_base: *const u64,
        bytes: *const u64,
        coming: *mut u32,
        queue: *mut c_void,
        card_ids: *mut i32,
        late_ids: *mut i32,
        n_asked: *mut i32,
        counts: *mut u64,
        asked: *mut c_void,
        most_ids: i32,
        number: *mut u32,
        queued: *mut u32,
        most_queued: i32,
        stream: i64,
    );
    pub fn moe_bank_answer_step(
        sums: *mut f32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        clock: *const u32,
        n_asked: *const i32,
        ids: *const i32,
        card_ids: *const i32,
        late_ids: *mut i32,
        queue: *mut c_void,
        counts: *mut u64,
        answered: *const u32,
        answer_rows: *const f32,
        lates: *mut u32,
        patience: i64,
        patience_each: i64,
        hold: i32,
        stream: i64,
    );
    pub fn moe_bank_fill_beside(
        queue: *mut c_void,
        banks: *const c_void,
        blocks: i32,
        stream: i64,
    );

    // SwarmLLM patch (#366 (5)): a prompt's stack of the experts it picks,
    // each copied from where a layer's expert bank says it is (`moe_bank.cu`).
    pub fn moe_bank_gather(
        fetch: *const i32,
        nfetch: *const i32,
        n_used: i32,
        n_experts: i32,
        where_: *const u64,
        host: *const u64,
        dst_base: *const u64,
        bytes: *const u64,
        counts: *mut u64,
        fill_blocks: i32,
        stream: i64,
    );
}

// SwarmLLM patch: llama.cpp's int8 tensor-core quantized matmul, built from
// `src/ggml_mmq` (see `swarm_mmq.cuh` there). `ggml_type` is the GGUF type id;
// `stream` the caller's `CUstream`. Every status is `swarm_mmq_status`: 0 ok,
// 1 unsupported, 2 fixup buffer too small, 3 CUDA error, 4 no tile fits,
// 5 the stream is capturing a graph (`swarm_mmq_experts_matmul` only).
#[allow(dead_code)]
extern "C" {
    /// 1 where the kernel runs on the current device (int8 tensor cores and
    /// 48 KiB of shared memory a block).
    pub fn swarm_mmq_available() -> i32;

    /// The activation scale layout a weight type reads (0/1/2), -1 if the
    /// type is not covered. Equal layouts can share a quantized activation.
    pub fn swarm_mmq_q8_1_layout(ggml_type: i32) -> i32;

    /// Bytes of a quantized activation of `ncols_y` rows of `ncols_x` values.
    pub fn swarm_mmq_q8_1_bytes(ncols_x: i64, ncols_y: i64) -> usize;

    pub fn swarm_mmq_quantize(
        y: *const f32,
        vy: *mut c_void,
        ggml_type: i32,
        ncols_x: i64,
        ncols_y: i64,
        stride_y: i64,
        stream: i64,
    ) -> i32;

    /// `dst[ncols_y][nrows_x] = vy · xᵀ`. `launch == 0` only sets `need` (the
    /// floats of fixup buffer the launch will want) and raises the chosen
    /// kernel's shared-memory limit if it never was; nothing is enqueued.
    pub fn swarm_mmq_matmul(
        ggml_type: i32,
        x: *const c_void,
        vy: *const c_void,
        dst: *mut f32,
        fixup: *mut f32,
        fixup_floats: usize,
        need: *mut usize,
        ncols_x: i64,
        nrows_x: i64,
        ncols_y: i64,
        launch: i32,
        stream: i64,
    ) -> i32;

    /// Qwen 3.5's gated delta rule over a prompt's rows, sixteen at a time
    /// (`src/ggml_mmq/gdn_entry.cu`): strides in floats, 1 or 5 (nothing
    /// launched) where the row-by-row kernel is to take the step.
    pub fn swarm_gdn_chunks(
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        state: *const f32,
        dst: *mut f32,
        state_out: *mut f32,
        value_heads: i64,
        key_heads: i64,
        n_tokens: i64,
        n_seqs: i64,
        sq_head: i64,
        sq_token: i64,
        sq_seq: i64,
        sv_head: i64,
        sv_token: i64,
        sv_seq: i64,
        sg_head: i64,
        sg_token: i64,
        sg_seq: i64,
        scale: f32,
        stream: i64,
    ) -> i32;

    /// Raises, on the current device, the shared-memory limit of the kernel a
    /// product of at most 8 rows against a weight of `ggml_type` picks, so
    /// such a product may then be captured into a CUDA graph. 0 = done.
    pub fn swarm_mmq_prepare_few_rows(ggml_type: i32) -> i32;

    /// The 32-bit entries [`swarm_mmq_expert_ids`] writes for `n_pairs` pairs
    /// over `n_experts` experts.
    pub fn swarm_mmq_expert_ids_len(n_pairs: i64, n_experts: i64) -> usize;

    /// From the picks as the router made them (`ids[r]` is pair r's expert,
    /// pair r token r / `topk`'s pick r % `topk`), grouped by expert into
    /// `out`: the input row each reads (pair / `topk`), the output row each
    /// writes (the pair, then 128 zeros) and each expert's first pair
    /// (`n_experts + 1` bounds) — llama.cpp's `mm_ids_helper` outputs, each
    /// expert's pairs in pair order.
    pub fn swarm_mmq_expert_ids(
        ids: *const u32,
        n_pairs: i64,
        topk: i64,
        n_experts: i64,
        out: *mut i32,
        stream: i64,
    ) -> i32;

    /// Row `ids[i]` of `y` as row i of `vy` for `nrows` rows, quantized in the
    /// layout a weight of `ggml_type` reads.
    pub fn swarm_mmq_quantize_rows(
        y: *const f32,
        ids: *const i32,
        vy: *mut c_void,
        ggml_type: i32,
        ncols_x: i64,
        nrows: i64,
        stride_y: i64,
        stream: i64,
    ) -> i32;

    /// Each of `n_pairs` quantized rows through its expert's weight (expert e
    /// at `e × nrows_x` rows of `x`), into row `ids_dst[i]` of `dst`.
    /// `launch`/`need` as [`swarm_mmq_matmul`]; refused (5) inside a capture.
    pub fn swarm_mmq_experts_matmul(
        ggml_type: i32,
        x: *const c_void,
        vy: *const c_void,
        ids_dst: *const i32,
        expert_bounds: *const i32,
        dst: *mut f32,
        fixup: *mut f32,
        fixup_floats: usize,
        need: *mut usize,
        ncols_x: i64,
        nrows_x: i64,
        n_experts: i64,
        n_pairs: i64,
        ncols_max: i64,
        launch: i32,
        stream: i64,
    ) -> i32;
}
