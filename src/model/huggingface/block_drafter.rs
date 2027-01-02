//! A block drafter (#428) fetched for a model this node can run from its first
//! layer to its output head — the only place one is attached
//! (`SplitModel::attach_block_drafter`: a whole model, or a split's first
//! segment beside the head's part). Without it every split of Qwen 3.5/3.6
//! decoded one token a round trip (#427); with it the 9B split across 130 ms
//! wrote code 1.6-1.8x and a story 1.10-1.15x faster (#428 stage 3).
//!
//! Prior art: no runtime pairs a drafter with its model on its own —
//! llama.cpp takes `-md`, LM Studio has the user pick one of the same
//! vocabulary, SGLang `--speculative-draft-model-path` (searched 2026-11-08).
//! So the pairing is ours, and it is a PIN, never a search: each entry names
//! its target by the header's `general.name` and width, or for a fine-tune by
//! the shape it kept ([`of_the_same_shape`]), and the file by its repository,
//! size and SHA-256 as HuggingFace lists them — a byte that differs is refused
//! (Ollama's `verifyBlob`, #422's rule). A wrong pairing costs nothing past the
//! download: the loader refuses a drafter of another width, one that reads a
//! layer the model has not, or whose mask is past the token table, and a
//! drafter that guesses badly is set aside by what it writes (`arch-scheduling.md` § "Speculation that does not
//! pay").

use crate::daemon::state::SharedState;
use crate::types::ModelId;

/// A drafter this build fetches for one target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PinnedDrafter {
    /// The target's `general.name`, compared [`folded`] — every upload of the
    /// model writes it, a fine-tune writes its own.
    pub target_name: &'static str,
    /// The target's `general.architecture`.
    pub target_architecture: &'static str,
    /// The target's `embedding_length` — the drafter's own, by construction.
    pub target_width: usize,
    /// The target's layers, a next-token block left out, and its
    /// `rope.freq_base`: with the two above, what a fine-tune of it keeps
    /// ([`of_the_same_shape`]).
    pub target_blocks: usize,
    pub target_rope: u32,
    pub repo: &'static str,
    pub file: &'static str,
    pub size_bytes: u64,
    /// HuggingFace's listed SHA-256, hex.
    pub sha256: &'static str,
}

/// The most a drafter may be: a user holds small things (the split drafter's
/// `MOST_DRAFTER_BYTES_TO_FETCH`, 2 GiB).
pub(crate) const MOST_DRAFTER_BYTES: u64 = 2 << 30;

// Pinned for more than one seat: beside a first segment or a whole model ([`PINNED`]), and beside a model's end ([`AT_THE_END`]).
const QWEN36_35B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3.6 35B A3B",
    target_architecture: "qwen35moe",
    target_width: 2048,
    target_blocks: 40,
    target_rope: 10_000_000,
    repo: "Anbeeld/Qwen3.6-35B-A3B-DFlash-GGUF",
    file: "qwen36-35b-a3b-dflash-Q8_0.gguf",
    size_bytes: 421_060_320,
    sha256: "b9749d1793b8c90706168ec6b7cfedee74d3c76e67c4c61cf477e08ea478761c",
};

const QWEN36_27B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3.6 27B",
    target_architecture: "qwen35",
    target_width: 5120,
    target_blocks: 64,
    target_rope: 10_000_000,
    repo: "Anbeeld/Qwen3.6-27B-DFlash-GGUF",
    file: "Qwen3.6-27B-DFlash-Q8_0.gguf",
    size_bytes: 1_849_481_312,
    sha256: "1a13e32db05bac10ce6d060370f5c5006178f19c60955ab619c669bfb67c760d",
};

const QWEN38_27B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3.8 27B",
    target_architecture: "qwen35",
    target_width: 5120,
    target_blocks: 64,
    target_rope: 10_000_000,
    repo: "z-lab/Qwen3.8-27B-DFlash2-GGUF",
    file: "Qwen3.8-27B-DFlash2-Q4_K_M.gguf",
    size_bytes: 1_143_006_816,
    sha256: "1a25c56858e1ebe93f2718ac1d49d1151f9323325c1bbfd6209370f4db131ebd",
};

/// Of 4 bits since 2027-01-02: beside the 9B on an 8 GB card, where its Q8_0 (1.4 GB) did not
/// fit, replies are twice as fast. `oneiron-dev`'s DFlash 2 (867 MB) kept 2.84 guesses a round
/// against 2.73 and its draft took 8.6 ms against 7.7: level, for 100 MB more of the card.
const QWEN35_9B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3.5 9B",
    target_architecture: "qwen35",
    target_width: 4096,
    target_blocks: 32,
    target_rope: 10_000_000,
    repo: "Anbeeld/Qwen3.5-9B-DFlash-GGUF",
    file: "qwen35-9b-dflash-Q4_K_M.gguf",
    size_bytes: 765_959_872,
    sha256: "56bf9df07d6f8b140c818d387d4758530bee1ba18f10d54982dba602471035e7",
};

/// Of 4 bits since 2027-01-02, as the 9B's: as quick as its 8 bits on a card and on a processor,
/// and as a DFlash 2 for the same model, in 380 MB less of a card.
const QWEN35_4B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3.5 4B",
    target_architecture: "qwen35",
    target_width: 2560,
    target_blocks: 32,
    target_rope: 10_000_000,
    repo: "Anbeeld/Qwen3.5-4B-DFlash-GGUF",
    file: "qwen35-4b-dflash-Q4_K_M.gguf",
    size_bytes: 381_456_064,
    sha256: "83586a63eab58b4ef9dd1d72de667738fcedb289e97d98d01d8df66f23df610f",
};

const QWEN35_35B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3.5 35B A3B",
    target_architecture: "qwen35moe",
    target_width: 2048,
    target_blocks: 40,
    target_rope: 10_000_000,
    repo: "Anbeeld/Qwen3.5-35B-A3B-DFlash-GGUF",
    file: "Qwen3.5-35B-A3B-DFlash-Q8_0.gguf",
    size_bytes: 421_060_928,
    sha256: "137520fa4fcd6964d0683189638dc1389bd9f26ddeaac66e642ea439c4bb2029",
};

/// Qwen3 14B, a DFlash 2
/// (5 layers, block 16, target layers 2, 11, 20, 29 and 38 of 40; header read
/// 2026-12-27), Q4_K_M: the publisher's fastest and smallest.
const QWEN3_14B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3 14B",
    target_architecture: "qwen3",
    target_width: 5120,
    target_blocks: 40,
    target_rope: 1_000_000,
    repo: "oneiron-dev/Qwen3-14B-DFlash2-GGUF",
    file: "qwen3-14b-dflash2-Q4_K_M.gguf",
    size_bytes: 1_110_237_248,
    sha256: "f74c484e4bacdf91cc9da4e1717c3dad08e65ac3d810f3ba45c02130b8bd8813",
};

/// Qwen3 8B and 4B, by the publisher of the 14B's: DFlash 2, 5 layers, block 16,
/// target layers 2, 10, 18, 26 and 34 of 36 for the 8B, 1, 9, 17, 25 and 33 for
/// the 4B (the files hashed, 2026-12-27). Both kept more than z-lab's own
/// (`*-DFlash-b16`) of the same size (`docs/invariants/inference.md` § "A block
/// drafter where a split ends").
const QWEN3_8B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3 8B",
    target_architecture: "qwen3",
    target_width: 4096,
    target_blocks: 36,
    target_rope: 1_000_000,
    repo: "oneiron-dev/Qwen3-8B-DFlash2-GGUF",
    file: "qwen3-8b-dflash2-Q4_K_M.gguf",
    size_bytes: 692_674_528,
    sha256: "5c2537df6b0631576ff397d130fb54938e55533966bf6e80e0ebc124be578e3a",
};

const QWEN3_4B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3 4B",
    target_architecture: "qwen3",
    target_width: 2560,
    target_blocks: 36,
    target_rope: 1_000_000,
    repo: "oneiron-dev/Qwen3-4B-DFlash2-GGUF",
    file: "qwen3-4b-dflash2-v2-swa-Q4_K_M.gguf",
    size_bytes: 376_295_584,
    sha256: "76f01014b876ba451a81c5eadcc45e357ddfad64308e549d26bb5f0383b57928",
};

/// Qwen's own upload of the 4B is "Qwen3 4B Instruct Awq".
const QWEN3_4B_OWN: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3 4B Instruct",
    ..QWEN3_4B
};

/// Qwen3.5 2B and Qwen3 1.7B, what a small computer runs, by the same publisher: DFlash 2, Q4_K_M (the files hashed,
/// 2026-12-31). Timed whole, on a card and on a processor (`docs/invariants/inference.md` § "A block drafter where a split
/// ends"), at no split's end.
const QWEN35_2B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3.5 2B",
    target_architecture: "qwen35",
    target_width: 2048,
    target_blocks: 24,
    target_rope: 10_000_000,
    repo: "oneiron-dev/Qwen3.5-2B-DFlash2-GGUF",
    file: "qwen3.5-2b-dflash2-Q4_K_M.gguf",
    size_bytes: 217_536_448,
    sha256: "bd6182a556339c5a60cf61dc4b4d9c75a0a5e4220d4a18e95a5cc04c43ae6a23",
};

const QWEN3_17B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen3 1.7B",
    target_architecture: "qwen3",
    target_width: 2048,
    target_blocks: 28,
    target_rope: 1_000_000,
    repo: "oneiron-dev/Qwen3-1.7B-DFlash2-GGUF",
    file: "qwen3-1.7b-dflash2-Q4_K_M.gguf",
    size_bytes: 185_309_440,
    sha256: "85471d2b0f78c5fdf712a98bdc434b51ed24438702d8c3db6107cc55dad4f07d",
};

/// Meta's own drafter of Muse Glimmer 1.5, a DFlash 2 (5 layers, block 16,
/// target layers 1, 13, 25, 37 and 49 of 52; header read and the file hashed
/// 2026-12-27) at Q4_0, the one size of its upload under the bound. It reads
/// the model's bare table and head (`split::block_drafter::ReadsItsTarget`).
const MUSE_GLIMMER_15_30B: PinnedDrafter = PinnedDrafter {
    target_name: "Muse Glimmer 1.5 30B",
    target_architecture: "muse-glimmer",
    target_width: 6656,
    target_blocks: 52,
    target_rope: 500_000,
    repo: "AtomicChat/Muse-Glimmer-1.5-30B-GGUF",
    file: "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf",
    size_bytes: 1_573_620_736,
    sha256: "ade49be1cfe1eb9c697431ebd0c86533529207ce19bebc8b98d1ecabe755611a",
};

/// The most downloaded model that fits one consumer card (5.7 million,
/// 2026-12-27): its makers' own drafter (6 layers, block 16, target layers 1 to
/// 29 of 32), converted by llama.cpp's script. Measured where a split ends and
/// beside its first layers (`docs/invariants/inference.md` § "A block drafter
/// where a split ends").
const ORNITH_15_9B: PinnedDrafter = PinnedDrafter {
    target_name: "Ornith 1.5 9B",
    target_architecture: "qwen35",
    target_width: 4096,
    target_blocks: 32,
    target_rope: 10_000_000,
    repo: "aminya/Ornith-1.5-9B-DFlash-GGUF",
    file: "Ornith-1.5-9B-DFlash-Q4_K_M.gguf",
    size_bytes: 765_960_448,
    sha256: "6e982d27fcc4f9f5fd9fa38f13cbfd067c5ef503d51dff9fd190223367ff7c0d",
};

/// Ornith 1.5 35B, 6 million downloads a month, a DFlash 2 (6 layers, block 16, target layers 2
/// to 38 of 40, width and vocabulary the model's own; both headers read 2027-01-02): the one
/// `jzinno` trained, in the 4 bits `oneiron-dev` made of it, as the Qwen ones above. Not measured
/// here: what it is worth a reply finds out by itself, as with every drafter.
const ORNITH_15_35B: PinnedDrafter = PinnedDrafter {
    target_name: "Ornith 1.5 35B",
    target_architecture: "qwen35moe",
    target_width: 2048,
    target_blocks: 40,
    target_rope: 10_000_000,
    repo: "oneiron-dev/Ornith-1.5-35B-A3B-DFlash2-GGUF",
    file: "ornith-1.5-35b-a3b-dflash2-Q4_K_M.gguf",
    size_bytes: 314_975_936,
    sha256: "18dd98cf3e8b8023fbe21f3f46c203321610c6da08c6b680e175b794e5f08fe7",
};

/// The same model as others' uploads name it.
const ORNITH_15_35B_A3B: PinnedDrafter = PinnedDrafter {
    target_name: "Ornith 1.5 35B A3B",
    ..ORNITH_15_35B
};

/// Inkling 2 Mini, 21.7 million downloads a month, a DFlash 2 (5 layers, block 8): `incoai`'s, in
/// the most downloaded 4 bits of it (header read and the file hashed, 2027-01-02). It names 4 of
/// the 48 passes a word goes through, not of the file's 24 layers, and caps its scores behind the
/// selector (`split::block_drafter::ReadsItsTarget`).
const INKLING_2_MINI: PinnedDrafter = PinnedDrafter {
    target_name: "Inkling 2 Mini",
    target_architecture: "inkling2_loop",
    target_width: 2304,
    target_blocks: 24,
    target_rope: 10_000,
    repo: "maternion/Inkling-2-Mini-DFlash2-GGUF",
    file: "Inkling-2-Mini-DFlash2-Draft-Q4_K_M.gguf",
    size_bytes: 299_939_232,
    sha256: "204ea9aaaabee11331eaa7069aa4a422155f0d3284c2baa7cca5630ac2ebe100",
};

/// RadixArk's, a DFlash 2 (5 layers, block 8, target layers 19 to 35 of 40; the
/// header read and the file hashed, 2026-12-27), as the publisher of the model's
/// most downloaded files converted it. Chains only: Qwen4 reads no tree.
const QWEN4_35B: PinnedDrafter = PinnedDrafter {
    target_name: "Qwen4 35B A3B",
    target_architecture: "qwen4exp",
    target_width: 2048,
    target_blocks: 40,
    target_rope: 10_000_000,
    repo: "unsloth/Qwen4-35B-A3B-GGUF",
    file: "MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf",
    size_bytes: 240_357_440,
    sha256: "6105d5449d575c797247cd624b72fe8c36f5507d371285ce1036a902edb8b4ca",
};

/// PrismML's own drafter of its 9B with weights of three values, a DFlash 2 (6 layers, block 16,
/// target layers 1 to 29 of 32; header read and the file hashed 2027-01-02): one file for the
/// model's three packings, which are the same weights. It reads the model's table and head through
/// their turn (`quantized::turn`), as the model does.
const TERNARY_BONSAI_2_9B: PinnedDrafter = PinnedDrafter {
    target_name: "Ternary Bonsai 2 9B",
    target_architecture: "qwen35",
    target_width: 4096,
    target_blocks: 32,
    target_rope: 10_000_000,
    repo: "prism-ml/Ternary-Bonsai-2-9B-gguf",
    file: "Ternary-Bonsai-2-9B-DFlash2-Q8_0.gguf",
    size_bytes: 1_574_233_856,
    sha256: "95149abdd584f7a69ea5ead38790d5481454428d2c1616527ff0d45422a762b4",
};

/// The 27B's, a DFlash 2 (5 layers, block 16, target layers 6, 20, 34, 48 and 62 of 64; header
/// read and the file hashed 2027-01-02), of 4 bits. Beside the model it needs a card of 12 GB: an
/// 8 GB one holds the model with its guess head and no more.
const TERNARY_BONSAI_25_27B: PinnedDrafter = PinnedDrafter {
    target_name: "Ternary Bonsai 2.5 27B",
    target_architecture: "qwen35",
    target_width: 5120,
    target_blocks: 64,
    target_rope: 10_000_000,
    repo: "I3lueee/Bonsai-2.5-27B-DFlash2-b16-helper-GGUF",
    file: "Bonsai25-DFlash2-b16-r16-Q4_K_M.gguf",
    size_bytes: 1_143_006_144,
    sha256: "918d2dec0928ee31ce1f523adbf621e544318ecda84a8846ea09dc81c0001a9e",
};

/// DFlash drafters for the models people run (#427's ranking), Q8_0, one
/// publisher's llama.cpp conversions of z-lab's weights (Anbeeld, read
/// 2026-11-08: each header checked — width, target layers inside the model,
/// the mask token, no tensor this loader lacks). Qwen3.8-27B's drafter is
/// DFlash 2 (dynamic convolutions, a selector; built 2026-11-22), pinned to
/// z-lab's own Q4_K_M conversion (the header read: 5 layers, block 8, kernel 2,
/// groups of 16, selector rank 256 and top 16, target layers inside the 64,
/// mask token 248070). Their Q8_0, pinned until 2027-01-01, is 1.92 GiB for 2%
/// more words a check (2.99 against 2.93) and a dearer draft.
/// Gemma 4's (#428 stage 4, read 2026-11-16, the same checks): the 12B's
/// states Gemma's embedding scale and cap, which the loader takes only as the
/// target's own; the 26B-A4B's and 31B's state neither (converted before
/// llama.cpp's PR #29802) and are embedded as their target embeds, √hidden —
/// the scale that PR measured kept more.
///
/// Of pins of one shape the first is taken for a fine-tune whose name says nothing
/// ([`of_the_same_shape`]): the model most are made from, before one that is a fine-tune itself.
pub(crate) const PINNED: &[PinnedDrafter] = &[
    QWEN36_35B,
    QWEN38_27B,
    QWEN36_27B,
    QWEN35_9B,
    QWEN35_4B,
    QWEN35_35B,
    QWEN3_14B,
    QWEN3_8B,
    QWEN3_4B,
    QWEN3_4B_OWN,
    QWEN35_2B,
    QWEN3_17B,
    MUSE_GLIMMER_15_30B,
    ORNITH_15_9B,
    ORNITH_15_35B,
    ORNITH_15_35B_A3B,
    INKLING_2_MINI,
    TERNARY_BONSAI_2_9B,
    TERNARY_BONSAI_25_27B,
    QWEN4_35B,
    // z-lab's weights again, block 10, target layers 2, 9, 16, 23 and 30 of 32
    // (header read 2026-12-27; every tensor written with four dimensions).
    PinnedDrafter {
        target_name: "Meta Llama 3.1 8B Instruct",
        target_architecture: "llama",
        target_width: 4096,
        target_blocks: 32,
        target_rope: 500_000,
        repo: "nerun/Llama-3.1-8B-Instruct-DFlash-GGUF",
        file: "Llama-3.1-8B-Instruct-DFlash-Q4_K_M.gguf",
        size_bytes: 625_968_608,
        sha256: "9cd2fbde5c64651d9a506c892e3a6f1f13c66e4a734e140589327915d8e013e4",
    },
    PinnedDrafter {
        target_name: "Qwen3.5 122B A10B",
        target_architecture: "qwen35moe",
        target_width: 3072,
        target_blocks: 48,
        target_rope: 10_000_000,
        repo: "Anbeeld/Qwen3.5-122B-A10B-DFlash-GGUF",
        file: "Qwen3.5-122B-A10B-DFlash-Q8_0.gguf",
        size_bytes: 833_339_712,
        sha256: "c5a380222670a4f3a7903eba4e967fb4e97e50415c306fa40bdd621fca3d9d17",
    },
    PinnedDrafter {
        target_name: "Qwen3.5 397B A17B",
        target_architecture: "qwen35moe",
        target_width: 4096,
        target_blocks: 60,
        target_rope: 10_000_000,
        repo: "Anbeeld/Qwen3.5-397B-A17B-DFlash-GGUF",
        file: "Qwen3.5-397B-A17B-DFlash-Q8_0.gguf",
        size_bytes: 1_383_768_384,
        sha256: "8e62fe5f759646fa0d3d693b9c99793090791f2b66b4328af047ed013e3cd270",
    },
    PinnedDrafter {
        target_name: "Gemma 4 12B It",
        target_architecture: "gemma4",
        target_width: 3840,
        target_blocks: 48,
        target_rope: 1_000_000,
        repo: "Anbeeld/gemma4-12B-it-DFlash-GGUF",
        file: "gemma4-12B-it-DFlash-Q8_0.gguf",
        size_bytes: 788_890_592,
        sha256: "746effb9a2325922762c389412d20d19b8f3a3d5d7e7541cd2ab90c4dcdad0c0",
    },
    PinnedDrafter {
        target_name: "Gemma 4 26B A4B It",
        target_architecture: "gemma4",
        target_width: 2816,
        target_blocks: 30,
        target_rope: 1_000_000,
        repo: "Anbeeld/gemma-4-26B-A4B-it-DFlash-GGUF",
        file: "gemma4-26b-a4b-it-dflash-Q8_0.gguf",
        size_bytes: 472_433_632,
        sha256: "ef04c31d43002711bd651d722d0017276f1bcab7e46e6eefbbb3137277781a6c",
    },
    PinnedDrafter {
        target_name: "Gemma 4 31B It",
        target_architecture: "gemma4",
        target_width: 5376,
        target_blocks: 60,
        target_rope: 1_000_000,
        repo: "Anbeeld/gemma-4-31B-it-DFlash-GGUF",
        file: "gemma4-31b-it-dflash-Q8_0.gguf",
        size_bytes: 1_647_944_672,
        sha256: "703529e40dc132fca3992a151c5e78d7644c377da48f433c5360560764d9b957",
    },
];

/// Gemma 4's own helpers (#745, `split::shared_kv_head`), Q8_0 conversions of
/// Google's `gemma-4-*-it-assistant` (Apache 2.0), read 2026-12-24: the sizes
/// and SHA-256 HuggingFace lists, and for the 12B and 26B the files' own. Not
/// the E2B's and E4B's: their last layers keep no cache for one to read.
pub(crate) const HELPERS: &[PinnedDrafter] = &[
    PinnedDrafter {
        target_name: "Gemma 4 12B It",
        target_architecture: "gemma4",
        target_width: 3840,
        target_blocks: 48,
        target_rope: 1_000_000,
        repo: "ggufvault/gemma-4-12B-it-assistant-GGUF",
        file: "gemma-4-12B-it-assistant-Q8_0.gguf",
        size_bytes: 465_109_248,
        sha256: "360b10911bb3446c4a3ef952f71876b441361904f2333fdf642d9f427606661b",
    },
    PinnedDrafter {
        target_name: "Gemma 4 26B A4B It",
        target_architecture: "gemma4",
        target_width: 2816,
        target_blocks: 30,
        target_rope: 1_000_000,
        repo: "AtomicChat/gemma-4-26B-A4B-it-assistant-GGUF",
        file: "gemma-4-26B-A4B-it-assistant.Q8_0.gguf",
        size_bytes: 461_766_880,
        sha256: "918d48b5c219035561e0ff791f2926c939cd367d71ee21b002e99222bdecab8b",
    },
    PinnedDrafter {
        target_name: "Gemma 4 31B It",
        target_architecture: "gemma4",
        target_width: 5376,
        target_blocks: 60,
        target_rope: 1_000_000,
        repo: "AtomicChat/gemma-4-31B-it-assistant-GGUF",
        file: "gemma-4-31B-it-assistant.Q8_0.gguf",
        size_bytes: 514_687_200,
        sha256: "f4f0edc6cca782520e256cf2d57f6dc4633d51881a65020f29c2326918d74cba",
    },
];

/// Block drafters that sit beside a model's END, on a card or a processor, and guess for whoever leads the split (#772, `split::end_drafter`), short of the
/// near layers' rows. Measured there: gpt-oss-20b, Qwen 3.5 4B and 9B, Qwen3 14B and 8B, Qwen 3.8 27B, Muse Glimmer 1.5 30B, Ornith 1.5 9B. The Qwen3 4B's, the 35Bs' and Qwen 3.6 27B's are the same drafter of the same family,
/// taken on that: where one guesses badly for a split, the asker's own choice (`pipeline::whose_round`, #786) stops paying for it.
/// gpt-oss-20b's is a Q5_K_M conversion of z-lab's weights (8 layers, block 8, target layers 1, 6, 11, 16, 21 of 24), the file itself hashed
/// 2026-12-26. It does not go beside a whole model or a first segment (measured nowhere, and a first segment on an 8 GB card has no room for it).
pub(crate) const AT_THE_END: &[PinnedDrafter] = &[
    PinnedDrafter {
        target_name: "gpt-oss-20b",
        target_architecture: "gpt-oss",
        target_width: 2880,
        target_blocks: 24,
        target_rope: 150_000,
        repo: "EntityDeletr/gpt-oss-20b-DFlash-GGUF",
        file: "gpt-oss-20b-DFlash.gguf",
        size_bytes: 598_561_600,
        sha256: "e3079ecf53ed30dcb3c09bfaacbf50b791c3fb9a84100e167873ea61d3b8130b",
    },
    QWEN36_35B,
    QWEN35_35B,
    QWEN38_27B,
    QWEN36_27B,
    QWEN35_9B,
    QWEN35_4B,
    QWEN3_14B,
    QWEN3_8B,
    QWEN3_4B,
    QWEN3_4B_OWN,
    MUSE_GLIMMER_15_30B,
    ORNITH_15_9B,
];

/// The model's last layers whose parts a drafter at the end is fetched beside: the last of the layers a DFlash drafter reads is the third from
/// the model's end (z-lab spreads them from the second layer to that one).
const LAST_LAYERS_FOR_THE_END: u32 = 3;

/// The guessers fetched for a model, each a file of its own beside its parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Guesser {
    /// Beside a model's first layer and its output head: a whole model, or a
    /// split's first segment.
    Block,
    /// Beside the END of a Gemma 4, whole or a split's last segment: it reads
    /// the caches of the model's last two layers.
    GemmaHelper,
    /// Beside the end of a model, for the splits that end here.
    AtTheEnd,
}

impl Guesser {
    const ALL: [Guesser; 3] = [Guesser::GemmaHelper, Guesser::Block, Guesser::AtTheEnd];

    fn pins(self) -> &'static [PinnedDrafter] {
        match self {
            Guesser::Block => PINNED,
            Guesser::GemmaHelper => HELPERS,
            Guesser::AtTheEnd => AT_THE_END,
        }
    }

    fn file_here(self) -> &'static str {
        match self {
            Guesser::Block => crate::inference::split::BLOCK_DRAFTER_FILE,
            Guesser::GemmaHelper => crate::inference::split::SHARED_KV_HEAD_FILE,
            Guesser::AtTheEnd => crate::inference::split::END_DRAFTER_FILE,
        }
    }

    /// Does it sit where a split ENDS, guessing for whoever leads it?
    fn at_the_end(self) -> bool {
        match self {
            Guesser::GemmaHelper | Guesser::AtTheEnd => true,
            Guesser::Block => false,
        }
    }

    /// Not switched off by its A/B switch.
    fn on(self) -> bool {
        match self {
            Guesser::Block => crate::inference::split::block_drafter_on(),
            Guesser::GemmaHelper => crate::inference::split::gemma_helper_on(),
            Guesser::AtTheEnd => crate::inference::split::end_drafter_on(),
        }
    }

    /// Where this node stands on the parts it attaches beside.
    fn ends_here(self, state: &SharedState, model_id: &ModelId, tied: bool) -> Ends {
        let Some(manifest) = state.model_registry.get_manifest(model_id) else {
            return Ends::Unsure;
        };
        let reads = self.reads(&manifest, tied);
        where_they_stand(&reads, &state.parts_servable_here(&manifest), || {
            state.parts_landed_here(&manifest)
        })
    }

    /// The parts of the model it attaches beside. The helper's are the ones a
    /// split ends on: held to a WHOLE model before 0.3.361, it was in no split,
    /// where a guess made at the end saves a trip.
    fn reads(self, manifest: &crate::types::ModelManifest, tied: bool) -> Vec<u32> {
        match self {
            Guesser::Block => vec![0, head_part_for_the_drafter(manifest.shard_count, tied)],
            Guesser::GemmaHelper => crate::inference::shard_layout::parts_of_the_last(
                manifest,
                crate::inference::split::HELPER_READS_LAYERS,
            ),
            Guesser::AtTheEnd => {
                crate::inference::shard_layout::parts_of_the_last(manifest, LAST_LAYERS_FOR_THE_END)
            }
        }
    }

    /// Would a load of this model here attach it? `to_a_card`: this computer's models go to one.
    fn attaches(self, to_a_card: bool, block_count: usize, has: impl Fn(&str) -> bool) -> bool {
        match self {
            Guesser::AtTheEnd => to_a_card || crate::inference::split::end_drafter_on_processors(),
            Guesser::Block | Guesser::GemmaHelper => attaches_here(to_a_card, block_count, has),
        }
    }
}

/// A name with case, spaces and punctuation taken out: "Qwen3.5-9B" and
/// "Qwen3.5 9B" are one model's two uploads.
fn folded(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// The model `name` is a copy of: the name up to its first word that names a
/// quantisation (Meta's own "Muse Glimmer 1.5 30B INT4 (Q4_K)", Qwen's "Qwen3 8B
/// Awq Compatible Instruct", ISTA-DASLab's "Qwen4 35B A3B GSQ-RCO") or says its refusals were taken out
/// ([`super::says_its_refusals_are_gone`]: "Ornith 1.5 9B Uncensored",
/// "Huihui Qwen3 8B Abliterated v2", "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive";
/// headers read 2026-12-27). The weights are the same model's or all but, so its
/// drafter is too (AtomicChat ships Meta's own beside its uncensored Muse, the
/// same SHA-256); any other fine-tune's word stays and matches no pin.
fn the_model_it_is(name: &str) -> String {
    let ends_the_name = |w: &&str| {
        let lower = w.to_ascii_lowercase();
        let a_quant = lower.strip_prefix(['i', 't']).unwrap_or(&lower);
        a_quant
            .strip_prefix('q')
            .is_some_and(|bits| bits.starts_with(|c: char| c.is_ascii_digit()))
            || super::extract_quant_tag(w).is_some()
            || super::says_its_refusals_are_gone(w)
            || ["int4", "int8", "qat", "awq", "gguf", "ud", "gsq"].contains(&lower.as_str())
    };
    name.split(|c: char| c.is_whitespace() || matches!(c, '-' | '(' | ')'))
        .filter(|w| !w.is_empty())
        .skip_while(|w| w.eq_ignore_ascii_case("huihui"))
        .take_while(|w| !ends_the_name(w))
        .collect()
}

/// The one of `pins` made for a model with this header, if any.
fn pinned_for(
    pins: &'static [PinnedDrafter],
    name: Option<&str>,
    architecture: &str,
    width: usize,
) -> Option<&'static PinnedDrafter> {
    let name = folded(&the_model_it_is(name?));
    pins.iter().find(|p| {
        folded(p.target_name) == name
            && p.target_architecture == architecture
            && p.target_width == width
    })
}

/// Of `pins` the one made for a model of this one's shape — architecture, width, layers and
/// rotation base — where its name told nothing ([`pinned_for_model`]): a fine-tune keeps all four
/// and seldom says what it was made from. Of ten popular fine-tunes of Qwen4 35B A3B whose headers
/// could be read, seven are called "Merged_Bf16", "Hf", "Export" or the like, and five of those
/// name no base model either (read 2027-01-02). Of several of one shape the one whose name shares
/// the most words with the model's, then the first. A word without a letter is a version, which
/// any name may hold: "2" is no sign of Ternary Bonsai 2 9B.
///
/// A DeepSeek distillation of Qwen3.5 9B (110,000 downloads) kept 2.6-6.2 words a check with the
/// 9B's own drafter and wrote 1.06-1.95 times as fast as with the guess head in its file; Ornith
/// 1.5 9B 1.19-1.83 times (`docs/invariants/inference.md` § "A fine-tune takes its base's
/// drafter"). One that strayed too far costs the download: its drafter is set aside by what it
/// writes.
///
/// Not a model whose weights are turned: those are another model's, made over, and have their own.
///
/// Prior art: RelaySpec (arXiv 2612.46444) finds an unadapted drafter still pays on fine-tunes of
/// its target; llama.cpp, LM Studio and SGLang leave the pairing to the user.
fn of_the_same_shape(
    pins: &'static [PinnedDrafter],
    model_id: &ModelId,
    meta: &crate::inference::split::GgufTensorMeta,
) -> Option<&'static PinnedDrafter> {
    if meta.turned {
        return None;
    }
    let said: std::collections::HashSet<String> = meta
        .model_name
        .iter()
        .chain([&model_id.0])
        .flat_map(|name| name.split(|c: char| !c.is_ascii_alphanumeric() && c != '.'))
        .map(folded)
        .collect();
    let shared = |p: &PinnedDrafter| {
        let words = p.target_name.split_whitespace();
        let tells = |w: &&str| w.contains(|c: char| c.is_ascii_alphabetic());
        words
            .filter(tells)
            .filter(|w| said.contains(&folded(w)))
            .count()
    };
    pins.iter()
        .filter(|p| {
            p.target_architecture == meta.architecture
                && p.target_width == meta.embedding_length
                && p.target_blocks == meta.block_count
                && p.target_rope as f32 == meta.rope_freq_base
        })
        // `max_by_key` answers the last of equals.
        .rev()
        .max_by_key(|p| shared(p))
}

/// The one of `pins` for the model whose header is `meta`: made for it, or for the model it was
/// made from.
fn pinned_for_header(
    pins: &'static [PinnedDrafter],
    model_id: &ModelId,
    meta: &crate::inference::split::GgufTensorMeta,
) -> Option<&'static PinnedDrafter> {
    pinned_for_model(
        pins,
        model_id,
        meta.model_name.as_deref(),
        &meta.architecture,
        meta.embedding_length,
    )
    .or_else(|| of_the_same_shape(pins, model_id, meta))
}

/// [`pinned_for`] by the header's name or, where that finds none, by the model's
/// id, which is its file's name: the headers of the most downloaded uncensored
/// Muse Glimmer and Qwen3.8 27B hold no name at all (4.1 and 6.1 million
/// downloads, read 2026-12-27).
fn pinned_for_model(
    pins: &'static [PinnedDrafter],
    model_id: &ModelId,
    header_name: Option<&str>,
    architecture: &str,
    width: usize,
) -> Option<&'static PinnedDrafter> {
    [header_name, Some(model_id.0.as_str())]
        .into_iter()
        .find_map(|name| pinned_for(pins, name, architecture, width))
}

/// Whether the family's own helper for a model's END is pinned for
/// `model_id`: the computer that ends a split of it may hold one
/// ([`Guesser::GemmaHelper`]). Whether it does, only its answers say.
pub(crate) fn a_helper_is_made_for(state: &SharedState, model_id: &ModelId) -> bool {
    one_is_pinned(&[HELPERS], state, model_id)
}

/// Whether any guesser that reads the model is pinned for a split's END of
/// `model_id`: the family's helper or a block drafter. Whether the computer
/// there holds it, only its answers say.
pub(crate) fn a_guesser_is_made_for_the_end(state: &SharedState, model_id: &ModelId) -> bool {
    one_is_pinned(&[HELPERS, AT_THE_END], state, model_id)
}

fn one_is_pinned(
    seats: &[&'static [PinnedDrafter]],
    state: &SharedState,
    model_id: &ModelId,
) -> bool {
    state.gguf_meta_for(model_id).is_some_and(|m| {
        seats
            .iter()
            .any(|pins| pinned_for_header(pins, model_id, &m).is_some())
    })
}

/// Models whose drafter fetch failed lately, so the download pass, which runs
/// every few minutes, tries again only after [`TRY_AGAIN_AFTER`].
static FAILED_LATELY: std::sync::LazyLock<
    std::sync::Mutex<std::collections::HashMap<(ModelId, &'static str), std::time::Instant>>,
> = std::sync::LazyLock::new(Default::default);

const TRY_AGAIN_AFTER: std::time::Duration = std::time::Duration::from_secs(6 * 3600);

/// One fetch at a time for the whole node.
static FETCHING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct FetchSlot;

impl FetchSlot {
    fn take() -> Option<Self> {
        FETCHING
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
            )
            .is_ok()
            .then_some(FetchSlot)
    }
}

impl Drop for FetchSlot {
    fn drop(&mut self) {
        FETCHING.store(false, std::sync::atomic::Ordering::Release);
    }
}

/// Files pinned once whose successor is fetched in their place, by the target they were pinned
/// for and their bytes: too large to sit beside the model on the cards it is run on most, so a
/// computer that kept one would stay at the speed of none. A file that only costs more than its
/// successor is not listed: what works is not downloaded twice.
const OUTGROWN: &[(&str, u64)] = &[
    // Its Q8_0, until 2027-01-02: 1.4 GB, which an 8 GB card does not hold beside the 9B.
    ("Qwen3.5 9B", 1_383_767_744),
];

/// Is the guesser of `bytes` on disk beside a model one that `pinned` took the place of?
fn outgrown(pinned: &PinnedDrafter, bytes: u64) -> bool {
    bytes != pinned.size_bytes && OUTGROWN.contains(&(pinned.target_name, bytes))
}

/// What this node should do about one model's drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Fetch(&'static PinnedDrafter),
    /// A drafter on disk beside a model whose ends left: nothing can attach it.
    GiveBack,
    /// A drafter on disk that no load here attaches ([`attaches_here`]).
    NotUsedHere,
    Nothing,
}

/// `attaches_here`: would a load of this model here attach its drafter
/// ([`attaches_here`])? Where it would not, nothing is fetched and what is on
/// disk goes.
fn step_for(
    pinned: Option<&'static PinnedDrafter>,
    ends: Ends,
    on_disk: bool,
    failed_lately: bool,
    attaches_here: bool,
) -> Step {
    match (pinned, ends, on_disk) {
        (_, Ends::Gone, true) => Step::GiveBack,
        (_, Ends::Held, true) if !attaches_here => Step::NotUsedHere,
        (Some(p), Ends::Held, false) if !failed_lately && attaches_here => Step::Fetch(p),
        _ => Step::Nothing,
    }
}

/// Is the drafter `p` small enough for a computer whose models run on its processor, `models_mb` its memory for them (`None`: they go to a card,
/// whose load weighs it)? A quarter of it at most: the layers come first, and one that would not load beside them is a download for nothing.
fn fits_the_models_memory(models_mb: Option<u64>, p: &PinnedDrafter) -> bool {
    models_mb.is_none_or(|mb| p.size_bytes >> 20 <= mb / 4)
}

/// Would a load of this model here attach a block drafter? Not where this
/// computer's models never go to a card
/// (`auto_manage::vram::models_go_to_the_card`) and the file carries its own
/// guess head (`split::mtp::head_in_shape`, one next-token block): a load
/// there runs the head alone (`SplitModel::head_guesses_better_here` — the
/// head writes faster on the processor), so a fetch held 0.4-1.85 GB of the
/// user's disk for nothing. `SWARMLLM_BLOCK_DRAFTER=processor` attaches it
/// there, and fetches it.
/// `block_count` is the trunk's (the header's count less its next-token
/// blocks), `has` answers for a tensor name in the file's table.
fn attaches_here(to_a_card: bool, block_count: usize, has: impl Fn(&str) -> bool) -> bool {
    use crate::inference::split::{block_drafter_on_the_processor_anyway, head_in_shape, mtp_on};
    let one_head = mtp_on()
        && head_in_shape(block_count, &has)
        && !has(&format!("blk.{}.nextn.eh_proj.weight", block_count + 1));
    to_a_card || !one_head || block_drafter_on_the_processor_anyway()
}

/// Where this node stands on the parts a guesser attaches beside
/// ([`Guesser::reads`]). A block drafter's: part 0 (the token table) and the head's part (the output head it reads its guesses
/// with, `loader::shards::drafter_head_info`) — which, for a weight-tied model
/// (every Gemma 4), IS part 0: its head is the token table a first segment
/// holds (#428 stage 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ends {
    /// All whole and checked here, none being fetched again.
    Held,
    /// None has landed here: nothing could attach the guesser.
    Gone,
    /// Some of them, one being fetched again, or no manifest to say.
    Unsure,
}

/// The part holding the head a drafter reads its guesses through: the
/// model's head part, or part 0 where the head is the token table.
fn head_part_for_the_drafter(shard_count: u32, head_is_the_table: bool) -> u32 {
    if head_is_the_table {
        0
    } else {
        crate::inference::shard_layout::head_part(shard_count)
    }
}

fn where_they_stand(reads: &[u32], servable: &[u32], landed: impl FnOnce() -> Vec<u32>) -> Ends {
    if reads.iter().all(|part| servable.contains(part)) {
        return Ends::Held;
    }
    let landed = landed();
    if reads.iter().any(|part| landed.contains(part)) {
        Ends::Unsure
    } else {
        Ends::Gone
    }
}

/// One download-pass step: fetch the pinned guessers of every model this node
/// holds what they attach beside, one at a time, and give back one whose
/// model's ends have gone. A download nobody asked for: it waits on a metered
/// connection, and it leaves the disk's reserve free: one for a split's end
/// waits for prune to make its room ([`room_on_disk_or_wait`]).
pub(crate) async fn fetch_for_models_held_end_to_end(state: &std::sync::Arc<SharedState>) {
    let Some(_slot) = FetchSlot::take() else {
        return;
    };
    let models = crate::model::auto_manage::canonical::models_kept_on_disk(state);
    drop_what_waits_for_a_model_gone(state, &models);
    let each = models
        .iter()
        .flat_map(|m| Guesser::ALL.map(|g| (m, g)))
        .filter(|(_, g)| g.on());
    for (model_id, guesser) in each {
        let dir = state.model_dir(&model_id.0);
        let path = dir.join(guesser.file_here());
        let (pinned, attaches, tied) =
            state
                .gguf_meta_for(model_id)
                .map_or((None, true, false), |m| {
                    (
                        pinned_for_header(guesser.pins(), model_id, &m),
                        guesser.attaches(
                            crate::model::auto_manage::vram::models_go_to_the_card(state),
                            m.block_count,
                            |name| m.tensors.contains_key(name),
                        ),
                        !m.tensors.is_empty() && !m.tensors.contains_key("output.weight"),
                    )
                });
        let failed_lately = FAILED_LATELY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(model_id.clone(), guesser.file_here()))
            .is_some_and(|at| at.elapsed() < TRY_AGAIN_AFTER);
        let step = step_for(
            pinned,
            guesser.ends_here(state, model_id, tied),
            path.is_file(),
            failed_lately,
            attaches,
        );
        // The new file takes the old one's name once it is whole; until then the old one serves.
        let step = match (step, pinned) {
            (Step::Nothing, Some(p))
                if !failed_lately
                    && !state.model_is_in_use(model_id)
                    && std::fs::metadata(&path).is_ok_and(|m| outgrown(p, m.len())) =>
            {
                Step::Fetch(p)
            }
            (step, _) => step,
        };
        // On a processor it sits in the memory this computer's models share.
        let models_mb = crate::model::auto_manage::vram::node_ram_model_budget_mb(state);
        let step = match step {
            Step::Fetch(p)
                if guesser == Guesser::AtTheEnd && !fits_the_models_memory(models_mb, p) =>
            {
                Step::Nothing
            }
            step => step,
        };
        if !matches!(step, Step::Fetch(_)) {
            let waited = (model_id.clone(), guesser.file_here());
            state.models.guesser_room.remove(&waited);
        }
        match step {
            Step::Nothing => {
                if guesser == Guesser::AtTheEnd {
                    token_table_beside(state, model_id, path.is_file()).await;
                }
            }
            Step::NotUsedHere => {
                if state.model_is_in_use(model_id) {
                    continue;
                }
                match std::fs::remove_file(&path) {
                    Ok(()) => tracing::info!(model = %model_id,
                        "Gave back the model's guesser: on this computer's processor the model's own guess head writes faster"),
                    Err(e) => tracing::debug!(model = %model_id, error = %e,
                        "Could not remove the model's guesser"),
                }
            }
            Step::GiveBack => {
                if state.model_is_in_use(model_id) {
                    continue;
                }
                match std::fs::remove_file(&path) {
                    Ok(()) => tracing::info!(model = %model_id,
                        "Gave back the model's guesser: this computer no longer holds the parts it sits beside"),
                    Err(e) => tracing::debug!(model = %model_id, error = %e,
                        "Could not remove the model's guesser"),
                }
            }
            Step::Fetch(p) => {
                if linked_from_another_seat(&dir, guesser, p) {
                    state
                        .models
                        .guesser_room
                        .remove(&(model_id.clone(), guesser.file_here()));
                    tracing::info!(model = %model_id, file = guesser.file_here(),
                        "The model's guesser is already here for another place beside it: one copy serves both");
                    continue;
                }
                if state.metered_hold().await {
                    return;
                }
                let Some(disk) = crate::model::auto_manage::disk_space_for(&dir) else {
                    continue;
                };
                // A split's guesses are worth more than the copy this computer uses
                // least: it waits for prune to give that back (#772).
                let waits = guesser.at_the_end().then_some(p.size_bytes);
                if !room_on_disk_or_wait(
                    state,
                    (model_id, guesser.file_here()),
                    (p.size_bytes, waits),
                    disk,
                ) {
                    continue;
                }
                let Ok(sha256) = hex::decode(p.sha256)
                    .ok()
                    .and_then(|b| <[u8; 32]>::try_from(b).ok())
                    .ok_or(())
                else {
                    continue;
                };
                tracing::info!(model = %model_id, repo = p.repo, file = p.file,
                    mb = p.size_bytes >> 20, "Fetching a guesser for the model (#428, #745)");
                match super::download::download_listed_file(
                    p.repo,
                    p.file,
                    p.size_bytes,
                    &sha256,
                    MOST_DRAFTER_BYTES,
                    &dir,
                    guesser.file_here(),
                )
                .await
                {
                    Ok(_) => tracing::info!(model = %model_id,
                        "Fetched the model's guesser — it is used from the model's next load"),
                    Err(e) => {
                        tracing::warn!(model = %model_id, repo = p.repo, error = %e,
                            "Could not fetch the model's guesser");
                        FAILED_LATELY
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .insert(
                                (model_id.clone(), guesser.file_here()),
                                std::time::Instant::now(),
                            );
                    }
                }
            }
        }
    }
}

/// The same file, already in `dir` for another place it sits beside the model ([`Guesser::file_here`]), given `guesser`'s name too: a computer that
/// holds both ends of a 27B would else fetch and keep 1.8 GB twice. Each name is given back on its own.
fn linked_from_another_seat(
    dir: &std::path::Path,
    guesser: Guesser,
    wanted: &PinnedDrafter,
) -> bool {
    Guesser::ALL
        .into_iter()
        .filter(|g| *g != guesser && g.pins().iter().any(|p| p.sha256 == wanted.sha256))
        .map(|g| dir.join(g.file_here()))
        .filter(|there| {
            std::fs::metadata(there).is_ok_and(|m| m.is_file() && m.len() == wanted.size_bytes)
        })
        .any(|there| {
            // Beside it first: a file it takes the place of ([`OUTGROWN`]) has the name until then.
            let beside = dir.join(format!("{}.tmp", guesser.file_here()));
            let _ = std::fs::remove_file(&beside);
            std::fs::hard_link(there, &beside)
                .and_then(|()| std::fs::rename(&beside, dir.join(guesser.file_here())))
                .is_ok()
        })
}

/// A model that left the disk waits for no guesser: `kept` are those still on it.
fn drop_what_waits_for_a_model_gone(state: &SharedState, kept: &[ModelId]) {
    state
        .models
        .guesser_room
        .retain(|(model, _), _| kept.contains(model));
}

/// Is there room on `disk` for `what`, of `size` bytes, beside the reserve it always keeps free? Where there is none, one that `waits` for it is
/// noted with the bytes it waits for (`ModelMgmt::guesser_room`): no part takes them, and prune gives the least used copies back.
fn room_on_disk_or_wait(
    state: &SharedState,
    what: (&ModelId, &'static str),
    (size, waits): (u64, Option<u64>),
    disk: crate::model::auto_manage::DiskSpace,
) -> bool {
    let key = (what.0.clone(), what.1);
    if disk.free_bytes >= size.saturating_add(disk.reserve_bytes()) {
        state.models.guesser_room.remove(&key);
        return true;
    }
    let noted = waits.is_some_and(|bytes| state.models.guesser_room.insert(key, bytes).is_none());
    if noted {
        tracing::info!(model = %what.0, file = what.1, mb = size >> 20, free_mb = disk.free_bytes >> 20,
            reserve_mb = disk.reserve_bytes() >> 20,
            "DIAG: no room on disk for the model's guesser yet: it waits for the least used copies here to go (#772)");
    }
    false
}

/// What to do about the model's token table beside a drafter at its end (`split::TOKEN_TABLE_FILE`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Table {
    Fetch,
    GiveBack,
    Leave,
}

/// Fetched where the drafter is and no part here holds the table; given back where the drafter went, or the table's part came.
fn table_step(drafter: bool, in_a_part_here: bool, on_disk: bool, failed_lately: bool) -> Table {
    match (drafter && !in_a_part_here, on_disk) {
        (true, false) if !failed_lately => Table::Fetch,
        (false, true) => Table::GiveBack,
        _ => Table::Leave,
    }
}

/// The token table a drafter at this model's end looks its words up in, cut out of the model's own file (gpt-oss-20b's: 200,000 words) and never
/// a part of the model: nothing waits for it, and a load without it runs with no drafter.
async fn token_table_beside(
    state: &std::sync::Arc<SharedState>,
    model_id: &ModelId,
    drafter: bool,
) {
    use crate::inference::split::{TIED_OUTPUT_FILENAME, TOKEN_TABLE_FILE, TOKEN_TABLE_TENSOR};
    let dir = state.model_dir(&model_id.0);
    let path = dir.join(TOKEN_TABLE_FILE);
    let on_disk = path.is_file();
    let key = (model_id.clone(), TOKEN_TABLE_FILE);
    if !drafter {
        state.models.guesser_room.remove(&key);
        if !on_disk {
            return;
        }
    }
    let Some(manifest) = state.model_registry.get_manifest(model_id) else {
        return;
    };
    let in_a_part_here = state.parts_servable_here(&manifest).contains(&0)
        || dir.join(TIED_OUTPUT_FILENAME).is_file();
    let failed_lately = FAILED_LATELY
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .is_some_and(|at| at.elapsed() < TRY_AGAIN_AFTER);
    match table_step(drafter, in_a_part_here, on_disk, failed_lately) {
        Table::Leave => {
            state.models.guesser_room.remove(&key);
        }
        Table::GiveBack => {
            state.models.guesser_room.remove(&key);
            if !state.model_is_in_use(model_id) && std::fs::remove_file(&path).is_ok() {
                tracing::info!(model = %model_id,
                    "Gave back the token table kept beside the model's end: nothing here reads it");
            }
        }
        Table::Fetch => {
            if state.metered_hold().await {
                return;
            }
            let Some(at) = state.gguf_meta_for(model_id).and_then(|m| {
                let table = m.tensors.get(TOKEN_TABLE_TENSOR)?;
                let offset = m.tensor_data_offset.checked_add(table.offset)?;
                Some((offset, table.size))
            }) else {
                return;
            };
            let Some(source) = state.models.hf_sources.get(model_id).map(|s| s.clone()) else {
                return;
            };
            let room = crate::model::auto_manage::disk_space_for(&dir).is_some_and(|disk| {
                room_on_disk_or_wait(
                    state,
                    (model_id, TOKEN_TABLE_FILE),
                    (at.1, Some(at.1)),
                    disk,
                )
            });
            if !room {
                return;
            }
            let from = (
                source.repo_id.as_str(),
                source.filename.as_str(),
                manifest.total_size_bytes,
            );
            if let Err(e) = super::probe::download_side_file(from, &dir, TOKEN_TABLE_FILE, at).await
            {
                tracing::warn!(model = %model_id, error = %e,
                    "Could not fetch the token table for the drafter at the model's end");
                FAILED_LATELY
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert(key, std::time::Instant::now());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Room noted for a guesser is held from the parts and made by prune, so a note ends with its reason: a drafter gone from beside its
    /// table, a model gone from the disk (review 2026-12-26).
    #[test]
    fn one_file_serves_both_places_a_drafter_sits_beside_a_model() {
        let dir = tempfile::tempdir().unwrap();
        let pin = PinnedDrafter {
            size_bytes: 4,
            ..QWEN35_9B
        };
        let (first, end) = (
            dir.path().join(Guesser::Block.file_here()),
            dir.path().join(Guesser::AtTheEnd.file_here()),
        );
        let link =
            |pin: &PinnedDrafter| linked_from_another_seat(dir.path(), Guesser::AtTheEnd, pin);
        assert!(!link(&pin), "nothing here to link");
        std::fs::write(&first, b"cut").unwrap();
        assert!(!link(&pin), "a file of another size is not it");
        std::fs::write(&first, b"file").unwrap();
        assert!(
            !link(&PinnedDrafter {
                size_bytes: 4,
                ..AT_THE_END[0]
            }),
            "gpt-oss-20b's is pinned for no other place"
        );
        assert!(link(&pin));
        // Giving one back leaves the other.
        std::fs::remove_file(&first).unwrap();
        assert_eq!(std::fs::read(&end).unwrap(), b"file");
    }

    #[tokio::test]
    async fn a_guesser_nothing_here_would_use_waits_for_no_room() {
        let dir = tempfile::tempdir().unwrap();
        let (state, _, _) = SharedState::new(
            crate::config::Config::default(),
            crate::identity::Identity::generate(),
            crate::storage::db::Database::open(dir.path()).unwrap(),
            std::sync::Arc::new(tokio::sync::Mutex::new(
                crate::inference::executor::ModelExecutor::new(),
            )),
            None,
        );
        let model = ModelId("gone-from-here".into());
        let waiting = |file: &'static str| {
            state
                .models
                .guesser_room
                .insert((model.clone(), file), 1 << 20);
        };
        waiting(crate::inference::split::TOKEN_TABLE_FILE);
        token_table_beside(&state, &model, false).await;
        assert!(state.models.guesser_room.is_empty(), "its drafter is gone");
        waiting(crate::inference::split::TOKEN_TABLE_FILE);
        drop_what_waits_for_a_model_gone(&state, &[]);
        assert!(state.models.guesser_room.is_empty(), "its model is gone");
    }

    /// Every pin names a file of a checkable size and a whole SHA-256, under
    /// the size a user is asked to hold, and no two pins claim one target.
    #[test]
    fn every_pin_is_checkable_and_names_one_target() {
        for (pins, p) in [PINNED, HELPERS, AT_THE_END]
            .into_iter()
            .flat_map(|t| t.iter().map(move |p| (t, p)))
        {
            assert!(
                p.size_bytes > 0 && p.size_bytes <= MOST_DRAFTER_BYTES,
                "{p:?}"
            );
            let sha = hex::decode(p.sha256).expect("hex");
            assert_eq!(sha.len(), 32, "{p:?}");
            assert!(p.file.ends_with(".gguf"), "{p:?}");
            let same = pins
                .iter()
                .filter(|q| {
                    folded(q.target_name) == folded(p.target_name)
                        && q.target_architecture == p.target_architecture
                })
                .count();
            assert_eq!(same, 1, "{p:?}");
        }
    }

    /// A computer that holds a file too large for its model's cards gets the smaller one that took
    /// its place, and no other file on a disk is fetched again.
    #[test]
    fn a_drafter_too_large_for_its_models_cards_is_replaced() {
        let p = pinned_for(PINNED, Some("Qwen3.5 9B"), "qwen35", 4096).expect("the 9B's");
        assert!(outgrown(p, 1_383_767_744));
        assert!(!outgrown(p, p.size_bytes), "the pinned file itself");
        assert!(!outgrown(p, 5), "a file the user put there");
        let other = pinned_for(PINNED, Some("Ornith 1.5 9B"), "qwen35", 4096).expect("Ornith's");
        assert!(!outgrown(other, 1_383_767_744));
        for (target, bytes) in OUTGROWN {
            let now = (PINNED.iter().find(|p| p.target_name == *target)).expect("a pin");
            assert!(
                now.size_bytes < *bytes,
                "{target}: replaced by a smaller one"
            );
        }
    }

    /// The two models of three-valued weights find the drafters made for them by their files'
    /// names, in any packing; the 2B, which has none, and the models they came from do not.
    #[test]
    fn the_ternary_bonsai_models_find_their_own_drafters() {
        let p = pinned_for(PINNED, Some("Ternary-Bonsai-2-9B"), "qwen35", 4096).expect("the 9B");
        assert!(p.file.starts_with("Ternary-Bonsai-2-9B-DFlash2"));
        let p = pinned_for(PINNED, Some("Ternary-Bonsai-2.5-27B"), "qwen35", 5120).expect("27B");
        assert!(p.file.starts_with("Bonsai25-DFlash2"));
        assert_eq!(
            pinned_for(PINNED, Some("Ternary-Bonsai-2-2B"), "qwen35", 2048),
            None
        );
        let q = pinned_for(PINNED, Some("Qwen3.5-9B"), "qwen35", 4096).expect("unsloth's 9B");
        assert_eq!(q.repo, "Anbeeld/Qwen3.5-9B-DFlash-GGUF");
    }

    /// A fine-tune whose name says nothing, or something else, takes the drafter of the model it
    /// kept the shape of; of several the one its name or file speaks of, then the one most are made
    /// from. Another model of the same width, or one of turned weights, takes none.
    #[test]
    fn a_fine_tune_takes_the_drafter_of_the_model_it_kept_the_shape_of() {
        let found = |pins, id: &str, name: Option<&str>, arch: &str, shape: (usize, usize, f32)| {
            let (embedding_length, block_count, rope_freq_base) = shape;
            let meta = crate::inference::split::GgufTensorMeta {
                model_name: name.map(str::to_string),
                architecture: arch.into(),
                embedding_length,
                block_count,
                rope_freq_base,
                ..crate::model::auto_manage::test_support::header()
            };
            let id = ModelId(id.into());
            let turned = crate::inference::split::GgufTensorMeta {
                turned: true,
                ..meta.clone()
            };
            assert_eq!(of_the_same_shape(pins, &id, &turned), None, "{id:?}");
            pinned_for_header(pins, &id, &meta).map(|p| p.target_name)
        };
        let (nine, big, moe) = ((4096, 32, 1e7), (5120, 64, 1e7), (2048, 40, 1e7));
        // Names as the headers hold them (read 2027-01-02).
        for (id, name, arch, shape, base) in [
            ("nyx-rp-9b-v2", Some("Model"), "qwen35", nine, "Qwen3.5 9B"),
            (
                "deepseek-v4.1-flash-1017-distill-qwen-9b-q4-k-m",
                Some("DeepSeek V4 Flash 1017 Distill Qwen 9B"),
                "qwen35",
                nine,
                "Qwen3.5 9B",
            ),
            // A bare number is a version, not a sign of Ternary Bonsai 2 9B.
            ("a-9b-2", Some("Writer 2 9B"), "qwen35", nine, "Qwen3.5 9B"),
            (
                "cyber",
                Some("Cyber Ornith 1.5 9B OBLITERATED"),
                "qwen35",
                nine,
                "Ornith 1.5 9B",
            ),
            ("x", Some("Merged_Bf16"), "qwen35", big, "Qwen3.8 27B"),
            (
                "coder-qwen3.6-27b-q4-k-m",
                Some("Merged_Bf16"),
                "qwen35",
                big,
                "Qwen3.6 27B",
            ),
            ("y", None, "qwen35moe", moe, "Qwen3.6 35B A3B"),
        ] {
            for pins in [PINNED, AT_THE_END] {
                assert_eq!(found(pins, id, name, arch, shape), Some(base), "{id}");
            }
        }
        let qwen4 = found(PINNED, "z", Some("Merged_Bf16"), "qwen4exp", moe);
        assert_eq!(qwen4, Some("Qwen4 35B A3B"));
        let gemma = ("gemma4", (3840, 48, 1e6));
        for pins in [PINNED, HELPERS] {
            let helped = found(pins, "mouse", Some("Out_V10_Final"), gemma.0, gemma.1);
            assert_eq!(helped, Some("Gemma 4 12B It"));
        }
        // Mistral 7B is Llama 3.1 8B's width and layers, and another model.
        let llama = |rope| found(PINNED, "m", Some("Merged"), "llama", (4096, 32, rope));
        assert_eq!(llama(5e5), Some("Meta Llama 3.1 8B Instruct"));
        assert_eq!(llama(1e6), None);
        assert_eq!(llama(1e4), None);
        for other in [(4096, 31, 1e7), (4096, 36, 1e7), (2560, 31, 1e7)] {
            assert_eq!(found(PINNED, "o", Some("Merged"), "qwen35", other), None);
        }
        // Each pin finds itself by the shape written in it.
        for pins in [PINNED, HELPERS, AT_THE_END] {
            for p in pins {
                let shape = (p.target_width, p.target_blocks, p.target_rope as f32);
                let name = Some(p.target_name);
                let it = found(pins, "its-own", name, p.target_architecture, shape);
                assert_eq!(it, Some(p.target_name));
            }
        }
    }

    /// Two uploads' spellings of one model find its drafter; by NAME a fine-tune, a
    /// model of another width or architecture finds none.
    #[test]
    fn a_drafter_is_found_by_the_targets_name_and_shape() {
        let p = pinned_for(PINNED, Some("Qwen3.5-9B"), "qwen35", 4096).expect("unsloth's 9B");
        assert_eq!(p.repo, "Anbeeld/Qwen3.5-9B-DFlash-GGUF");
        assert_eq!(
            pinned_for(PINNED, Some("Qwen3.5 9B"), "qwen35", 4096),
            Some(p)
        );
        let moe =
            pinned_for(PINNED, Some("Qwen3.6 35B A3B"), "qwen35moe", 2048).expect("bartowski's");
        assert_eq!(moe.size_bytes, 421_060_320);
        assert_eq!(
            pinned_for(PINNED, Some("Ornith-1.5-122B"), "qwen35moe", 3072),
            None
        );
        for name in [
            "Ornith-1.5-35B",
            "Ornith-1.5-35B-A3B",
            "Ornith 1.5 35B A3B Uncensored",
        ] {
            let found = pinned_for(PINNED, Some(name), "qwen35moe", 2048);
            assert_eq!(found.map(|p| p.file), Some(ORNITH_15_35B.file), "{name}");
        }
        for name in ["Inkling 2 Mini", "Huihui Inkling 2 Mini Abliterated"] {
            let found = pinned_for(PINNED, Some(name), "inkling2_loop", 2304);
            assert_eq!(found, Some(&INKLING_2_MINI), "{name}");
        }
        // Ornith 1.5 9B, as its makers and those who took its refusals out name it.
        for name in [
            "Ornith-1.5-9B",
            "Ornith 1.5 9B Uncensored",
            "Huihui Ornith 1.5 9B Abliterated v2",
            "Ornith-1.5-9B-Uncensored-HauhauCS-Aggressive",
        ] {
            for pins in [PINNED, AT_THE_END] {
                assert_eq!(
                    pinned_for(pins, Some(name), "qwen35", 4096),
                    Some(&ORNITH_15_9B)
                );
            }
        }
        assert_eq!(
            pinned_for(
                PINNED,
                Some("Cyber Ornith 1.5 9B OBLITERATED"),
                "qwen35",
                4096
            ),
            None
        );
        assert_eq!(pinned_for(PINNED, Some("Uncensored"), "qwen35", 4096), None);
        // By its id where the header holds no name, or one of its own.
        for (id, header_name, architecture, width, sha256) in [
            (
                "muse-glimmer-1.5-30b-uncensored-q4-k-m",
                None,
                "muse-glimmer",
                6656,
                MUSE_GLIMMER_15_30B.sha256,
            ),
            (
                "ornith-1.5-9b-q4-k-m",
                Some("Abl 9b"),
                "qwen35",
                4096,
                ORNITH_15_9B.sha256,
            ),
            ("qwen3-8b-ud-q4-k-xl", None, "qwen3", 4096, QWEN3_8B.sha256),
            (
                "qwen3-1.7b-q8-0",
                Some("Qwen3 1.7B Instruct"),
                "qwen3",
                2048,
                QWEN3_17B.sha256,
            ),
            (
                "qwen3.5-2b-q8-0",
                Some("Qwen3.5-2B"),
                "qwen35",
                2048,
                QWEN35_2B.sha256,
            ),
        ] {
            let id = ModelId(id.into());
            let found = pinned_for_model(PINNED, &id, header_name, architecture, width);
            assert_eq!(found.map(|p| p.sha256), Some(sha256), "{id:?}");
        }
        assert_eq!(
            pinned_for(PINNED, Some("Qwen3.6 35B A3B"), "qwen35", 2048),
            None
        );
        assert_eq!(pinned_for(PINNED, Some("Qwen3.5 9B"), "qwen35", 2560), None);
        assert_eq!(pinned_for(PINNED, None, "qwen35", 4096), None);
        // Qwen3.8-27B's DFlash 2, by the name bartowski's upload carries.
        let q38 =
            pinned_for(PINNED, Some("Qwen3.8 27B"), "qwen35", 5120).expect("the 27B's DFlash 2");
        assert_eq!(q38.repo, "z-lab/Qwen3.8-27B-DFlash2-GGUF");
        assert!(
            q38.size_bytes < 1_200_000_000,
            "its Q4_K_M: the Q8_0 takes 913 MB more beside the model for 2% more words a check"
        );
        for pins in [PINNED, AT_THE_END] {
            let p = pinned_for(pins, Some("Qwen3.8-27B"), "qwen35", 5120);
            assert_eq!(p, Some(q38));
        }
        assert_eq!(
            pinned_for(PINNED, Some("Qwen3.5 27B"), "qwen35", 5120),
            None
        );
        // Qwen3 14B: Qwen's own upload carries a name of its own.
        for name in ["Qwen3 14B Awq Compatible Instruct", "Qwen3-14B"] {
            for pins in [PINNED, AT_THE_END] {
                let p = pinned_for(pins, Some(name), "qwen3", 5120).expect(name);
                assert_eq!(p.repo, "oneiron-dev/Qwen3-14B-DFlash2-GGUF");
            }
        }
        for name in [
            "Qwen3 8B Awq Compatible Instruct",
            "Qwen3-8B",
            "Qwen3 8B Abliterated",
        ] {
            for pins in [PINNED, AT_THE_END] {
                assert_eq!(pinned_for(pins, Some(name), "qwen3", 4096), Some(&QWEN3_8B));
            }
        }
        for name in ["Qwen3 4B Instruct Awq", "Qwen3-4B"] {
            let p = pinned_for(PINNED, Some(name), "qwen3", 2560).expect(name);
            assert_eq!(p.sha256, QWEN3_4B.sha256);
        }
        assert_eq!(
            pinned_for(PINNED, Some("Qwen3-4B-Thinking-2507"), "qwen3", 2560),
            None
        );
        // Gemma 4, as bartowski's and Google's uploads name it.
        for pins in [PINNED, AT_THE_END] {
            let muse = pinned_for(pins, Some("Muse-Glimmer-1.5-30B"), "muse-glimmer", 6656);
            assert_eq!(muse.map(|p| p.file), Some(MUSE_GLIMMER_15_30B.file));
            // The names in the headers of the five most downloaded uploads that
            // run here, the quantisation in some of them left out.
            for name in [
                "Muse Glimmer 1.5 30B INT4 (Q4_K)",
                "Muse-Glimmer-1.5-30B-INT4 Q4_K",
                "Muse-Glimmer-1.5-30B-Uncensored",
                "Muse Glimmer 1.5 30B GSQ-RCO",
            ] {
                let found = pinned_for(pins, Some(name), "muse-glimmer", 6656);
                assert_eq!(
                    found.map(|p| p.sha256),
                    Some(MUSE_GLIMMER_15_30B.sha256),
                    "{name}"
                );
            }
            // A fine-tune's own word is no quantisation.
            assert_eq!(
                pinned_for(
                    pins,
                    Some("Muse-Glimmer-1.5-30B-Storyteller-Q4_K_M"),
                    "muse-glimmer",
                    6656
                ),
                None
            );
            // The first Muse Glimmer has a drafter of its own, trained apart.
            assert_eq!(
                pinned_for(pins, Some("Muse-Glimmer-30B"), "muse-glimmer", 6656),
                None
            );
        }
        let g = pinned_for(PINNED, Some("Gemma 4 12B It"), "gemma4", 3840).expect("the 12B");
        assert_eq!(g.repo, "Anbeeld/gemma4-12B-it-DFlash-GGUF");
        assert!(pinned_for(PINNED, Some("gemma-4-26B-A4B-it"), "gemma4", 2816).is_some());
        assert!(pinned_for(PINNED, Some("Gemma 4 31B It"), "gemma4", 5376).is_some());
        assert_eq!(
            pinned_for(PINNED, Some("Gemma 4 E4B It"), "gemma4", 2560),
            None
        );
        assert_eq!(
            pinned_for(PINNED, Some("Gemma 4 31B It"), "gemma4", 3840),
            None
        );
        // Each of the three has its own helper too, and the E4B none.
        for (name, width) in [
            ("Gemma 4 12B It", 3840),
            ("gemma-4-26B-A4B-it", 2816),
            ("Gemma 4 31B It", 5376),
        ] {
            let h = pinned_for(HELPERS, Some(name), "gemma4", width).expect(name);
            assert!(h.repo.ends_with("-assistant-GGUF"), "{h:?}");
        }
        assert_eq!(
            pinned_for(HELPERS, Some("Gemma 4 E4B It"), "gemma4", 2560),
            None
        );
        assert_eq!(
            pinned_for(HELPERS, Some("Qwen3.5 9B"), "qwen35", 4096),
            None
        );
    }

    /// gpt-oss-20b by its header's name, and never its larger sibling. Fetched where a split of it can end, whether or not part 0 is there, on a
    /// computer without a card too where its models' memory has the room.
    #[test]
    fn a_drafter_for_a_models_end_is_fetched_where_a_split_can_end() {
        let p = pinned_for(AT_THE_END, Some("Gpt-Oss-20B"), "gpt-oss", 2880).expect("the 20B");
        assert_eq!(p.repo, "EntityDeletr/gpt-oss-20b-DFlash-GGUF");
        assert_eq!(
            pinned_for(AT_THE_END, Some("gpt-oss-120b"), "gpt-oss", 2880),
            None
        );
        assert_eq!(
            pinned_for(PINNED, Some("gpt-oss-20b"), "gpt-oss", 2880),
            None,
            "not beside a whole model"
        );
        let mut manifest = crate::model::registry::servability_tests::manifest("gpt-oss", 4, 8);
        let ranges = [(0, 3), (3, 5), (5, 7), (7, 8)];
        for (shard, range) in manifest.shards.iter_mut().zip(ranges) {
            shard.layer_range = range;
        }
        assert_eq!(
            Guesser::AtTheEnd.reads(&manifest, false),
            [2, 3],
            "layers 5 to 7"
        );
        assert!(Guesser::AtTheEnd.attaches(true, 24, |_| false));
        assert!(Guesser::AtTheEnd.attaches(false, 24, |_| false));
        assert!(
            fits_the_models_memory(None, &QWEN36_27B),
            "a card's load weighs it"
        );
        assert!(
            fits_the_models_memory(Some(2_240), &QWEN36_35B),
            "401 MB of 2.2 GB"
        );
        assert!(
            !fits_the_models_memory(Some(4_542), &QWEN36_27B),
            "1.8 GB of 4.4"
        );
        assert!(!fits_the_models_memory(Some(0), &QWEN35_4B));
    }

    /// The table comes once the drafter has, unless a part here holds it, and goes with either.
    #[test]
    fn the_token_table_follows_the_drafter_and_gives_way_to_the_models_own_part() {
        assert_eq!(table_step(true, false, false, false), Table::Fetch);
        assert_eq!(table_step(true, false, false, true), Table::Leave);
        assert_eq!(table_step(true, false, true, false), Table::Leave);
        assert_eq!(table_step(true, true, false, false), Table::Leave);
        assert_eq!(table_step(true, true, true, false), Table::GiveBack);
        assert_eq!(table_step(false, false, true, false), Table::GiveBack);
        assert_eq!(table_step(false, false, false, false), Table::Leave);
    }

    #[test]
    fn a_drafter_is_fetched_only_beside_both_ends_and_given_back_when_they_go() {
        let p = &PINNED[0];
        assert_eq!(
            step_for(Some(p), Ends::Held, false, false, true),
            Step::Fetch(p)
        );
        assert_eq!(
            step_for(Some(p), Ends::Held, false, true, true),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Held, true, false, true),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Unsure, false, false, true),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Gone, false, false, true),
            Step::Nothing
        );
        // A part being fetched again, or no manifest yet, gives nothing back.
        assert_eq!(
            step_for(Some(p), Ends::Unsure, true, false, true),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Gone, true, false, true),
            Step::GiveBack
        );
        assert_eq!(
            step_for(None, Ends::Gone, true, false, true),
            Step::GiveBack
        );
        assert_eq!(
            step_for(None, Ends::Held, false, false, true),
            Step::Nothing
        );
    }

    /// Gemma 4's helper is fetched by whoever can end a split of the model — the
    /// parts of its last two layers — and goes when the last of those does. A
    /// block drafter of a tied model still asks for part 0 alone.
    #[test]
    fn the_gemma_helper_is_fetched_where_a_split_ends() {
        let mut manifest = crate::model::registry::servability_tests::manifest("gemma-4", 4, 8);
        let ranges = [(0, 3), (3, 5), (5, 7), (7, 8)];
        for (shard, range) in manifest.shards.iter_mut().zip(ranges) {
            shard.layer_range = range;
        }
        let reads = Guesser::GemmaHelper.reads(&manifest, true);
        assert_eq!(reads, [2, 3], "layers 6 and 7");
        assert_eq!(Guesser::Block.reads(&manifest, true), [0, 0]);
        let stand = |held: &[u32]| where_they_stand(&reads, held, || held.to_vec());
        assert_eq!(stand(&[0, 1, 2, 3]), Ends::Held, "the whole model");
        assert_eq!(stand(&[2, 3]), Ends::Held, "the end of a split");
        assert_eq!(stand(&[1, 3]), Ends::Unsure, "one layer short");
        assert_eq!(stand(&[0, 1]), Ends::Gone, "the split's other computer");
    }

    /// A tied model's head is its token table, in part 0: a node holding part
    /// 0 holds both ends a drafter attaches beside. An untied one's is in its
    /// head part.
    #[test]
    fn a_tied_models_drafter_needs_only_its_first_part() {
        assert_eq!(head_part_for_the_drafter(15, true), 0);
        assert_eq!(
            head_part_for_the_drafter(15, false),
            crate::inference::shard_layout::head_part(15)
        );
        assert_ne!(head_part_for_the_drafter(15, false), 0);
    }

    /// Where no load here attaches it, a drafter is never fetched, and one on
    /// disk goes — beside both ends only; a model whose ends left goes as before.
    #[test]
    fn a_drafter_no_load_here_attaches_is_not_fetched_and_goes() {
        let p = &PINNED[0];
        assert_eq!(
            step_for(Some(p), Ends::Held, false, false, false),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Held, true, false, false),
            Step::NotUsedHere
        );
        assert_eq!(
            step_for(Some(p), Ends::Unsure, true, false, false),
            Step::Nothing
        );
        assert_eq!(
            step_for(Some(p), Ends::Gone, true, false, false),
            Step::GiveBack
        );
    }

    /// A processor-only computer attaches no drafter beside a file that
    /// carries ONE guess head in the loader's shape, and does beside a file
    /// with none (an upload that left it out, #431) or two.
    #[test]
    fn a_processor_only_computer_attaches_no_drafter_beside_the_files_own_head() {
        let head = [
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "attn_norm.weight",
            "post_attention_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
        ];
        let names_with = |blocks: &[usize]| -> std::collections::HashSet<String> {
            blocks
                .iter()
                .flat_map(|b| head.iter().map(move |t| format!("blk.{b}.{t}")))
                .collect()
        };
        let attaches = |to_a_card: bool, names: &std::collections::HashSet<String>| {
            attaches_here(to_a_card, 32, |n| names.contains(n))
        };
        let with_head = names_with(&[32]);
        assert!(!attaches(false, &with_head), "the head writes faster here");
        assert!(attaches(true, &with_head), "a card attaches it");
        assert!(attaches(false, &names_with(&[])), "no head of its own");
        assert!(
            attaches(false, &names_with(&[32, 33])),
            "two blocks are not one head"
        );
        let mut odd = names_with(&[32]);
        odd.insert("blk.32.nextn.embed_tokens.weight".into());
        assert!(attaches(false, &odd), "a head the loader does not run");
    }
}
