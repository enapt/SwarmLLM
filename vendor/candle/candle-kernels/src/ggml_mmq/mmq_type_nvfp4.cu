// SwarmLLM: llama.cpp's MMQ kernels for GGML_TYPE_NVFP4 (Inkling 2's experts,
// FUTURE_WORK #390), one translation unit per type as llama.cpp's
// template-instances/mmq-instance-*.cu are (see swarm_mmq.cuh). The activation
// stays 8-bit, as for MXFP4: the native FP4 variant is Blackwell only.
#include "swarm_mmq.cuh"

namespace swarm_ggml {
SWARM_MMQ_DECL(GGML_TYPE_NVFP4);
}
