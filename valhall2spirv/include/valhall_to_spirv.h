#ifndef VALHALL_TO_SPIRV_H
#define VALHALL_TO_SPIRV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VALHALL2SPIRV_ABI_VERSION 1U

/*
 * Valhall 64-bit instruction opcodes recognized by the default in-process
 * Valhall-to-SPIR-V JIT translator (bits [56:48] of each 64-bit word).
 */
enum valhall_jit_op {
	VH_OP_VALHALL_BLEND      = 0x05CU, /* Real Valhall BLEND fragment epilogue */
	VH_OP_VALHALL_LEA_BUF    = 0x05EU, /* Real Valhall LEA_BUF_IMM */
	VH_OP_VALHALL_STORE_I32  = 0x061U, /* Real Valhall STORE (staging reg in [45:40]) */
	VH_OP_LOAD_I32     = 0x062U, /* dst = ssbo[in_binding][gid] */
	VH_OP_STORE_I32    = 0x063U, /* ssbo[out_binding][gid] = reg[src0] */
	VH_OP_MOV_IMM_I32  = 0x091U, /* dst = imm32 (bits [31:0]) */
	VH_OP_MOV_F32      = 0x092U, /* dst = f32 bit-pattern (bits [31:0]) */
	VH_OP_IADD_I32     = 0x0A0U, /* dst = reg[src0] + reg[src1] */
	VH_OP_ISUB_I32     = 0x0A1U, /* dst = reg[src0] - reg[src1] */
	VH_OP_IMUL_I32     = 0x0A2U, /* dst = reg[src0] * reg[src1] */
	VH_OP_IAND_I32     = 0x0A3U, /* dst = reg[src0] & reg[src1] */
	VH_OP_IOR_I32      = 0x0A4U, /* dst = reg[src0] | reg[src1] */
	VH_OP_IXOR_I32     = 0x0A5U, /* dst = reg[src0] ^ reg[src1] */
	VH_OP_LSHIFT_I32   = 0x0A6U, /* dst = reg[src0] << reg[src1] */
	VH_OP_RSHIFT_I32   = 0x0A7U, /* dst = reg[src0] >> reg[src1] */
	VH_OP_IMAD_I32     = 0x0A8U, /* dst = reg[src0] * reg[src1] + reg[src2] */
	VH_OP_FADD_F32     = 0x0B0U, /* dst = f32(src0) + f32(src1) */
	VH_OP_FSUB_F32     = 0x0B1U, /* dst = f32(src0) - f32(src1) */
	VH_OP_FMUL_F32     = 0x0B2U, /* dst = f32(src0) * f32(src1) */
	VH_OP_FMA_F32      = 0x0B3U, /* dst = f32(src0) * f32(src1) + f32(src2) */
	VH_OP_VALHALL_LOAD_MEM   = 0x060U, /* Real Valhall LOAD.i32 (staging reg in [45:40]) */
	VH_OP_VALHALL_LOAD_I32   = 0x06BU, /* Real Valhall LD_BUFFER (staging reg in [45:40]) */
	VH_OP_VALHALL_LSHIFT_AND = 0x0B4U, /* Real Valhall LSHIFT_AND.i32 */
	VH_OP_IADD_IMM_I32 = 0x110U, /* dst = reg[src0] + imm16 (bits [23:8]) */
	VH_OP_IMUL_IMM_I32 = 0x111U, /* dst = reg[src0] * imm16 (bits [23:8]) */
};

/** Shader stage selector for valhall_to_spirv_translate_ex(). */
enum valhall_spirv_stage {
	VH_STAGE_COMPUTE  = 0U,
	VH_STAGE_VERTEX   = 1U,
	VH_STAGE_FRAGMENT = 2U,
	VH_STAGE_BLEND    = 3U,
};

/** Extended translation options for compute, vertex, fragment, blend, and BDA hooks. */
struct valhall_to_spirv_options {
	uint32_t stage;                 /* enum valhall_spirv_stage */
	uint32_t num_buffers;           /* Compute SRT SSBO count (1..16) */
	const uint8_t *secondary_code;  /* Optional chained IDVS varying or blend shader */
	size_t secondary_bytes;
	bool enable_bda_xlate_hook;     /* Emit Set 0 Binding 14 BDA radix + Binding 15 fault SSBO */
	uint32_t fau_word_count;
	uint32_t srt_descriptor_set;    /* DescriptorSet for SRT SSBOs (0 standalone, 1 vulkend ABI v2) */
	uint32_t bda_descriptor_set;    /* DescriptorSet for BDA/fault SSBOs (default 0) */
	uint32_t bda_radix_binding;     /* Binding for BDA radix SSBO (0 -> default 14) */
	uint32_t fault_fb_binding;      /* Binding for Fault Feedback SSBO (0 -> default 15) */
};

static inline uint64_t valhall_encode_insn(uint32_t op, uint32_t dst,
					   uint32_t src0, uint32_t src1,
					   uint32_t src2, bool is_end)
{
	uint64_t flow = is_end ? 0xFULL : 0x0ULL;
	return (flow << 59) |
	       ((uint64_t)(op & 0x1FFU) << 48) |
	       ((uint64_t)(dst & 0x3FU) << 40) |
	       ((uint64_t)(src2 & 0xFFU) << 16) |
	       ((uint64_t)(src1 & 0xFFU) << 8) |
	       (uint64_t)(src0 & 0xFFU);
}

static inline uint64_t valhall_encode_imm32(uint32_t op, uint32_t dst,
					    uint32_t imm32, bool is_end)
{
	uint64_t flow = is_end ? 0xFULL : 0x0ULL;
	return (flow << 59) |
	       ((uint64_t)(op & 0x1FFU) << 48) |
	       ((uint64_t)(dst & 0x3FU) << 40) |
	       (uint64_t)imm32;
}

static inline uint64_t valhall_encode_f32_imm(uint32_t dst, float val, bool is_end)
{
	uint32_t bits = 0;
	memcpy(&bits, &val, sizeof(bits));
	return valhall_encode_imm32(VH_OP_MOV_F32, dst, bits, is_end);
}

static inline uint64_t valhall_encode_alu_imm16(uint32_t op, uint32_t dst,
						uint32_t src0, uint16_t imm16,
						bool is_end)
{
	uint64_t flow = is_end ? 0xFULL : 0x0ULL;
	return (flow << 59) |
	       ((uint64_t)(op & 0x1FFU) << 48) |
	       ((uint64_t)(dst & 0x3FU) << 40) |
	       ((uint64_t)imm16 << 8) |
	       (uint64_t)(src0 & 0xFFU);
}

struct valhall_to_spirv_result {
	uint32_t *words;
	size_t word_count;
	uint32_t translated_insns;
	bool saw_store;
	bool uses_bda;
	bool chained_secondary;
	uint32_t first_unsupported_op;
	uint32_t fault_pc_offset;
};

/*
 * Pluggable backend callback signature so an external valhall2spirv project
 * can override translation either at CMake configure time (-DVALHALL2SPIRV_DIR)
 * or dynamically at runtime via valhall_to_spirv_set_backend().
 */
typedef int (*valhall_to_spirv_translate_fn)(const uint8_t *valhall_code,
					     size_t max_bytes,
					     uint32_t num_buffers,
					     struct valhall_to_spirv_result *out);

void valhall_to_spirv_set_backend(valhall_to_spirv_translate_fn fn);
const char *valhall_to_spirv_backend_name(void);

int valhall_to_spirv_translate(const uint8_t *valhall_code,
			       size_t max_bytes,
			       uint32_t num_buffers,
			       struct valhall_to_spirv_result *out);

/** Stage-aware translator supporting compute, vertex, fragment, blend, and BDA hooks. */
int valhall_to_spirv_translate_ex(const uint8_t *valhall_code,
				  size_t max_bytes,
				  const struct valhall_to_spirv_options *opts,
				  struct valhall_to_spirv_result *out);

void valhall_to_spirv_free(struct valhall_to_spirv_result *res);

#ifdef __cplusplus
}
#endif

#endif /* VALHALL_TO_SPIRV_H */
