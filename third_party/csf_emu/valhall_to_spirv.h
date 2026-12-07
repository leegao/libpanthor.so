#ifndef VALHALL_TO_SPIRV_H
#define VALHALL_TO_SPIRV_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Valhall 64-bit compute instruction opcodes recognized by the in-process
 * Valhall-to-SPIR-V JIT translator (bits [56:48] of each 64-bit Valhall word).
 */
enum valhall_jit_op {
	VH_OP_LOAD_I32     = 0x062U, /* dst = ssbo[in_binding][gid] */
	VH_OP_STORE_I32    = 0x063U, /* ssbo[out_binding][gid] = reg[src0] */
	VH_OP_MOV_IMM_I32  = 0x091U, /* dst = imm32 (bits [31:0]) */
	VH_OP_IADD_I32     = 0x0A0U, /* dst = reg[src0] + reg[src1] */
	VH_OP_ISUB_I32     = 0x0A1U, /* dst = reg[src0] - reg[src1] */
	VH_OP_IMUL_I32     = 0x0A2U, /* dst = reg[src0] * reg[src1] */
	VH_OP_IAND_I32     = 0x0A3U, /* dst = reg[src0] & reg[src1] */
	VH_OP_IOR_I32      = 0x0A4U, /* dst = reg[src0] | reg[src1] */
	VH_OP_IXOR_I32     = 0x0A5U, /* dst = reg[src0] ^ reg[src1] */
	VH_OP_LSHIFT_I32   = 0x0A6U, /* dst = reg[src0] << reg[src1] */
	VH_OP_RSHIFT_I32   = 0x0A7U, /* dst = reg[src0] >> reg[src1] */
	VH_OP_IMAD_I32     = 0x0A8U, /* dst = reg[src0] * reg[src1] + reg[src2] */
	VH_OP_IADD_IMM_I32 = 0x110U, /* dst = reg[src0] + imm16 (bits [23:8]) */
	VH_OP_IMUL_IMM_I32 = 0x111U, /* dst = reg[src0] * imm16 (bits [23:8]) */
};

/* Helper to encode a 64-bit Valhall compute instruction for tests/tools */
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
};

/*
 * Translate a 64-bit Valhall compute shader binary into a spec-compliant
 * Vulkan 1.0 SPIR-V binary targeting `num_buffers` storage buffers
 * (1 = in-place binding 0; >=2 = binding 0 input, binding 1 output).
 *
 * Caller frees `out->words` with `free()`.
 * Returns 0 on success, -ENOTSUP if no translatable store/compute ops found,
 * or negative errno on error.
 */
int valhall_to_spirv_translate(const uint8_t *valhall_code,
			       size_t max_bytes,
			       uint32_t num_buffers,
			       struct valhall_to_spirv_result *out);

void valhall_to_spirv_free(struct valhall_to_spirv_result *res);

#ifdef __cplusplus
}
#endif

#endif /* VALHALL_TO_SPIRV_H */
