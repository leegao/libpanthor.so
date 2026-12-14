#include "valhall_to_spirv.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

/* SPIR-V 1.0 / 1.5 opcodes & constants */
#define SPV_MAGIC               0x07230203U
#define SPV_VERSION_1_0         0x00010000U
#define SPV_VERSION_1_5         0x00010500U
#define SPV_OP_CAPABILITY       17U
#define SPV_OP_MEMORY_MODEL     14U
#define SPV_OP_ENTRY_POINT      15U
#define SPV_OP_EXECUTION_MODE   16U
#define SPV_OP_DECORATE         71U
#define SPV_OP_MEMBER_DECORATE  72U
#define SPV_OP_TYPE_VOID        19U
#define SPV_OP_TYPE_BOOL        20U
#define SPV_OP_TYPE_INT         21U
#define SPV_OP_TYPE_FLOAT       22U
#define SPV_OP_TYPE_VECTOR      23U
#define SPV_OP_TYPE_RUNTIME_ARR 29U
#define SPV_OP_TYPE_STRUCT      30U
#define SPV_OP_TYPE_POINTER     32U
#define SPV_OP_TYPE_FUNCTION    33U
#define SPV_OP_CONSTANT         43U
#define SPV_OP_FUNCTION         54U
#define SPV_OP_FUNCTION_END     56U
#define SPV_OP_VARIABLE         59U
#define SPV_OP_LOAD             61U
#define SPV_OP_STORE            62U
#define SPV_OP_ACCESS_CHAIN     65U
#define SPV_OP_COMPOSITE_CONSTR 80U
#define SPV_OP_BITCAST          124U
#define SPV_OP_IADD             128U
#define SPV_OP_FADD             129U
#define SPV_OP_ISUB             130U
#define SPV_OP_FSUB             131U
#define SPV_OP_IMUL             132U
#define SPV_OP_FMUL             133U
#define SPV_OP_IEQUAL           170U
#define SPV_OP_SHIFT_RIGHT_LOG  194U
#define SPV_OP_SHIFT_LEFT_LOG   196U
#define SPV_OP_BITWISE_OR       197U
#define SPV_OP_BITWISE_XOR      198U
#define SPV_OP_BITWISE_AND      199U
#define SPV_OP_SELECTION_MERGE  247U
#define SPV_OP_LABEL            248U
#define SPV_OP_BRANCH           249U
#define SPV_OP_BRANCH_COND      250U
#define SPV_OP_RETURN           253U

#define SPV_WORD(op, count) ((((uint32_t)(count)) << 16) | ((uint32_t)(op) & 0xFFFFU))

static valhall_to_spirv_translate_fn g_custom_backend = NULL;

void valhall_to_spirv_set_backend(valhall_to_spirv_translate_fn fn)
{
	g_custom_backend = fn;
}

const char *valhall_to_spirv_backend_name(void)
{
	return g_custom_backend ? "external-callback" : "builtin-valhall2spirv-v1";
}

struct spv_buf {
	uint32_t *data;
	size_t len;
	size_t cap;
	bool oom;
};

static void spv_push(struct spv_buf *b, uint32_t w)
{
	if (b->oom)
		return;
	if (b->len >= b->cap) {
		size_t ncap = b->cap ? b->cap * 2U : 256U;
		uint32_t *nd = (uint32_t *)realloc(b->data, ncap * sizeof(uint32_t));
		if (!nd) {
			b->oom = true;
			return;
		}
		b->data = nd;
		b->cap = ncap;
	}
	b->data[b->len++] = w;
}

static void spv_emit2(struct spv_buf *b, uint32_t op, uint32_t a)
{
	spv_push(b, SPV_WORD(op, 2));
	spv_push(b, a);
}

static void spv_emit3(struct spv_buf *b, uint32_t op, uint32_t a, uint32_t c)
{
	spv_push(b, SPV_WORD(op, 3));
	spv_push(b, a);
	spv_push(b, c);
}

static void spv_emit4(struct spv_buf *b, uint32_t op, uint32_t a, uint32_t c, uint32_t d)
{
	spv_push(b, SPV_WORD(op, 4));
	spv_push(b, a);
	spv_push(b, c);
	spv_push(b, d);
}

static void spv_emit5(struct spv_buf *b, uint32_t op, uint32_t a, uint32_t c, uint32_t d, uint32_t e)
{
	spv_push(b, SPV_WORD(op, 5));
	spv_push(b, a);
	spv_push(b, c);
	spv_push(b, d);
	spv_push(b, e);
}

static void spv_emit6(struct spv_buf *b, uint32_t op, uint32_t a, uint32_t c, uint32_t d, uint32_t e, uint32_t f)
{
	spv_push(b, SPV_WORD(op, 6));
	spv_push(b, a);
	spv_push(b, c);
	spv_push(b, d);
	spv_push(b, e);
	spv_push(b, f);
}

static void spv_emit7(struct spv_buf *b, uint32_t op, uint32_t a, uint32_t c,
		      uint32_t d, uint32_t e, uint32_t f, uint32_t g)
{
	spv_push(b, SPV_WORD(op, 7));
	spv_push(b, a);
	spv_push(b, c);
	spv_push(b, d);
	spv_push(b, e);
	spv_push(b, f);
	spv_push(b, g);
}

/* Fixed SPIR-V IDs shared by compute preamble (keeps BUF0=5, BUF1=6 for v2s ABI) */
enum {
	ID_MAIN             = 1,
	ID_GL_GID_VAR       = 2,
	ID_RUNTIME_ARR_UINT = 3,
	ID_BUF_STRUCT       = 4,
	ID_BUF0_VAR         = 5,
	ID_BUF1_VAR         = 6,
	ID_VOID             = 7,
	ID_FN_VOID          = 8,
	ID_UINT             = 9,
	ID_FLOAT            = 10,
	ID_V3UINT           = 11,
	ID_PTR_INPUT_V3UINT = 12,
	ID_PTR_INPUT_UINT   = 13,
	ID_PTR_UNIFORM_BUF  = 14,
	ID_PTR_UNIFORM_UINT = 15,
	ID_CONST_0          = 16,
	ID_ENTRY_LABEL      = 17,
	ID_GID_PTR          = 18,
	ID_GID_VAL          = 19,
	ID_BOOL             = 20,
	ID_BDA_RADIX_VAR    = 21,
	ID_FAULT_FB_VAR     = 22,
	ID_CONST_1          = 23,
	ID_CONST_2          = 24,
	ID_CONST_12         = 25,
	ID_CONST_1023       = 26,
	ID_FIRST_DYNAMIC    = 27,
};

#define MAX_DYN_CONSTS 64U
struct const_entry {
	uint32_t val;
	uint32_t id;
};

static uint32_t intern_u32_const(struct const_entry *pool, uint32_t *pool_len,
				 uint32_t *next_id, uint32_t val, uint32_t zero_id)
{
	if (val == 0)
		return zero_id;
	for (uint32_t i = 0; i < *pool_len; i++) {
		if (pool[i].val == val)
			return pool[i].id;
	}
	if (*pool_len >= MAX_DYN_CONSTS)
		return zero_id;
	uint32_t id = (*next_id)++;
	pool[*pool_len].val = val;
	pool[*pool_len].id = id;
	(*pool_len)++;
	return id;
}

/*
 * Emits ALU/MOV Valhall instructions into `body`, updating `reg_ssa[0..63]`.
 * Returns true if the opcode was handled as an ALU/MOV instruction.
 */
static bool emit_valhall_alu_insn(struct spv_buf *body,
				  struct const_entry *consts, uint32_t *const_count,
				  uint32_t *next_id, uint32_t *reg_ssa,
				  uint32_t id_uint, uint32_t id_float, uint32_t id_zero,
				  uint64_t w, uint32_t op, uint32_t dst,
				  uint32_t src0, uint32_t src1, uint32_t src2)
{
	switch (op) {
	case VH_OP_VALHALL_LSHIFT_AND: {
		uint32_t shift_amt = (uint32_t)((w >> 16) & 0x1FU);
		uint32_t cid = intern_u32_const(consts, const_count, next_id, shift_amt, id_zero);
		uint32_t res_id = (*next_id)++;
		spv_emit5(body, SPV_OP_SHIFT_LEFT_LOG, id_uint, res_id, reg_ssa[src0], cid);
		reg_ssa[dst] = res_id;
		return true;
	}
	case VH_OP_MOV_IMM_I32:
	case VH_OP_MOV_F32: {
		uint32_t imm32 = (uint32_t)(w & 0xFFFFFFFFU);
		reg_ssa[dst] = intern_u32_const(consts, const_count, next_id, imm32, id_zero);
		return true;
	}
	case VH_OP_IADD_I32:
	case VH_OP_ISUB_I32:
	case VH_OP_IMUL_I32:
	case VH_OP_IAND_I32:
	case VH_OP_IOR_I32:
	case VH_OP_IXOR_I32:
	case VH_OP_LSHIFT_I32:
	case VH_OP_RSHIFT_I32: {
		uint32_t spv_op = SPV_OP_IADD;
		if (op == VH_OP_ISUB_I32)        spv_op = SPV_OP_ISUB;
		else if (op == VH_OP_IMUL_I32)   spv_op = SPV_OP_IMUL;
		else if (op == VH_OP_IAND_I32)   spv_op = SPV_OP_BITWISE_AND;
		else if (op == VH_OP_IOR_I32)    spv_op = SPV_OP_BITWISE_OR;
		else if (op == VH_OP_IXOR_I32)   spv_op = SPV_OP_BITWISE_XOR;
		else if (op == VH_OP_LSHIFT_I32) spv_op = SPV_OP_SHIFT_LEFT_LOG;
		else if (op == VH_OP_RSHIFT_I32) spv_op = SPV_OP_SHIFT_RIGHT_LOG;
		uint32_t res_id = (*next_id)++;
		spv_emit5(body, spv_op, id_uint, res_id, reg_ssa[src0], reg_ssa[src1]);
		reg_ssa[dst] = res_id;
		return true;
	}
	case VH_OP_IMAD_I32: {
		uint32_t mul_id = (*next_id)++;
		uint32_t add_id = (*next_id)++;
		spv_emit5(body, SPV_OP_IMUL, id_uint, mul_id, reg_ssa[src0], reg_ssa[src1]);
		spv_emit5(body, SPV_OP_IADD, id_uint, add_id, mul_id, reg_ssa[src2]);
		reg_ssa[dst] = add_id;
		return true;
	}
	case VH_OP_FADD_F32:
	case VH_OP_FSUB_F32:
	case VH_OP_FMUL_F32: {
		uint32_t f0 = (*next_id)++;
		uint32_t f1 = (*next_id)++;
		uint32_t fr = (*next_id)++;
		uint32_t ur = (*next_id)++;
		uint32_t spv_op = (op == VH_OP_FADD_F32) ? SPV_OP_FADD :
				  (op == VH_OP_FSUB_F32) ? SPV_OP_FSUB : SPV_OP_FMUL;
		spv_emit4(body, SPV_OP_BITCAST, id_float, f0, reg_ssa[src0]);
		spv_emit4(body, SPV_OP_BITCAST, id_float, f1, reg_ssa[src1]);
		spv_emit5(body, spv_op, id_float, fr, f0, f1);
		spv_emit4(body, SPV_OP_BITCAST, id_uint, ur, fr);
		reg_ssa[dst] = ur;
		return true;
	}
	case VH_OP_FMA_F32: {
		uint32_t f0 = (*next_id)++;
		uint32_t f1 = (*next_id)++;
		uint32_t f2 = (*next_id)++;
		uint32_t fm = (*next_id)++;
		uint32_t fa = (*next_id)++;
		uint32_t ur = (*next_id)++;
		spv_emit4(body, SPV_OP_BITCAST, id_float, f0, reg_ssa[src0]);
		spv_emit4(body, SPV_OP_BITCAST, id_float, f1, reg_ssa[src1]);
		spv_emit4(body, SPV_OP_BITCAST, id_float, f2, reg_ssa[src2]);
		spv_emit5(body, SPV_OP_FMUL, id_float, fm, f0, f1);
		spv_emit5(body, SPV_OP_FADD, id_float, fa, fm, f2);
		spv_emit4(body, SPV_OP_BITCAST, id_uint, ur, fa);
		reg_ssa[dst] = ur;
		return true;
	}
	case VH_OP_IADD_IMM_I32:
	case VH_OP_IMUL_IMM_I32: {
		uint32_t imm16 = (uint32_t)((w >> 8) & 0xFFFFU);
		uint32_t cid = intern_u32_const(consts, const_count, next_id, imm16, id_zero);
		uint32_t res_id = (*next_id)++;
		uint32_t spv_op = (op == VH_OP_IADD_IMM_I32) ? SPV_OP_IADD : SPV_OP_IMUL;
		spv_emit5(body, spv_op, id_uint, res_id, reg_ssa[src0], cid);
		reg_ssa[dst] = res_id;
		return true;
	}
	default:
		return false;
	}
}

/*
 * Emits a GPU-side 2-level BDA radix validation check (vulkend_xlate_bda) that
 * inspects Set 0 Binding 14 (bda_radix[]) and records MMU translation faults to
 * Set 0 Binding 15 (fault_feedback[] = {fault_flag, fault_kind, va_lo, ...}).
 */
static void emit_bda_xlate_check(struct spv_buf *body, uint32_t *next_id, uint32_t addr_id)
{
	uint32_t vpn_id    = (*next_id)++;
	uint32_t idx_id    = (*next_id)++;
	uint32_t rad_ptr   = (*next_id)++;
	uint32_t rad_entry = (*next_id)++;
	uint32_t is_unmap  = (*next_id)++;
	uint32_t lbl_fault = (*next_id)++;
	uint32_t lbl_merge = (*next_id)++;
	uint32_t fb_p0     = (*next_id)++;
	uint32_t fb_p2     = (*next_id)++;

	spv_emit5(body, SPV_OP_SHIFT_RIGHT_LOG, ID_UINT, vpn_id, addr_id, ID_CONST_12);
	spv_emit5(body, SPV_OP_BITWISE_AND, ID_UINT, idx_id, vpn_id, ID_CONST_1023);
	spv_emit6(body, SPV_OP_ACCESS_CHAIN, ID_PTR_UNIFORM_UINT, rad_ptr,
		  ID_BDA_RADIX_VAR, ID_CONST_0, idx_id);
	spv_emit4(body, SPV_OP_LOAD, ID_UINT, rad_entry, rad_ptr);
	spv_emit5(body, SPV_OP_IEQUAL, ID_BOOL, is_unmap, rad_entry, ID_CONST_0);
	spv_emit3(body, SPV_OP_SELECTION_MERGE, lbl_merge, 0U);
	spv_emit4(body, SPV_OP_BRANCH_COND, is_unmap, lbl_fault, lbl_merge);

	spv_emit2(body, SPV_OP_LABEL, lbl_fault);
	spv_emit6(body, SPV_OP_ACCESS_CHAIN, ID_PTR_UNIFORM_UINT, fb_p0,
		  ID_FAULT_FB_VAR, ID_CONST_0, ID_CONST_0);
	spv_emit3(body, SPV_OP_STORE, fb_p0, ID_CONST_1);
	spv_emit6(body, SPV_OP_ACCESS_CHAIN, ID_PTR_UNIFORM_UINT, fb_p2,
		  ID_FAULT_FB_VAR, ID_CONST_0, ID_CONST_2);
	spv_emit3(body, SPV_OP_STORE, fb_p2, addr_id);
	spv_emit2(body, SPV_OP_BRANCH, lbl_merge);

	spv_emit2(body, SPV_OP_LABEL, lbl_merge);
}

static int translate_compute_spirv(const uint8_t *valhall_code,
				   size_t max_bytes,
				   const struct valhall_to_spirv_options *opts,
				   struct valhall_to_spirv_result *out)
{
	const uint32_t num_buffers = opts ? opts->num_buffers : 2U;
	const bool enable_bda_xlate_hook = opts ? opts->enable_bda_xlate_hook : false;
	const uint32_t srt_set = opts ? opts->srt_descriptor_set : 0U;
	const uint32_t bda_set = opts ? opts->bda_descriptor_set : 0U;
	const uint32_t bda_binding = (opts && opts->bda_radix_binding != 0U) ? opts->bda_radix_binding : 14U;
	const uint32_t fault_binding = (opts && opts->fault_fb_binding != 0U) ? opts->fault_fb_binding : 15U;
	bool two_bufs = (num_buffers >= 2U);
	uint32_t first_unsupported = 0U;
	uint32_t first_unsupported_pc = 0U;
	uint32_t out_buf_var = two_bufs ? ID_BUF1_VAR : ID_BUF0_VAR;

	struct spv_buf body = { 0 };
	struct const_entry consts[MAX_DYN_CONSTS];
	uint32_t const_count = 0;
	uint32_t next_id = ID_FIRST_DYNAMIC;

	uint32_t reg_ssa[64];
	for (int i = 0; i < 64; i++)
		reg_ssa[i] = ID_CONST_0;
	reg_ssa[0] = ID_GID_VAL;

	spv_emit2(&body, SPV_OP_LABEL, ID_ENTRY_LABEL);
	spv_emit5(&body, SPV_OP_ACCESS_CHAIN, ID_PTR_INPUT_UINT, ID_GID_PTR,
		  ID_GL_GID_VAR, ID_CONST_0);
	spv_emit4(&body, SPV_OP_LOAD, ID_UINT, ID_GID_VAL, ID_GID_PTR);

	size_t max_insns = max_bytes / 8U;
	if (max_insns > 1024U) max_insns = 1024U;

	uint32_t translated = 0;
	bool saw_store = false;
	bool emitted_bda = false;

	for (size_t i = 0; i < max_insns; i++) {
		uint64_t w = 0;
		memcpy(&w, valhall_code + i * 8U, 8U);
		if (w == 0)
			break;

		uint32_t op   = (uint32_t)((w >> 48) & 0x1FFU);
		uint32_t dst  = (uint32_t)((w >> 40) & 0x3FU);
		uint32_t src0 = (uint32_t)(w & 0x3FU);
		uint32_t src1 = (uint32_t)((w >> 8) & 0x3FU);
		uint32_t src2 = (uint32_t)((w >> 16) & 0x3FU);
		uint32_t flow = (uint32_t)((w >> 59) & 0xFU);

		if (op == VH_OP_LOAD_I32 || op == VH_OP_VALHALL_LOAD_I32 || op == VH_OP_VALHALL_LOAD_MEM) {
			if (enable_bda_xlate_hook && !emitted_bda) {
				emit_bda_xlate_check(&body, &next_id, reg_ssa[src0]);
				emitted_bda = true;
			}
			uint32_t ptr_id = next_id++;
			uint32_t val_id = next_id++;
			spv_emit6(&body, SPV_OP_ACCESS_CHAIN, ID_PTR_UNIFORM_UINT, ptr_id,
				  ID_BUF0_VAR, ID_CONST_0, ID_GID_VAL);
			spv_emit4(&body, SPV_OP_LOAD, ID_UINT, val_id, ptr_id);
			reg_ssa[dst] = val_id;
			translated++;
		} else if (op == VH_OP_STORE_I32 || (op & 0xFFU) == VH_OP_VALHALL_STORE_I32) {
			if (enable_bda_xlate_hook && !emitted_bda) {
				emit_bda_xlate_check(&body, &next_id, reg_ssa[src0]);
				emitted_bda = true;
			}
			uint32_t val_reg = ((op & 0xFFU) == VH_OP_VALHALL_STORE_I32) ? dst : src0;
			uint32_t ptr_id = next_id++;
			spv_emit6(&body, SPV_OP_ACCESS_CHAIN, ID_PTR_UNIFORM_UINT, ptr_id,
				  out_buf_var, ID_CONST_0, ID_GID_VAL);
			spv_emit3(&body, SPV_OP_STORE, ptr_id, reg_ssa[val_reg]);
			translated++;
			saw_store = true;
		} else if (emit_valhall_alu_insn(&body, consts, &const_count, &next_id,
						 reg_ssa, ID_UINT, ID_FLOAT, ID_CONST_0,
						 w, op, dst, src0, src1, src2)) {
			translated++;
		} else if (first_unsupported == 0U && op != 0U) {
			first_unsupported = op;
			first_unsupported_pc = (uint32_t)(i * 8U);
		}

		if (flow == 0x8U || flow == 0xFU || ((w >> 56) & 0xFFU) == 0x78U)
			break;
	}

	if (translated == 0 || !saw_store || body.oom) {
		free(body.data);
		out->first_unsupported_op = first_unsupported;
		out->fault_pc_offset = first_unsupported_pc;
		return body.oom ? -ENOMEM : -ENOTSUP;
	}

	spv_push(&body, SPV_WORD(SPV_OP_RETURN, 1));
	spv_push(&body, SPV_WORD(SPV_OP_FUNCTION_END, 1));

	struct spv_buf mod = { 0 };
	spv_push(&mod, SPV_MAGIC);
	spv_push(&mod, SPV_VERSION_1_0);
	spv_push(&mod, 0x00070000U);
	spv_push(&mod, next_id);
	spv_push(&mod, 0U);

	spv_emit2(&mod, SPV_OP_CAPABILITY, 1U /* Shader */);
	spv_emit3(&mod, SPV_OP_MEMORY_MODEL, 0U /* Logical */, 1U /* GLSL450 */);
	spv_push(&mod, SPV_WORD(SPV_OP_ENTRY_POINT, 6));
	spv_push(&mod, 5U /* GLCompute */);
	spv_push(&mod, ID_MAIN);
	spv_push(&mod, 0x6E69616DU /* "main" */);
	spv_push(&mod, 0x00000000U);
	spv_push(&mod, ID_GL_GID_VAR);
	spv_emit6(&mod, SPV_OP_EXECUTION_MODE, ID_MAIN, 17U, 1U, 1U, 1U);

	spv_emit4(&mod, SPV_OP_DECORATE, ID_GL_GID_VAR, 11U, 28U);
	spv_emit4(&mod, SPV_OP_DECORATE, ID_RUNTIME_ARR_UINT, 6U, 4U);
	spv_emit5(&mod, SPV_OP_MEMBER_DECORATE, ID_BUF_STRUCT, 0U, 35U, 0U);
	spv_emit3(&mod, SPV_OP_DECORATE, ID_BUF_STRUCT, 3U);
	spv_emit4(&mod, SPV_OP_DECORATE, ID_BUF0_VAR, 34U, srt_set);
	spv_emit4(&mod, SPV_OP_DECORATE, ID_BUF0_VAR, 33U, 0U);
	if (two_bufs) {
		spv_emit4(&mod, SPV_OP_DECORATE, ID_BUF1_VAR, 34U, srt_set);
		spv_emit4(&mod, SPV_OP_DECORATE, ID_BUF1_VAR, 33U, 1U);
	}
	if (emitted_bda) {
		/* BDA radix SSBO */
		spv_emit4(&mod, SPV_OP_DECORATE, ID_BDA_RADIX_VAR, 34U, bda_set);
		spv_emit4(&mod, SPV_OP_DECORATE, ID_BDA_RADIX_VAR, 33U, bda_binding);
		/* Fault Feedback SSBO */
		spv_emit4(&mod, SPV_OP_DECORATE, ID_FAULT_FB_VAR, 34U, bda_set);
		spv_emit4(&mod, SPV_OP_DECORATE, ID_FAULT_FB_VAR, 33U, fault_binding);
	}

	spv_emit2(&mod, SPV_OP_TYPE_VOID, ID_VOID);
	spv_emit3(&mod, SPV_OP_TYPE_FUNCTION, ID_FN_VOID, ID_VOID);
	if (emitted_bda)
		spv_emit2(&mod, SPV_OP_TYPE_BOOL, ID_BOOL);
	spv_emit4(&mod, SPV_OP_TYPE_INT, ID_UINT, 32U, 0U);
	spv_emit3(&mod, SPV_OP_TYPE_FLOAT, ID_FLOAT, 32U);
	spv_emit4(&mod, SPV_OP_TYPE_VECTOR, ID_V3UINT, ID_UINT, 3U);
	spv_emit4(&mod, SPV_OP_TYPE_POINTER, ID_PTR_INPUT_V3UINT, 1U, ID_V3UINT);
	spv_emit4(&mod, SPV_OP_VARIABLE, ID_PTR_INPUT_V3UINT, ID_GL_GID_VAR, 1U);
	spv_emit4(&mod, SPV_OP_CONSTANT, ID_UINT, ID_CONST_0, 0U);
	if (emitted_bda) {
		spv_emit4(&mod, SPV_OP_CONSTANT, ID_UINT, ID_CONST_1, 1U);
		spv_emit4(&mod, SPV_OP_CONSTANT, ID_UINT, ID_CONST_2, 2U);
		spv_emit4(&mod, SPV_OP_CONSTANT, ID_UINT, ID_CONST_12, 12U);
		spv_emit4(&mod, SPV_OP_CONSTANT, ID_UINT, ID_CONST_1023, 1023U);
	}
	for (uint32_t i = 0; i < const_count; i++)
		spv_emit4(&mod, SPV_OP_CONSTANT, ID_UINT, consts[i].id, consts[i].val);
	spv_emit4(&mod, SPV_OP_TYPE_POINTER, ID_PTR_INPUT_UINT, 1U, ID_UINT);
	spv_emit3(&mod, SPV_OP_TYPE_RUNTIME_ARR, ID_RUNTIME_ARR_UINT, ID_UINT);
	spv_emit3(&mod, SPV_OP_TYPE_STRUCT, ID_BUF_STRUCT, ID_RUNTIME_ARR_UINT);
	spv_emit4(&mod, SPV_OP_TYPE_POINTER, ID_PTR_UNIFORM_BUF, 2U, ID_BUF_STRUCT);
	spv_emit4(&mod, SPV_OP_VARIABLE, ID_PTR_UNIFORM_BUF, ID_BUF0_VAR, 2U);
	if (two_bufs)
		spv_emit4(&mod, SPV_OP_VARIABLE, ID_PTR_UNIFORM_BUF, ID_BUF1_VAR, 2U);
	if (emitted_bda) {
		spv_emit4(&mod, SPV_OP_VARIABLE, ID_PTR_UNIFORM_BUF, ID_BDA_RADIX_VAR, 2U);
		spv_emit4(&mod, SPV_OP_VARIABLE, ID_PTR_UNIFORM_BUF, ID_FAULT_FB_VAR, 2U);
	}
	spv_emit4(&mod, SPV_OP_TYPE_POINTER, ID_PTR_UNIFORM_UINT, 2U, ID_UINT);

	spv_emit5(&mod, SPV_OP_FUNCTION, ID_VOID, ID_MAIN, 0U, ID_FN_VOID);
	for (size_t i = 0; i < body.len; i++)
		spv_push(&mod, body.data[i]);
	free(body.data);

	if (mod.oom) {
		free(mod.data);
		return -ENOMEM;
	}
	out->words = mod.data;
	out->word_count = mod.len;
	out->translated_insns = translated;
	out->saw_store = saw_store;
	out->uses_bda = emitted_bda;
	return 0;
}

/* Fixed SPIR-V IDs for Vertex / Fragment / Blend graphics lowering */
enum {
	GID_MAIN          = 1,
	GID_OUT_VAR       = 2,
	GID_PER_VERTEX    = 3,
	GID_VOID          = 4,
	GID_FN_VOID       = 5,
	GID_UINT          = 6,
	GID_INT           = 7,
	GID_FLOAT         = 8,
	GID_V4FLOAT       = 9,
	GID_PTR_OUT_BLK   = 10,
	GID_PTR_OUT_V4F   = 11,
	GID_PTR_IN_INT    = 12,
	GID_VTX_IDX_VAR   = 13,
	GID_CONST_U0      = 14,
	GID_CONST_I0      = 15,
	GID_CONST_F1_BITS = 16,
	GID_ENTRY_LABEL   = 17,
	GID_FIRST_DYN     = 18,
};

static uint32_t lower_graphics_code_stream(struct spv_buf *body,
					   struct const_entry *consts, uint32_t *const_count,
					   uint32_t *next_id, uint32_t *reg_ssa,
					   const uint8_t *code, size_t code_bytes,
					   bool *out_saw_blend)
{
	if (!code || code_bytes < 8U)
		return 0;
	size_t n = code_bytes / 8U;
	if (n > 1024U) n = 1024U;
	uint32_t count = 0;
	for (size_t i = 0; i < n; i++) {
		uint64_t w = 0;
		memcpy(&w, code + i * 8U, 8U);
		if (w == 0)
			break;
		uint32_t op   = (uint32_t)((w >> 48) & 0x1FFU);
		uint32_t dst  = (uint32_t)((w >> 40) & 0x3FU);
		uint32_t src0 = (uint32_t)(w & 0x3FU);
		uint32_t src1 = (uint32_t)((w >> 8) & 0x3FU);
		uint32_t src2 = (uint32_t)((w >> 16) & 0x3FU);
		uint32_t flow = (uint32_t)((w >> 59) & 0xFU);

		if (op == VH_OP_VALHALL_BLEND) {
			if (out_saw_blend) *out_saw_blend = true;
			count++;
		} else if (emit_valhall_alu_insn(body, consts, const_count, next_id,
						 reg_ssa, GID_UINT, GID_FLOAT, GID_CONST_U0,
						 w, op, dst, src0, src1, src2)) {
			count++;
		}
		if (flow == 0x8U || flow == 0xFU || ((w >> 56) & 0xFFU) == 0x78U)
			break;
	}
	return count;
}

static int translate_graphics_spirv(const uint8_t *valhall_code,
				    size_t max_bytes,
				    const struct valhall_to_spirv_options *opts,
				    struct valhall_to_spirv_result *out)
{
	const bool is_vertex = (opts->stage == VH_STAGE_VERTEX);
	struct spv_buf body = { 0 };
	struct const_entry consts[MAX_DYN_CONSTS];
	uint32_t const_count = 0;
	uint32_t next_id = GID_FIRST_DYN;

	uint32_t reg_ssa[64];
	for (int i = 0; i < 64; i++)
		reg_ssa[i] = GID_CONST_U0;
	/* Default w / alpha channel in r3 to 1.0f if shader doesn't overwrite it. */
	reg_ssa[3] = GID_CONST_F1_BITS;

	spv_emit2(&body, SPV_OP_LABEL, GID_ENTRY_LABEL);
	if (is_vertex) {
		uint32_t vi_i = next_id++;
		uint32_t vi_u = next_id++;
		spv_emit4(&body, SPV_OP_LOAD, GID_INT, vi_i, GID_VTX_IDX_VAR);
		spv_emit4(&body, SPV_OP_BITCAST, GID_UINT, vi_u, vi_i);
		reg_ssa[0] = vi_u;
	}

	bool saw_blend = false;
	uint32_t translated = lower_graphics_code_stream(
		&body, consts, &const_count, &next_id, reg_ssa,
		valhall_code, max_bytes, &saw_blend);

	bool chained = false;
	if (opts->secondary_code && opts->secondary_bytes >= 8U) {
		uint32_t sec_n = lower_graphics_code_stream(
			&body, consts, &const_count, &next_id, reg_ssa,
			opts->secondary_code, opts->secondary_bytes, &saw_blend);
		if (sec_n > 0) {
			translated += sec_n;
			chained = true;
		}
	}

	if (translated == 0 || body.oom) {
		free(body.data);
		return body.oom ? -ENOMEM : -ENOTSUP;
	}

	/* Pack r0..r3 into vec4<float> for gl_Position (VS) or Location 0 color (FS/Blend). */
	uint32_t f0 = next_id++, f1 = next_id++, f2 = next_id++, f3 = next_id++;
	uint32_t vec4_id = next_id++;
	spv_emit4(&body, SPV_OP_BITCAST, GID_FLOAT, f0, reg_ssa[0]);
	spv_emit4(&body, SPV_OP_BITCAST, GID_FLOAT, f1, reg_ssa[1]);
	spv_emit4(&body, SPV_OP_BITCAST, GID_FLOAT, f2, reg_ssa[2]);
	spv_emit4(&body, SPV_OP_BITCAST, GID_FLOAT, f3, reg_ssa[3]);
	spv_emit7(&body, SPV_OP_COMPOSITE_CONSTR, GID_V4FLOAT, vec4_id, f0, f1, f2, f3);

	if (is_vertex) {
		uint32_t pos_ptr = next_id++;
		spv_emit5(&body, SPV_OP_ACCESS_CHAIN, GID_PTR_OUT_V4F, pos_ptr,
			  GID_OUT_VAR, GID_CONST_I0);
		spv_emit3(&body, SPV_OP_STORE, pos_ptr, vec4_id);
	} else {
		spv_emit3(&body, SPV_OP_STORE, GID_OUT_VAR, vec4_id);
	}
	spv_push(&body, SPV_WORD(SPV_OP_RETURN, 1));
	spv_push(&body, SPV_WORD(SPV_OP_FUNCTION_END, 1));

	struct spv_buf mod = { 0 };
	spv_push(&mod, SPV_MAGIC);
	spv_push(&mod, SPV_VERSION_1_5);
	spv_push(&mod, 0x00070000U);
	spv_push(&mod, next_id);
	spv_push(&mod, 0U);

	spv_emit2(&mod, SPV_OP_CAPABILITY, 1U /* Shader */);
	spv_emit3(&mod, SPV_OP_MEMORY_MODEL, 0U /* Logical */, 1U /* GLSL450 */);

	if (is_vertex) {
		spv_push(&mod, SPV_WORD(SPV_OP_ENTRY_POINT, 7));
		spv_push(&mod, 0U /* Vertex */);
		spv_push(&mod, GID_MAIN);
		spv_push(&mod, 0x6E69616DU /* "main" */);
		spv_push(&mod, 0x00000000U);
		spv_push(&mod, GID_OUT_VAR);
		spv_push(&mod, GID_VTX_IDX_VAR);

		spv_emit5(&mod, SPV_OP_MEMBER_DECORATE, GID_PER_VERTEX, 0U, 11U /* BuiltIn */, 0U /* Position */);
		spv_emit3(&mod, SPV_OP_DECORATE, GID_PER_VERTEX, 2U /* Block */);
		spv_emit4(&mod, SPV_OP_DECORATE, GID_VTX_IDX_VAR, 11U /* BuiltIn */, 42U /* VertexIndex */);
	} else {
		spv_push(&mod, SPV_WORD(SPV_OP_ENTRY_POINT, 6));
		spv_push(&mod, 4U /* Fragment */);
		spv_push(&mod, GID_MAIN);
		spv_push(&mod, 0x6E69616DU /* "main" */);
		spv_push(&mod, 0x00000000U);
		spv_push(&mod, GID_OUT_VAR);
		spv_emit3(&mod, SPV_OP_EXECUTION_MODE, GID_MAIN, 7U /* OriginUpperLeft */);
		spv_emit4(&mod, SPV_OP_DECORATE, GID_OUT_VAR, 30U /* Location */, 0U);
	}

	spv_emit2(&mod, SPV_OP_TYPE_VOID, GID_VOID);
	spv_emit3(&mod, SPV_OP_TYPE_FUNCTION, GID_FN_VOID, GID_VOID);
	spv_emit4(&mod, SPV_OP_TYPE_INT, GID_UINT, 32U, 0U);
	if (is_vertex)
		spv_emit4(&mod, SPV_OP_TYPE_INT, GID_INT, 32U, 1U);
	spv_emit3(&mod, SPV_OP_TYPE_FLOAT, GID_FLOAT, 32U);
	spv_emit4(&mod, SPV_OP_TYPE_VECTOR, GID_V4FLOAT, GID_FLOAT, 4U);

	if (is_vertex) {
		spv_emit3(&mod, SPV_OP_TYPE_STRUCT, GID_PER_VERTEX, GID_V4FLOAT);
		spv_emit4(&mod, SPV_OP_TYPE_POINTER, GID_PTR_OUT_BLK, 3U /* Output */, GID_PER_VERTEX);
		spv_emit4(&mod, SPV_OP_TYPE_POINTER, GID_PTR_OUT_V4F, 3U /* Output */, GID_V4FLOAT);
		spv_emit4(&mod, SPV_OP_VARIABLE, GID_PTR_OUT_BLK, GID_OUT_VAR, 3U /* Output */);
		spv_emit4(&mod, SPV_OP_TYPE_POINTER, GID_PTR_IN_INT, 1U /* Input */, GID_INT);
		spv_emit4(&mod, SPV_OP_VARIABLE, GID_PTR_IN_INT, GID_VTX_IDX_VAR, 1U /* Input */);
		spv_emit4(&mod, SPV_OP_CONSTANT, GID_INT, GID_CONST_I0, 0U);
	} else {
		spv_emit4(&mod, SPV_OP_TYPE_POINTER, GID_PTR_OUT_V4F, 3U /* Output */, GID_V4FLOAT);
		spv_emit4(&mod, SPV_OP_VARIABLE, GID_PTR_OUT_V4F, GID_OUT_VAR, 3U /* Output */);
	}

	spv_emit4(&mod, SPV_OP_CONSTANT, GID_UINT, GID_CONST_U0, 0U);
	spv_emit4(&mod, SPV_OP_CONSTANT, GID_UINT, GID_CONST_F1_BITS, 0x3F800000U);
	for (uint32_t i = 0; i < const_count; i++)
		spv_emit4(&mod, SPV_OP_CONSTANT, GID_UINT, consts[i].id, consts[i].val);

	spv_emit5(&mod, SPV_OP_FUNCTION, GID_VOID, GID_MAIN, 0U, GID_FN_VOID);
	for (size_t i = 0; i < body.len; i++)
		spv_push(&mod, body.data[i]);
	free(body.data);

	if (mod.oom) {
		free(mod.data);
		return -ENOMEM;
	}
	out->words = mod.data;
	out->word_count = mod.len;
	out->translated_insns = translated;
	out->saw_store = true;
	out->chained_secondary = chained;
	return 0;
}

int valhall_to_spirv_translate_ex(const uint8_t *valhall_code,
				  size_t max_bytes,
				  const struct valhall_to_spirv_options *opts,
				  struct valhall_to_spirv_result *out)
{
	if (!valhall_code || max_bytes < 8U || !out)
		return -EINVAL;
	memset(out, 0, sizeof(*out));

	struct valhall_to_spirv_options def_opts;
	if (!opts) {
		memset(&def_opts, 0, sizeof(def_opts));
		def_opts.stage = VH_STAGE_COMPUTE;
		def_opts.num_buffers = 2U;
		opts = &def_opts;
	}

	if (opts->stage == VH_STAGE_COMPUTE) {
		if (g_custom_backend && !opts->enable_bda_xlate_hook)
			return g_custom_backend(valhall_code, max_bytes, opts->num_buffers, out);
		return translate_compute_spirv(valhall_code, max_bytes, opts, out);
	}
	if (opts->stage == VH_STAGE_VERTEX ||
	    opts->stage == VH_STAGE_FRAGMENT ||
	    opts->stage == VH_STAGE_BLEND) {
		return translate_graphics_spirv(valhall_code, max_bytes, opts, out);
	}
	return -ENOTSUP;
}

int valhall_to_spirv_translate(const uint8_t *valhall_code,
			       size_t max_bytes,
			       uint32_t num_buffers,
			       struct valhall_to_spirv_result *out)
{
	struct valhall_to_spirv_options opts;
	memset(&opts, 0, sizeof(opts));
	opts.stage = VH_STAGE_COMPUTE;
	opts.num_buffers = num_buffers;
	return valhall_to_spirv_translate_ex(valhall_code, max_bytes, &opts, out);
}

void valhall_to_spirv_free(struct valhall_to_spirv_result *res)
{
	if (!res)
		return;
	free(res->words);
	memset(res, 0, sizeof(*res));
}
