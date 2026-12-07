#include "valhall_to_spirv.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

/* SPIR-V 1.0 opcodes & constants */
#define SPV_MAGIC               0x07230203U
#define SPV_VERSION_1_0         0x00010000U
#define SPV_OP_CAPABILITY       17U
#define SPV_OP_MEMORY_MODEL     14U
#define SPV_OP_ENTRY_POINT      15U
#define SPV_OP_EXECUTION_MODE   16U
#define SPV_OP_DECORATE         71U
#define SPV_OP_MEMBER_DECORATE  72U
#define SPV_OP_TYPE_VOID        19U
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
#define SPV_OP_BITCAST          124U
#define SPV_OP_IADD             128U
#define SPV_OP_FADD             129U
#define SPV_OP_ISUB             130U
#define SPV_OP_FSUB             131U
#define SPV_OP_IMUL             132U
#define SPV_OP_FMUL             133U
#define SPV_OP_SHIFT_RIGHT_LOG  194U
#define SPV_OP_SHIFT_LEFT_LOG   196U
#define SPV_OP_BITWISE_OR       197U
#define SPV_OP_BITWISE_XOR      198U
#define SPV_OP_BITWISE_AND      199U
#define SPV_OP_LABEL            248U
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

/* Fixed SPIR-V IDs for the standard compute preamble (uint + float32) */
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
	ID_FIRST_DYNAMIC    = 20,
};

#define MAX_DYN_CONSTS 64U
struct const_entry {
	uint32_t val;
	uint32_t id;
};

static uint32_t intern_u32_const(struct const_entry *pool, uint32_t *pool_len,
				 uint32_t *next_id, uint32_t val)
{
	if (val == 0)
		return ID_CONST_0;
	for (uint32_t i = 0; i < *pool_len; i++) {
		if (pool[i].val == val)
			return pool[i].id;
	}
	if (*pool_len >= MAX_DYN_CONSTS)
		return ID_CONST_0;
	uint32_t id = (*next_id)++;
	pool[*pool_len].val = val;
	pool[*pool_len].id = id;
	(*pool_len)++;
	return id;
}

static int builtin_valhall_to_spirv_translate(const uint8_t *valhall_code,
					      size_t max_bytes,
					      uint32_t num_buffers,
					      struct valhall_to_spirv_result *out)
{
	if (!valhall_code || max_bytes < 8 || !out)
		return -EINVAL;
	memset(out, 0, sizeof(*out));

	bool two_bufs = (num_buffers >= 2U);
	uint32_t out_buf_var = two_bufs ? ID_BUF1_VAR : ID_BUF0_VAR;

	struct spv_buf body = { 0 };
	struct const_entry consts[MAX_DYN_CONSTS];
	uint32_t const_count = 0;
	uint32_t next_id = ID_FIRST_DYNAMIC;

	/* All 64 Valhall registers carry 32-bit raw words typed as ID_UINT in SPIR-V */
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

		switch (op) {
		case VH_OP_LOAD_I32:
		case VH_OP_VALHALL_LOAD_I32: {
			uint32_t ptr_id = next_id++;
			uint32_t val_id = next_id++;
			spv_emit6(&body, SPV_OP_ACCESS_CHAIN, ID_PTR_UNIFORM_UINT, ptr_id,
				  ID_BUF0_VAR, ID_CONST_0, ID_GID_VAL);
			spv_emit4(&body, SPV_OP_LOAD, ID_UINT, val_id, ptr_id);
			reg_ssa[dst] = val_id;
			translated++;
			break;
		}
		case VH_OP_STORE_I32:
		case VH_OP_VALHALL_STORE_I32: {
			uint32_t val_reg = (op == VH_OP_VALHALL_STORE_I32) ? dst : src0;
			uint32_t ptr_id = next_id++;
			spv_emit6(&body, SPV_OP_ACCESS_CHAIN, ID_PTR_UNIFORM_UINT, ptr_id,
				  out_buf_var, ID_CONST_0, ID_GID_VAL);
			spv_emit3(&body, SPV_OP_STORE, ptr_id, reg_ssa[val_reg]);
			translated++;
			saw_store = true;
			break;
		}
		case VH_OP_VALHALL_LSHIFT_AND: {
			uint32_t shift_amt = (uint32_t)((w >> 16) & 0x1FU);
			uint32_t cid = intern_u32_const(consts, &const_count, &next_id, shift_amt);
			uint32_t res_id = next_id++;
			spv_emit5(&body, SPV_OP_SHIFT_LEFT_LOG, ID_UINT, res_id, reg_ssa[src0], cid);
			reg_ssa[dst] = res_id;
			translated++;
			break;
		}
		case VH_OP_MOV_IMM_I32:
		case VH_OP_MOV_F32: {
			uint32_t imm32 = (uint32_t)(w & 0xFFFFFFFFU);
			reg_ssa[dst] = intern_u32_const(consts, &const_count, &next_id, imm32);
			translated++;
			break;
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
			uint32_t res_id = next_id++;
			spv_emit5(&body, spv_op, ID_UINT, res_id, reg_ssa[src0], reg_ssa[src1]);
			reg_ssa[dst] = res_id;
			translated++;
			break;
		}
		case VH_OP_IMAD_I32: {
			uint32_t mul_id = next_id++;
			uint32_t add_id = next_id++;
			spv_emit5(&body, SPV_OP_IMUL, ID_UINT, mul_id, reg_ssa[src0], reg_ssa[src1]);
			spv_emit5(&body, SPV_OP_IADD, ID_UINT, add_id, mul_id, reg_ssa[src2]);
			reg_ssa[dst] = add_id;
			translated++;
			break;
		}
		case VH_OP_FADD_F32:
		case VH_OP_FSUB_F32:
		case VH_OP_FMUL_F32: {
			uint32_t f0 = next_id++;
			uint32_t f1 = next_id++;
			uint32_t fr = next_id++;
			uint32_t ur = next_id++;
			uint32_t spv_op = (op == VH_OP_FADD_F32) ? SPV_OP_FADD :
					  (op == VH_OP_FSUB_F32) ? SPV_OP_FSUB : SPV_OP_FMUL;
			spv_emit4(&body, SPV_OP_BITCAST, ID_FLOAT, f0, reg_ssa[src0]);
			spv_emit4(&body, SPV_OP_BITCAST, ID_FLOAT, f1, reg_ssa[src1]);
			spv_emit5(&body, spv_op, ID_FLOAT, fr, f0, f1);
			spv_emit4(&body, SPV_OP_BITCAST, ID_UINT, ur, fr);
			reg_ssa[dst] = ur;
			translated++;
			break;
		}
		case VH_OP_FMA_F32: {
			uint32_t f0 = next_id++;
			uint32_t f1 = next_id++;
			uint32_t f2 = next_id++;
			uint32_t fm = next_id++;
			uint32_t fa = next_id++;
			uint32_t ur = next_id++;
			spv_emit4(&body, SPV_OP_BITCAST, ID_FLOAT, f0, reg_ssa[src0]);
			spv_emit4(&body, SPV_OP_BITCAST, ID_FLOAT, f1, reg_ssa[src1]);
			spv_emit4(&body, SPV_OP_BITCAST, ID_FLOAT, f2, reg_ssa[src2]);
			spv_emit5(&body, SPV_OP_FMUL, ID_FLOAT, fm, f0, f1);
			spv_emit5(&body, SPV_OP_FADD, ID_FLOAT, fa, fm, f2);
			spv_emit4(&body, SPV_OP_BITCAST, ID_UINT, ur, fa);
			reg_ssa[dst] = ur;
			translated++;
			break;
		}
		case VH_OP_IADD_IMM_I32:
		case VH_OP_IMUL_IMM_I32: {
			uint32_t imm16 = (uint32_t)((w >> 8) & 0xFFFFU);
			uint32_t cid = intern_u32_const(consts, &const_count, &next_id, imm16);
			uint32_t res_id = next_id++;
			uint32_t spv_op = (op == VH_OP_IADD_IMM_I32) ? SPV_OP_IADD : SPV_OP_IMUL;
			spv_emit5(&body, spv_op, ID_UINT, res_id, reg_ssa[src0], cid);
			reg_ssa[dst] = res_id;
			translated++;
			break;
		}
		default:
			break;
		}

		if (flow == 0x8U || flow == 0xFU || ((w >> 56) & 0xFFU) == 0x78U)
			break;
	}

	if (translated == 0 || !saw_store || body.oom) {
		free(body.data);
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
	spv_emit4(&mod, SPV_OP_DECORATE, ID_BUF0_VAR, 34U, 0U);
	spv_emit4(&mod, SPV_OP_DECORATE, ID_BUF0_VAR, 33U, 0U);
	if (two_bufs) {
		spv_emit4(&mod, SPV_OP_DECORATE, ID_BUF1_VAR, 34U, 0U);
		spv_emit4(&mod, SPV_OP_DECORATE, ID_BUF1_VAR, 33U, 1U);
	}

	spv_emit2(&mod, SPV_OP_TYPE_VOID, ID_VOID);
	spv_emit3(&mod, SPV_OP_TYPE_FUNCTION, ID_FN_VOID, ID_VOID);
	spv_emit4(&mod, SPV_OP_TYPE_INT, ID_UINT, 32U, 0U);
	spv_emit3(&mod, SPV_OP_TYPE_FLOAT, ID_FLOAT, 32U);
	spv_emit4(&mod, SPV_OP_TYPE_VECTOR, ID_V3UINT, ID_UINT, 3U);
	spv_emit4(&mod, SPV_OP_TYPE_POINTER, ID_PTR_INPUT_V3UINT, 1U, ID_V3UINT);
	spv_emit4(&mod, SPV_OP_VARIABLE, ID_PTR_INPUT_V3UINT, ID_GL_GID_VAR, 1U);
	spv_emit4(&mod, SPV_OP_CONSTANT, ID_UINT, ID_CONST_0, 0U);
	for (uint32_t i = 0; i < const_count; i++)
		spv_emit4(&mod, SPV_OP_CONSTANT, ID_UINT, consts[i].id, consts[i].val);
	spv_emit4(&mod, SPV_OP_TYPE_POINTER, ID_PTR_INPUT_UINT, 1U, ID_UINT);
	spv_emit3(&mod, SPV_OP_TYPE_RUNTIME_ARR, ID_RUNTIME_ARR_UINT, ID_UINT);
	spv_emit3(&mod, SPV_OP_TYPE_STRUCT, ID_BUF_STRUCT, ID_RUNTIME_ARR_UINT);
	spv_emit4(&mod, SPV_OP_TYPE_POINTER, ID_PTR_UNIFORM_BUF, 2U, ID_BUF_STRUCT);
	spv_emit4(&mod, SPV_OP_VARIABLE, ID_PTR_UNIFORM_BUF, ID_BUF0_VAR, 2U);
	if (two_bufs)
		spv_emit4(&mod, SPV_OP_VARIABLE, ID_PTR_UNIFORM_BUF, ID_BUF1_VAR, 2U);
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
	return 0;
}

int valhall_to_spirv_translate(const uint8_t *valhall_code,
			       size_t max_bytes,
			       uint32_t num_buffers,
			       struct valhall_to_spirv_result *out)
{
	if (g_custom_backend)
		return g_custom_backend(valhall_code, max_bytes, num_buffers, out);
	return builtin_valhall_to_spirv_translate(valhall_code, max_bytes, num_buffers, out);
}

void valhall_to_spirv_free(struct valhall_to_spirv_result *res)
{
	if (!res)
		return;
	free(res->words);
	memset(res, 0, sizeof(*res));
}
