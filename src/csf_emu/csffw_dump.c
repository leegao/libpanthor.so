#define _GNU_SOURCE
#include "csffw_dump.h"
#include "lifted_csffw.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static uint64_t g_dump_sub_seq = 0;
static uint64_t g_dump_objc_seq = 0;

struct csffw_dump_session {
	char dir[512];
	uint32_t flags;
	uint32_t group_id;
	uint32_t slot_id;
	uint64_t seq;
	uint64_t ring_va;
	size_t ring_bytes;
	bool is_resume;
	uint32_t entry_regs[96];
	MaliCsfExecStats entry_stats;
	FILE *csf_txt;
	FILE *csf_bin;
	uint64_t words_recorded;
};

static void ensure_dir(const char *path)
{
	if (!path || !path[0])
		return;
	struct stat st;
	if (stat(path, &st) == 0 && S_ISDIR(st.st_mode))
		return;
	char tmp[512];
	snprintf(tmp, sizeof(tmp), "%s", path);
	for (char *p = tmp + 1; *p; p++) {
		if (*p == '/') {
			*p = '\0';
			(void)mkdir(tmp, 0755);
			*p = '/';
		}
	}
	(void)mkdir(tmp, 0755);
}

static void ensure_dump_subdirs(const char *root, uint32_t flags)
{
	ensure_dir(root);
	char sub[600];
	if (flags & CSFFW_DUMP_CSF) {
		snprintf(sub, sizeof(sub), "%s/csf", root);
		ensure_dir(sub);
	}
	if (flags & CSFFW_DUMP_REGS) {
		snprintf(sub, sizeof(sub), "%s/regs", root);
		ensure_dir(sub);
	}
	if (flags & CSFFW_DUMP_VALHALL_OBJC) {
		snprintf(sub, sizeof(sub), "%s/valhall_objc", root);
		ensure_dir(sub);
	}
}

uint32_t csffw_parse_dump_flags(const char *spec)
{
	if (!spec || !spec[0] || strstr(spec, "all"))
		return CSFFW_DUMP_ALL;
	uint32_t flags = 0;
	if (strstr(spec, "csf"))
		flags |= CSFFW_DUMP_CSF;
	if (strstr(spec, "reg"))
		flags |= CSFFW_DUMP_REGS;
	if (strstr(spec, "objc") || strstr(spec, "valhall") || strstr(spec, "shader"))
		flags |= CSFFW_DUMP_VALHALL_OBJC;
	return flags ? flags : CSFFW_DUMP_ALL;
}

bool csffw_dump_env_config(const char **out_dir, uint32_t *out_flags)
{
	const char *dir = getenv("PANTHOR_EMU_DUMP_DIR");
	const char *fspec = getenv("PANTHOR_EMU_DUMP_FLAGS");
	if (!dir || !dir[0]) {
		dir = getenv("KBASE_EMU_DUMP_DIR");
		if (!fspec || !fspec[0])
			fspec = getenv("KBASE_EMU_DUMP_FLAGS");
	}
	if (!dir || !dir[0])
		return false;
	if (out_dir)
		*out_dir = dir;
	if (out_flags)
		*out_flags = csffw_parse_dump_flags(fspec);
	return true;
}

void csffw_emu_set_dump_config(struct csffw_emu_state *st,
                               const char *dump_dir,
                               uint32_t dump_flags,
                               uint32_t group_id,
                               uint32_t slot_id)
{
	if (!st)
		return;
	if (!dump_dir || !dump_dir[0] || dump_flags == CSFFW_DUMP_NONE) {
		st->dump_dir[0] = '\0';
		st->dump_flags = CSFFW_DUMP_NONE;
		return;
	}
	snprintf(st->dump_dir, sizeof(st->dump_dir), "%s", dump_dir);
	st->dump_flags = dump_flags;
	st->dump_group_id = group_id;
	st->dump_slot_id = slot_id;
	ensure_dump_subdirs(st->dump_dir, st->dump_flags);
}

struct csffw_dump_session *csffw_dump_begin_submission(
    struct csffw_emu_state *st,
    uint64_t ring_gpu_va,
    size_t ring_bytes,
    bool is_resume)
{
	if (!st)
		return NULL;
	const char *dir = st->dump_dir[0] ? st->dump_dir : NULL;
	uint32_t flags = st->dump_flags;
	if (!dir) {
		if (!csffw_dump_env_config(&dir, &flags))
			return NULL;
		snprintf(st->dump_dir, sizeof(st->dump_dir), "%s", dir);
		st->dump_flags = flags;
	}
	if (flags == CSFFW_DUMP_NONE)
		return NULL;

	ensure_dump_subdirs(dir, flags);

	struct csffw_dump_session *sess =
		(struct csffw_dump_session *)calloc(1, sizeof(*sess));
	if (!sess)
		return NULL;
	snprintf(sess->dir, sizeof(sess->dir), "%s", dir);
	sess->flags = flags;
	sess->group_id = st->dump_group_id;
	sess->slot_id = st->dump_slot_id;
	sess->seq = __atomic_add_fetch(&g_dump_sub_seq, 1ULL, __ATOMIC_RELAXED);
	sess->ring_va = ring_gpu_va;
	sess->ring_bytes = ring_bytes;
	sess->is_resume = is_resume;
	memcpy(sess->entry_regs, st->cshwif_regs, sizeof(sess->entry_regs));
	sess->entry_stats = st->stats;

	if (flags & CSFFW_DUMP_CSF) {
		char path[640];
		snprintf(path, sizeof(path), "%s/csf/sub_%04llu_g%u_s%u_csf.txt",
			 sess->dir, (unsigned long long)sess->seq, sess->group_id, sess->slot_id);
		sess->csf_txt = fopen(path, "w");
		if (sess->csf_txt) {
			fprintf(sess->csf_txt,
				"# CSF Submission #%llu (group=%u slot=%u resume=%d ring_va=0x%llx bytes=%zu)\n",
				(unsigned long long)sess->seq, sess->group_id, sess->slot_id,
				(int)is_resume, (unsigned long long)ring_gpu_va, ring_bytes);
		}
		snprintf(path, sizeof(path), "%s/csf/sub_%04llu_g%u_s%u_ring.bin",
			 sess->dir, (unsigned long long)sess->seq, sess->group_id, sess->slot_id);
		sess->csf_bin = fopen(path, "wb");
	}
	return sess;
}

void csffw_dump_record_word(struct csffw_dump_session *sess,
                            uint64_t pc,
                            uint64_t word,
                            uint8_t opcode,
                            const char *op_name)
{
	if (!sess)
		return;
	sess->words_recorded++;
	if (sess->csf_bin)
		fwrite(&word, sizeof(word), 1, sess->csf_bin);
	if (sess->csf_txt) {
		fprintf(sess->csf_txt, "%04llu: va=0x%016llx word=0x%016llx op=%s(0x%02x)\n",
			(unsigned long long)sess->words_recorded,
			(unsigned long long)pc,
			(unsigned long long)word,
			op_name ? op_name : "UNKNOWN",
			(unsigned)opcode);
	}
}

static void write_reg_array_json(FILE *f, const uint32_t regs[96])
{
	fprintf(f, "[");
	for (int i = 0; i < 96; i++) {
		fprintf(f, "%s\"0x%08x\"", i ? "," : "", regs[i]);
	}
	fprintf(f, "]");
}

static void write_reg_pairs_json(FILE *f, const uint32_t regs[96])
{
	fprintf(f, "{");
	bool first = true;
	for (int i = 0; i < 96; i += 2) {
		uint64_t v = ((uint64_t)regs[i + 1] << 32) | regs[i];
		if (v == 0)
			continue;
		fprintf(f, "%s\"r%02d_r%02d\":\"0x%016llx\"",
			first ? "" : ",", i, i + 1, (unsigned long long)v);
		first = false;
	}
	fprintf(f, "}");
}

/*
 * Scan a Valhall 64-bit instruction stream from `shader_va`.
 * In Mali Valhall ISA, bits [62:59] encode the 4-bit flow-control tag;
 * tag 0x8 denotes END (terminal instruction of a shader program).
 * We copy contiguous mapped 64-bit words up to END or 64 KiB cap.
 */
static size_t read_valhall_shader_bytes(struct csffw_emu_state *st,
                                        uint64_t shader_va,
                                        uint8_t *out_buf,
                                        size_t max_bytes)
{
	if (!st || !st->translate_va_fn || !shader_va || (shader_va & 7ULL))
		return 0;
	size_t off = 0;
	while (off + 8U <= max_bytes) {
		const void *hp = st->translate_va_fn(shader_va + off, 8U, st->translate_va_user);
		if (!hp)
			break;
		uint64_t insn = 0;
		memcpy(&insn, hp, 8U);
		memcpy(out_buf + off, &insn, 8U);
		off += 8U;
		/* Valhall 4-bit flow control field at bits [62:59]: 0x8 = END */
		uint32_t flow = (uint32_t)((insn >> 59) & 0xFU);
		if (flow == 0x8U || flow == 0xFU)
			break;
		if (off >= 64U && insn == 0ULL) {
			off -= 8U;
			break;
		}
	}
	return off;
}

static void dump_one_valhall_spd(struct csffw_emu_state *st,
                                 const char *kind,
                                 uint8_t opcode,
                                 uint64_t spd_va)
{
	if (!st || !st->translate_va_fn || !spd_va || (spd_va & 0x1FULL))
		return;
	const void *spd_hp = st->translate_va_fn(spd_va, 64U, st->translate_va_user);
	if (!spd_hp)
		return;
	uint32_t spd_w[16];
	memcpy(spd_w, spd_hp, sizeof(spd_w));

	/* Mali Valhall Shader Program Descriptor (32-byte SPD):
	 * words 2..3 (offset +0x08) hold the 64-bit GPU VA of the Valhall shader binary.
	 * Fall back to words 8..9 (offset +0x20) for legacy 64-byte RSD layouts. */
	uint64_t cand_va = 0;
	static const int va_word_pairs[3][2] = { {2, 3}, {4, 5}, {8, 9} };
	for (int k = 0; k < 3; k++) {
		uint64_t v = (((uint64_t)spd_w[va_word_pairs[k][1]] << 32) | (uint64_t)spd_w[va_word_pairs[k][0]]) & 0xFFFFFFFFFFFFULL;
		if (v >= 0x10000ULL && (v & 7ULL) == 0ULL &&
		    st->translate_va_fn(v, 8U, st->translate_va_user)) {
			cand_va = v;
			break;
		}
	}
	uint64_t shader_va = cand_va;
	if (shader_va < 0x1000ULL || (shader_va & 7ULL) != 0ULL)
		return;

	uint8_t *code = (uint8_t *)malloc(65536U);
	if (!code)
		return;
	size_t code_sz = read_valhall_shader_bytes(st, shader_va, code, 65536U);
	if (code_sz == 0) {
		free(code);
		return;
	}

	uint64_t oseq = __atomic_add_fetch(&g_dump_objc_seq, 1ULL, __ATOMIC_RELAXED);
	char bin_path[640];
	char json_path[640];
	snprintf(bin_path, sizeof(bin_path), "%s/valhall_objc/objc_%04llu_%s_va%llx.bin",
		 st->dump_dir, (unsigned long long)oseq, kind, (unsigned long long)shader_va);
	snprintf(json_path, sizeof(json_path), "%s/valhall_objc/objc_%04llu_%s_va%llx.json",
		 st->dump_dir, (unsigned long long)oseq, kind, (unsigned long long)shader_va);

	FILE *fb = fopen(bin_path, "wb");
	if (fb) {
		fwrite(code, 1, code_sz, fb);
		fclose(fb);
	}
	free(code);

	FILE *fj = fopen(json_path, "w");
	if (fj) {
		fprintf(fj, "{\n");
		fprintf(fj, "  \"objc_seq\": %llu,\n", (unsigned long long)oseq);
		fprintf(fj, "  \"kind\": \"%s\",\n", kind);
		fprintf(fj, "  \"opcode\": %u,\n", (unsigned)opcode);
		fprintf(fj, "  \"group_id\": %u,\n", st->dump_group_id);
		fprintf(fj, "  \"slot_id\": %u,\n", st->dump_slot_id);
		fprintf(fj, "  \"spd_va\": \"0x%016llx\",\n", (unsigned long long)spd_va);
		fprintf(fj, "  \"shader_va\": \"0x%016llx\",\n", (unsigned long long)shader_va);
		fprintf(fj, "  \"shader_bytes\": %zu,\n", code_sz);
		fprintf(fj, "  \"wg_xyz\": [%u, %u, %u],\n",
			st->cshwif_regs[37], st->cshwif_regs[38], st->cshwif_regs[39]);
		fprintf(fj, "  \"spd_words\": [");
		for (int i = 0; i < 16; i++)
			fprintf(fj, "%s\"0x%08x\"", i ? "," : "", spd_w[i]);
		fprintf(fj, "]\n}\n");
		fclose(fj);
	}
}

void csffw_dump_on_gpu_run(struct csffw_emu_state *st,
                           uint8_t opcode,
                           const char *op_name,
                           uint64_t insn)
{
	(void)insn;
	if (!st || !st->dump_dir[0] || !(st->dump_flags & CSFFW_DUMP_VALHALL_OBJC))
		return;

	/* Valhall CSF register conventions:
	 * - RUN_COMPUTE / RUN_COMPUTE_INDIRECT: r24:r25 = Compute SPD
	 * - RUN_IDVS / RUN_TILING: r24:r25 = Position SPD, r26:r27 = Varying SPD (or DCD)
	 * - RUN_FRAGMENT / RUN_FULLSCREEN: scan DCD / SPD candidates in r24:r25, r26:r27 */
	/* Mali Valhall CSF v10/v11 register layout:
	 *   RUN_COMPUTE / RUN_COMPUTE_INDIRECT: r16:r17 = Compute SPD (r22:r23 on alt layouts)
	 *   RUN_IDVS / RUN_TILING: r16:r17 = Position SPD, r18:r19 = Varying SPD, r20:r21 = Fragment SPD
	 *   RUN_FRAGMENT / RUN_FULLSCREEN: r16:r17 / r20:r21 / r22:r23 */
	uint64_t r16 = (((uint64_t)st->cshwif_regs[17] << 32) | st->cshwif_regs[16]) & 0xFFFFFFFFFFFFULL;
	uint64_t r18 = (((uint64_t)st->cshwif_regs[19] << 32) | st->cshwif_regs[18]) & 0xFFFFFFFFFFFFULL;
	uint64_t r20 = (((uint64_t)st->cshwif_regs[21] << 32) | st->cshwif_regs[20]) & 0xFFFFFFFFFFFFULL;
	uint64_t r22 = (((uint64_t)st->cshwif_regs[23] << 32) | st->cshwif_regs[22]) & 0xFFFFFFFFFFFFULL;

	const char *kind = op_name ? op_name : "gpu_run";
	if (opcode == 0x04U || opcode == 0x09U) {
		dump_one_valhall_spd(st, "compute", opcode, r16);
		if (r22 && r22 != r16)
			dump_one_valhall_spd(st, "compute_alt", opcode, r22);
	} else if (opcode == 0x05U || opcode == 0x06U) {
		dump_one_valhall_spd(st, "idvs_pos", opcode, r16);
		if (r18 && r18 != r16)
			dump_one_valhall_spd(st, "idvs_vary", opcode, r18);
		if (r20 && r20 != r16 && r20 != r18)
			dump_one_valhall_spd(st, "idvs_frag", opcode, r20);
	} else {
		dump_one_valhall_spd(st, kind, opcode, r16);
		if (r20 && r20 != r16)
			dump_one_valhall_spd(st, kind, opcode, r20);
		if (r22 && r22 != r16 && r22 != r20)
			dump_one_valhall_spd(st, kind, opcode, r22);
	}
}

void csffw_dump_end_submission(struct csffw_dump_session *sess,
                               struct csffw_emu_state *st)
{
	if (!sess)
		return;
	if (sess->csf_txt)
		fclose(sess->csf_txt);
	if (sess->csf_bin)
		fclose(sess->csf_bin);

	if (st && (sess->flags & CSFFW_DUMP_REGS)) {
		char path[640];
		snprintf(path, sizeof(path), "%s/regs/sub_%04llu_g%u_s%u_regs.json",
			 sess->dir, (unsigned long long)sess->seq, sess->group_id, sess->slot_id);
		FILE *f = fopen(path, "w");
		if (f) {
			fprintf(f, "{\n");
			fprintf(f, "  \"submission_seq\": %llu,\n", (unsigned long long)sess->seq);
			fprintf(f, "  \"group_id\": %u,\n", sess->group_id);
			fprintf(f, "  \"slot_id\": %u,\n", sess->slot_id);
			fprintf(f, "  \"is_resume\": %s,\n", sess->is_resume ? "true" : "false");
			fprintf(f, "  \"ring_va\": \"0x%016llx\",\n", (unsigned long long)sess->ring_va);
			fprintf(f, "  \"ring_bytes\": %zu,\n", sess->ring_bytes);
			fprintf(f, "  \"words_executed\": %llu,\n", (unsigned long long)sess->words_recorded);
			fprintf(f, "  \"exit_csi_state\": %u,\n", (unsigned)st->csi_state);
			fprintf(f, "  \"exit_pc\": \"0x%016llx\",\n", (unsigned long long)st->cshwif_pc);
			fprintf(f, "  \"fault_code\": %u,\n", st->fault_code);
			fprintf(f, "  \"fault_pc\": \"0x%016llx\",\n", (unsigned long long)st->fault_pc);
			fprintf(f, "  \"delta_stats\": {\n");
			fprintf(f, "    \"sync_ops\": %llu,\n", (unsigned long long)(st->stats.sync_ops - sess->entry_stats.sync_ops));
			fprintf(f, "    \"run_compute_ops\": %llu,\n", (unsigned long long)(st->stats.run_compute_ops - sess->entry_stats.run_compute_ops));
			fprintf(f, "    \"run_tiler_idvs_ops\": %llu,\n", (unsigned long long)(st->stats.run_tiler_idvs_ops - sess->entry_stats.run_tiler_idvs_ops));
			fprintf(f, "    \"run_fragment_ops\": %llu,\n", (unsigned long long)(st->stats.run_fragment_ops - sess->entry_stats.run_fragment_ops));
			fprintf(f, "    \"fault_ops\": %llu\n", (unsigned long long)(st->stats.fault_ops - sess->entry_stats.fault_ops));
			fprintf(f, "  },\n");
			fprintf(f, "  \"entry_nonzero_pairs\": ");
			write_reg_pairs_json(f, sess->entry_regs);
			fprintf(f, ",\n  \"exit_nonzero_pairs\": ");
			write_reg_pairs_json(f, st->cshwif_regs);
			fprintf(f, ",\n  \"entry_regs\": ");
			write_reg_array_json(f, sess->entry_regs);
			fprintf(f, ",\n  \"exit_regs\": ");
			write_reg_array_json(f, st->cshwif_regs);
			fprintf(f, "\n}\n");
			fclose(f);
		}
	}
	free(sess);
}
