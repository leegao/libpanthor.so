#ifndef CSFFW_DUMP_H
#define CSFFW_DUMP_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct csffw_emu_state;
struct MaliCsfGpuRunInfo;

/* Bitmask flags controlling what gets dumped to dump_dir */
#define CSFFW_DUMP_NONE         0U
#define CSFFW_DUMP_CSF          (1U << 0)
#define CSFFW_DUMP_REGS         (1U << 1)
#define CSFFW_DUMP_VALHALL_OBJC (1U << 2)
#define CSFFW_DUMP_ALL          (CSFFW_DUMP_CSF | CSFFW_DUMP_REGS | CSFFW_DUMP_VALHALL_OBJC)

struct csffw_dump_session;

/* Parse comma-separated dump flags ("csf,regs,objc,all"). NULL/empty -> CSFFW_DUMP_ALL. */
uint32_t csffw_parse_dump_flags(const char *spec);

/* Resolve dump dir and flags from PANTHOR_EMU_DUMP_DIR / KBASE_EMU_DUMP_DIR env vars. */
bool csffw_dump_env_config(const char **out_dir, uint32_t *out_flags);

/* Configure dumping on a csffw_emu_state instance. */
void csffw_emu_set_dump_config(struct csffw_emu_state *st,
                               const char *dump_dir,
                               uint32_t dump_flags,
                               uint32_t group_id,
                               uint32_t slot_id);

/* Internal lifecycle hooks called by lifted_csffw.c */
struct csffw_dump_session *csffw_dump_begin_submission(
    struct csffw_emu_state *st,
    uint64_t ring_gpu_va,
    size_t ring_bytes,
    bool is_resume);

void csffw_dump_record_word(struct csffw_dump_session *sess,
                            uint64_t pc,
                            uint64_t word,
                            uint8_t opcode,
                            const char *op_name);

void csffw_dump_on_gpu_run(struct csffw_emu_state *st,
                           uint8_t opcode,
                           const char *op_name,
                           uint64_t insn);

void csffw_dump_end_submission(struct csffw_dump_session *sess,
                               struct csffw_emu_state *st);

#ifdef __cplusplus
}
#endif

#endif /* CSFFW_DUMP_H */
