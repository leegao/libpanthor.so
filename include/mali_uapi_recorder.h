#ifndef _MALI_UAPI_RECORDER_H_
#define _MALI_UAPI_RECORDER_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MALI_UAPI_FR_MAGIC0 'M'
#define MALI_UAPI_FR_MAGIC1 'F'
#define MALI_UAPI_FR_MAGIC2 'R'
#define MALI_UAPI_FR_MAGIC3 '1'
#define MALI_UAPI_FR_VERSION 1U

enum mali_uapi_backend {
	MALI_UAPI_BACKEND_PANTHOR = 1,
	MALI_UAPI_BACKEND_KBASE   = 2,
};

enum mali_uapi_op {
	MALI_UAPI_OP_IOCTL  = 1,
	MALI_UAPI_OP_MMAP   = 2,
	MALI_UAPI_OP_MUNMAP = 3,
	MALI_UAPI_OP_POLL   = 4,
};

enum mali_uapi_extra_tag {
	MALI_UAPI_TAG_PANTHOR_QUEUE_SUBMITS = 1,
	MALI_UAPI_TAG_PANTHOR_SYNCS         = 2,
	MALI_UAPI_TAG_PANTHOR_VM_BIND_OPS   = 3,
	MALI_UAPI_TAG_KBASE_KCPU_CMDS       = 4,
	MALI_UAPI_TAG_KBASE_CQS_OBJS        = 5,
};

struct mali_uapi_fr_header {
	char magic[4];
	uint32_t version;
	uint32_t backend_mask;
	uint32_t record_count;
	uint64_t total_recorded;
	uint64_t arena_bytes;
};

struct mali_uapi_fr_record {
	uint64_t seq;
	uint64_t timestamp_ns;
	uint32_t tid;
	uint16_t backend;
	uint16_t op;
	int32_t fd;
	uint32_t ioctl_nr;
	uint64_t ioctl_req;
	int32_t ret;
	int32_t err_no;
	uint32_t arg_offset;
	uint32_t arg_len;
	uint32_t extra_offset;
	uint32_t extra_len;
};

struct mali_uapi_fr_tlv {
	uint32_t tag;
	uint32_t len;
};

/* Auto-init from MALI_EMU_FLIGHT_RECORDER env var (safe to call repeatedly). */
void mali_uapi_recorder_init(void);

/* Explicit programmatic configuration (for tests / tools). Pass capacity=0 to disable. */
void mali_uapi_recorder_configure(uint32_t capacity, const char *dump_prefix);

bool mali_uapi_recorder_enabled(void);

void mali_uapi_recorder_record_ioctl(uint16_t backend, int fd, unsigned long req,
				     const void *arg, int ret, int err_no);

void mali_uapi_recorder_record_op(uint16_t backend, uint16_t op, int fd,
				  uint64_t p0, uint64_t p1, int ret, int err_no);

/* Writes <prefix>.bin and <prefix>.jsonl. If prefix==NULL, uses configured default. */
int mali_uapi_recorder_dump(const char *prefix);

uint64_t mali_uapi_recorder_total_count(void);
void mali_uapi_recorder_reset(void);

#ifdef __cplusplus
}
#endif

#endif /* _MALI_UAPI_RECORDER_H_ */
