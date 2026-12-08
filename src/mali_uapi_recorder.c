#define _GNU_SOURCE
#include "mali_uapi_recorder.h"
#include "generated/panthor_uapi_ioctls_gen.h"
#include "generated/kbase_uapi_ioctls_gen.h"
#include "mali_emu_log.h"

#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

/* Minimal UAPI mirror layouts for deep pointer-chasing without pulling kernel headers */
struct fr_panthor_obj_array {
	uint32_t stride;
	uint32_t count;
	uint64_t array;
};

struct fr_panthor_vm_bind_args {
	uint32_t vm_id;
	uint32_t flags;
	struct fr_panthor_obj_array ops;
};

struct fr_panthor_group_submit_args {
	uint32_t group_handle;
	uint32_t pad;
	struct fr_panthor_obj_array queue_submits;
};

struct fr_panthor_queue_submit {
	uint32_t queue_index;
	uint32_t stream_size;
	uint64_t stream_addr;
	uint32_t latest_flush;
	uint32_t pad;
	struct fr_panthor_obj_array syncs;
};

struct fr_kbase_kcpu_enqueue {
	uint64_t addr;
	uint32_t nr_commands;
	uint8_t id;
	uint8_t pad[3];
};

struct fr_kbase_kcpu_cmd_hdr {
	uint8_t type;
	uint8_t pad[7];
	uint64_t objs_ptr;
	uint32_t nr_objs;
	uint32_t flags_or_pad;
};

#define FR_MAX_ARG_COPY   256U
#define FR_MAX_CHASE_BYTES 4096U
#define FR_DEFAULT_ARENA_PER_SLOT 256U

static pthread_mutex_t g_fr_lock = PTHREAD_MUTEX_INITIALIZER;
static int g_fr_inited = 0;
static volatile int g_fr_enabled = 0;
static uint32_t g_fr_cap = 0;
static struct mali_uapi_fr_record *g_fr_ring = NULL;
static uint8_t *g_fr_arena = NULL;
static size_t g_fr_arena_cap = 0;
static size_t g_fr_arena_pos = 0;
static uint64_t g_fr_seq = 0;
static uint32_t g_fr_backend_mask = 0;
static char g_fr_prefix[256] = {0};
static int g_fr_atexit_registered = 0;

static uint64_t fr_now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint32_t fr_tid(void)
{
	return (uint32_t)syscall(SYS_gettid);
}

static void fr_atexit_dump(void)
{
	if (g_fr_enabled && g_fr_seq > 0 && g_fr_prefix[0]) {
		mali_uapi_recorder_dump(g_fr_prefix);
	}
}

static void fr_signal_handler(int sig)
{
	if (g_fr_enabled && g_fr_seq > 0 && g_fr_prefix[0]) {
		mali_uapi_recorder_dump(g_fr_prefix);
	}
	if (sig == SIGSEGV || sig == SIGABRT) {
		signal(sig, SIG_DFL);
		raise(sig);
	}
}

static void fr_alloc_locked(uint32_t capacity, const char *prefix)
{
	free(g_fr_ring);
	free(g_fr_arena);
	g_fr_ring = NULL;
	g_fr_arena = NULL;
	g_fr_cap = 0;
	g_fr_arena_cap = 0;
	g_fr_arena_pos = 0;
	g_fr_seq = 0;
	g_fr_backend_mask = 0;
	g_fr_enabled = 0;

	if (capacity == 0)
		return;
	if (capacity > 65536U)
		capacity = 65536U;

	size_t arena_sz = (size_t)capacity * FR_DEFAULT_ARENA_PER_SLOT;
	if (arena_sz < 65536U)
		arena_sz = 65536U;
	if (arena_sz > 16U * 1024U * 1024U)
		arena_sz = 16U * 1024U * 1024U;

	g_fr_ring = (struct mali_uapi_fr_record *)calloc(capacity, sizeof(*g_fr_ring));
	g_fr_arena = (uint8_t *)calloc(1, arena_sz);
	if (!g_fr_ring || !g_fr_arena) {
		free(g_fr_ring);
		free(g_fr_arena);
		g_fr_ring = NULL;
		g_fr_arena = NULL;
		return;
	}
	g_fr_cap = capacity;
	g_fr_arena_cap = arena_sz;
	if (prefix && prefix[0]) {
		snprintf(g_fr_prefix, sizeof(g_fr_prefix), "%s", prefix);
	} else {
		snprintf(g_fr_prefix, sizeof(g_fr_prefix), "flight_recorder_%d", (int)getpid());
	}
	g_fr_enabled = 1;
}

void mali_uapi_recorder_init(void)
{
	if (__atomic_load_n(&g_fr_inited, __ATOMIC_ACQUIRE))
		return;
	pthread_mutex_lock(&g_fr_lock);
	if (!g_fr_inited) {
		const char *env = getenv("MALI_EMU_FLIGHT_RECORDER");
		const char *file = getenv("MALI_EMU_FLIGHT_RECORDER_FILE");
		if (env && env[0] && atoi(env) > 0) {
			uint32_t cap = (uint32_t)atoi(env);
			if (cap < 64U)
				cap = 64U;
			fr_alloc_locked(cap, file);
			if (!g_fr_atexit_registered) {
				atexit(fr_atexit_dump);
				g_fr_atexit_registered = 1;
			}
			const char *sig_env = getenv("MALI_EMU_FLIGHT_RECORDER_DUMP_ON_SIGNAL");
			if (sig_env && sig_env[0] == '1') {
				signal(SIGUSR2, fr_signal_handler);
				signal(SIGSEGV, fr_signal_handler);
				signal(SIGABRT, fr_signal_handler);
			}
		}
		__atomic_store_n(&g_fr_inited, 1, __ATOMIC_RELEASE);
	}
	pthread_mutex_unlock(&g_fr_lock);
}

void mali_uapi_recorder_configure(uint32_t capacity, const char *dump_prefix)
{
	pthread_mutex_lock(&g_fr_lock);
	fr_alloc_locked(capacity, dump_prefix);
	__atomic_store_n(&g_fr_inited, 1, __ATOMIC_RELEASE);
	pthread_mutex_unlock(&g_fr_lock);
}

bool mali_uapi_recorder_enabled(void)
{
	if (!__atomic_load_n(&g_fr_inited, __ATOMIC_ACQUIRE))
		mali_uapi_recorder_init();
	return __atomic_load_n(&g_fr_enabled, __ATOMIC_RELAXED) != 0;
}

static uint32_t fr_arena_append_locked(const void *data, uint32_t len)
{
	if (!data || len == 0 || !g_fr_arena || len > g_fr_arena_cap)
		return 0;
	if (g_fr_arena_pos + len > g_fr_arena_cap)
		g_fr_arena_pos = 0; /* circular arena wrap */
	uint32_t off = (uint32_t)g_fr_arena_pos;
	memcpy(g_fr_arena + off, data, len);
	g_fr_arena_pos += len;
	return off;
}

static uint32_t fr_append_tlv_locked(uint32_t tag, const void *data, uint32_t len,
				     uint32_t *extra_off, uint32_t *extra_len)
{
	if (!data || len == 0)
		return 0;
	if (len > FR_MAX_CHASE_BYTES)
		len = FR_MAX_CHASE_BYTES;
	uint32_t total = (uint32_t)sizeof(struct mali_uapi_fr_tlv) + len;
	if (g_fr_arena_pos + total > g_fr_arena_cap) {
		if (*extra_len > 0)
			return 0; /* avoid splitting multi-TLV record across wrap */
		g_fr_arena_pos = 0;
	}
	uint32_t off = (uint32_t)g_fr_arena_pos;
	struct mali_uapi_fr_tlv hdr = { .tag = tag, .len = len };
	memcpy(g_fr_arena + g_fr_arena_pos, &hdr, sizeof(hdr));
	g_fr_arena_pos += sizeof(hdr);
	memcpy(g_fr_arena + g_fr_arena_pos, data, len);
	g_fr_arena_pos += len;
	if (*extra_len == 0)
		*extra_off = off;
	*extra_len += total;
	return total;
}

static void fr_chase_extra_locked(uint16_t backend, uint32_t nr, const void *arg,
				  uint32_t *extra_off, uint32_t *extra_len)
{
	if (!arg)
		return;
	if (backend == MALI_UAPI_BACKEND_PANTHOR) {
		if (nr == PANTHOR_IOCTL_NR_VM_BIND) {
			const struct fr_panthor_vm_bind_args *vb =
				(const struct fr_panthor_vm_bind_args *)arg;
			if (vb->ops.array && vb->ops.count > 0 && vb->ops.stride > 0) {
				uint32_t n = vb->ops.count > 32U ? 32U : vb->ops.count;
				uint32_t bytes = n * vb->ops.stride;
				fr_append_tlv_locked(MALI_UAPI_TAG_PANTHOR_VM_BIND_OPS,
						     (const void *)(uintptr_t)vb->ops.array,
						     bytes, extra_off, extra_len);
			}
		} else if (nr == PANTHOR_IOCTL_NR_GROUP_SUBMIT) {
			const struct fr_panthor_group_submit_args *gs =
				(const struct fr_panthor_group_submit_args *)arg;
			if (gs->queue_submits.array && gs->queue_submits.count > 0 &&
			    gs->queue_submits.stride >= sizeof(struct fr_panthor_queue_submit)) {
				uint32_t nq = gs->queue_submits.count > 16U ? 16U : gs->queue_submits.count;
				uint32_t qbytes = nq * gs->queue_submits.stride;
				fr_append_tlv_locked(MALI_UAPI_TAG_PANTHOR_QUEUE_SUBMITS,
						     (const void *)(uintptr_t)gs->queue_submits.array,
						     qbytes, extra_off, extra_len);
				const uint8_t *qbase = (const uint8_t *)(uintptr_t)gs->queue_submits.array;
				for (uint32_t i = 0; i < nq; i++) {
					const struct fr_panthor_queue_submit *qs =
						(const struct fr_panthor_queue_submit *)(qbase + (size_t)i * gs->queue_submits.stride);
					if (qs->syncs.array && qs->syncs.count > 0 && qs->syncs.stride > 0) {
						uint32_t ns = qs->syncs.count > 32U ? 32U : qs->syncs.count;
						fr_append_tlv_locked(MALI_UAPI_TAG_PANTHOR_SYNCS,
								     (const void *)(uintptr_t)qs->syncs.array,
								     ns * qs->syncs.stride,
								     extra_off, extra_len);
					}
				}
			}
		}
	} else if (backend == MALI_UAPI_BACKEND_KBASE) {
		if (nr == KBASE_IOCTL_NR_KCPU_QUEUE_ENQUEUE) {
			const struct fr_kbase_kcpu_enqueue *ke =
				(const struct fr_kbase_kcpu_enqueue *)arg;
			if (ke->addr && ke->nr_commands > 0) {
				uint32_t nc = ke->nr_commands > 32U ? 32U : ke->nr_commands;
				uint32_t cbytes = nc * (uint32_t)sizeof(struct fr_kbase_kcpu_cmd_hdr);
				fr_append_tlv_locked(MALI_UAPI_TAG_KBASE_KCPU_CMDS,
						     (const void *)(uintptr_t)ke->addr,
						     cbytes, extra_off, extra_len);
				const struct fr_kbase_kcpu_cmd_hdr *cmds =
					(const struct fr_kbase_kcpu_cmd_hdr *)(uintptr_t)ke->addr;
				for (uint32_t i = 0; i < nc; i++) {
					/* CQS_WAIT(3), CQS_SET(4), CQS_WAIT_OP(5), CQS_SET_OP(6) */
					if (cmds[i].type >= 3U && cmds[i].type <= 6U &&
					    cmds[i].objs_ptr && cmds[i].nr_objs > 0) {
						uint32_t no = cmds[i].nr_objs > 16U ? 16U : cmds[i].nr_objs;
						uint32_t elem_sz = (cmds[i].type >= 5U) ? 24U : 16U;
						fr_append_tlv_locked(MALI_UAPI_TAG_KBASE_CQS_OBJS,
								     (const void *)(uintptr_t)cmds[i].objs_ptr,
								     no * elem_sz,
								     extra_off, extra_len);
					}
				}
			}
		}
	}
}

void mali_uapi_recorder_record_ioctl(uint16_t backend, int fd, unsigned long req,
				     const void *arg, int ret, int err_no)
{
	if (!mali_uapi_recorder_enabled())
		return;
	pthread_mutex_lock(&g_fr_lock);
	if (!g_fr_enabled || !g_fr_ring || g_fr_cap == 0) {
		pthread_mutex_unlock(&g_fr_lock);
		return;
	}
	uint64_t seq = g_fr_seq++;
	struct mali_uapi_fr_record *rec = &g_fr_ring[seq % g_fr_cap];
	memset(rec, 0, sizeof(*rec));
	rec->seq = seq;
	rec->timestamp_ns = fr_now_ns();
	rec->tid = fr_tid();
	rec->backend = backend;
	rec->op = MALI_UAPI_OP_IOCTL;
	rec->fd = fd;
	rec->ioctl_nr = (uint32_t)_IOC_NR(req);
	rec->ioctl_req = (uint64_t)req;
	rec->ret = ret;
	rec->err_no = err_no;
	g_fr_backend_mask |= (1U << (backend - 1U));

	uint32_t arg_sz = (uint32_t)_IOC_SIZE(req);
	if (arg && arg_sz > 0) {
		if (arg_sz > FR_MAX_ARG_COPY)
			arg_sz = FR_MAX_ARG_COPY;
		rec->arg_offset = fr_arena_append_locked(arg, arg_sz);
		rec->arg_len = arg_sz;
	}
	fr_chase_extra_locked(backend, rec->ioctl_nr, arg, &rec->extra_offset, &rec->extra_len);
	pthread_mutex_unlock(&g_fr_lock);
}

void mali_uapi_recorder_record_op(uint16_t backend, uint16_t op, int fd,
				  uint64_t p0, uint64_t p1, int ret, int err_no)
{
	if (!mali_uapi_recorder_enabled())
		return;
	pthread_mutex_lock(&g_fr_lock);
	if (!g_fr_enabled || !g_fr_ring || g_fr_cap == 0) {
		pthread_mutex_unlock(&g_fr_lock);
		return;
	}
	uint64_t seq = g_fr_seq++;
	struct mali_uapi_fr_record *rec = &g_fr_ring[seq % g_fr_cap];
	memset(rec, 0, sizeof(*rec));
	rec->seq = seq;
	rec->timestamp_ns = fr_now_ns();
	rec->tid = fr_tid();
	rec->backend = backend;
	rec->op = op;
	rec->fd = fd;
	rec->ioctl_req = p0;
	rec->ioctl_nr = (uint32_t)p1;
	rec->ret = ret;
	rec->err_no = err_no;
	g_fr_backend_mask |= (1U << (backend - 1U));
	pthread_mutex_unlock(&g_fr_lock);
}

static const char *fr_ioctl_name(uint16_t backend, uint32_t nr)
{
	if (backend == MALI_UAPI_BACKEND_KBASE)
		return mali_emu_kbase_ioctl_name(nr);
	return mali_emu_drm_ioctl_name(nr);
}

int mali_uapi_recorder_dump(const char *prefix)
{
	pthread_mutex_lock(&g_fr_lock);
	if (!g_fr_ring || g_fr_cap == 0) {
		pthread_mutex_unlock(&g_fr_lock);
		return -EINVAL;
	}
	const char *pfx = (prefix && prefix[0]) ? prefix : g_fr_prefix;
	if (!pfx || !pfx[0])
		pfx = "flight_recorder";

	char bin_path[320], json_path[320];
	snprintf(bin_path, sizeof(bin_path), "%s.bin", pfx);
	snprintf(json_path, sizeof(json_path), "%s.jsonl", pfx);

	uint32_t count = (g_fr_seq < g_fr_cap) ? (uint32_t)g_fr_seq : g_fr_cap;
	uint64_t start_seq = (g_fr_seq > count) ? (g_fr_seq - count) : 0;

	/* Linearize records and compact their referenced arena bytes */
	struct mali_uapi_fr_record *out_recs =
		(struct mali_uapi_fr_record *)calloc(count ? count : 1U, sizeof(*out_recs));
	size_t total_blob = 0;
	for (uint32_t i = 0; i < count; i++) {
		out_recs[i] = g_fr_ring[(start_seq + i) % g_fr_cap];
		total_blob += out_recs[i].arg_len + out_recs[i].extra_len;
	}
	uint8_t *out_arena = total_blob ? (uint8_t *)malloc(total_blob) : NULL;
	size_t wpos = 0;
	for (uint32_t i = 0; i < count; i++) {
		if (out_recs[i].arg_len > 0 &&
		    (size_t)out_recs[i].arg_offset + out_recs[i].arg_len <= g_fr_arena_cap) {
			uint32_t new_off = (uint32_t)wpos;
			memcpy(out_arena + wpos, g_fr_arena + out_recs[i].arg_offset, out_recs[i].arg_len);
			wpos += out_recs[i].arg_len;
			out_recs[i].arg_offset = new_off;
		} else {
			out_recs[i].arg_offset = 0;
			out_recs[i].arg_len = 0;
		}
		if (out_recs[i].extra_len > 0 &&
		    (size_t)out_recs[i].extra_offset + out_recs[i].extra_len <= g_fr_arena_cap) {
			uint32_t new_off = (uint32_t)wpos;
			memcpy(out_arena + wpos, g_fr_arena + out_recs[i].extra_offset, out_recs[i].extra_len);
			wpos += out_recs[i].extra_len;
			out_recs[i].extra_offset = new_off;
		} else {
			out_recs[i].extra_offset = 0;
			out_recs[i].extra_len = 0;
		}
	}

	struct mali_uapi_fr_header hdr;
	hdr.magic[0] = MALI_UAPI_FR_MAGIC0;
	hdr.magic[1] = MALI_UAPI_FR_MAGIC1;
	hdr.magic[2] = MALI_UAPI_FR_MAGIC2;
	hdr.magic[3] = MALI_UAPI_FR_MAGIC3;
	hdr.version = MALI_UAPI_FR_VERSION;
	hdr.backend_mask = g_fr_backend_mask;
	hdr.record_count = count;
	hdr.total_recorded = g_fr_seq;
	hdr.arena_bytes = (uint64_t)wpos;

	int rc = 0;
	FILE *fb = fopen(bin_path, "wb");
	if (!fb) {
		rc = -errno;
	} else {
		fwrite(&hdr, sizeof(hdr), 1, fb);
		if (count > 0)
			fwrite(out_recs, sizeof(*out_recs), count, fb);
		if (wpos > 0 && out_arena)
			fwrite(out_arena, 1, wpos, fb);
		fclose(fb);
	}

	FILE *fj = fopen(json_path, "w");
	if (fj) {
		for (uint32_t i = 0; i < count; i++) {
			const struct mali_uapi_fr_record *r = &out_recs[i];
			const char *bname = (r->backend == MALI_UAPI_BACKEND_KBASE) ? "kbase" : "panthor";
			const char *iname = (r->op == MALI_UAPI_OP_IOCTL)
						? fr_ioctl_name(r->backend, r->ioctl_nr)
						: (r->op == MALI_UAPI_OP_MMAP ? "MMAP"
						   : (r->op == MALI_UAPI_OP_MUNMAP ? "MUNMAP" : "POLL"));
			fprintf(fj,
				"{\"seq\":%llu,\"ts_ns\":%llu,\"tid\":%u,\"backend\":\"%s\","
				"\"op\":%u,\"fd\":%d,\"ioctl_nr\":%u,\"name\":\"%s\","
				"\"ret\":%d,\"errno\":%d,\"arg_len\":%u,\"extra_len\":%u}\n",
				(unsigned long long)r->seq,
				(unsigned long long)r->timestamp_ns,
				r->tid, bname, r->op, r->fd, r->ioctl_nr, iname,
				r->ret, r->err_no, r->arg_len, r->extra_len);
		}
		fclose(fj);
	}

	free(out_arena);
	free(out_recs);
	pthread_mutex_unlock(&g_fr_lock);
	return rc;
}

uint64_t mali_uapi_recorder_total_count(void)
{
	pthread_mutex_lock(&g_fr_lock);
	uint64_t n = g_fr_seq;
	pthread_mutex_unlock(&g_fr_lock);
	return n;
}

void mali_uapi_recorder_reset(void)
{
	pthread_mutex_lock(&g_fr_lock);
	g_fr_seq = 0;
	g_fr_arena_pos = 0;
	g_fr_backend_mask = 0;
	pthread_mutex_unlock(&g_fr_lock);
}
