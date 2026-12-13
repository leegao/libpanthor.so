#include "mali_uapi_recorder.h"
#include "mali_emu_log.h"
#include "kbase_ko_host_abi.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *op_name(uint16_t backend, uint16_t op, uint32_t nr)
{
	if (op == MALI_UAPI_OP_IOCTL) {
		return (backend == MALI_UAPI_BACKEND_KBASE)
			? mali_emu_kbase_ioctl_name(nr)
			: mali_emu_drm_ioctl_name(nr);
	}
	if (op == MALI_UAPI_OP_MMAP) return "MMAP";
	if (op == MALI_UAPI_OP_MUNMAP) return "MUNMAP";
	if (op == MALI_UAPI_OP_POLL) return "POLL";
	return "UNKNOWN";
}

static void usage(const char *prog)
{
	fprintf(stderr,
		"Usage: %s [--summary | --replay | --jsonl <out.jsonl>] <flight_recorder.bin>\n",
		prog);
}

int main(int argc, char **argv)
{
	int mode_summary = 1;
	int mode_replay = 0;
	const char *jsonl_out = NULL;
	const char *in_path = NULL;

	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "--summary") == 0) {
			mode_summary = 1;
		} else if (strcmp(argv[i], "--replay") == 0) {
			mode_replay = 1;
		} else if (strcmp(argv[i], "--jsonl") == 0 && i + 1 < argc) {
			jsonl_out = argv[++i];
		} else if (argv[i][0] != '-') {
			in_path = argv[i];
		} else {
			usage(argv[0]);
			return 2;
		}
	}
	if (!in_path) {
		usage(argv[0]);
		return 2;
	}

	FILE *f = fopen(in_path, "rb");
	if (!f) {
		fprintf(stderr, "uapi_replay: failed to open %s: %s\n", in_path, strerror(errno));
		return 1;
	}

	struct mali_uapi_fr_header hdr;
	if (fread(&hdr, sizeof(hdr), 1, f) != 1 ||
	    hdr.magic[0] != MALI_UAPI_FR_MAGIC0 ||
	    hdr.magic[1] != MALI_UAPI_FR_MAGIC1 ||
	    hdr.magic[2] != MALI_UAPI_FR_MAGIC2 ||
	    hdr.magic[3] != MALI_UAPI_FR_MAGIC3 ||
	    hdr.version != MALI_UAPI_FR_VERSION) {
		fprintf(stderr, "uapi_replay: invalid MFR1 header in %s\n", in_path);
		fclose(f);
		return 1;
	}

	struct mali_uapi_fr_record *recs = NULL;
	if (hdr.record_count > 0) {
		recs = (struct mali_uapi_fr_record *)calloc(hdr.record_count, sizeof(*recs));
		if (!recs || fread(recs, sizeof(*recs), hdr.record_count, f) != hdr.record_count) {
			fprintf(stderr, "uapi_replay: truncated records\n");
			free(recs);
			fclose(f);
			return 1;
		}
	}
	uint8_t *arena = NULL;
	if (hdr.arena_bytes > 0) {
		arena = (uint8_t *)malloc((size_t)hdr.arena_bytes);
		if (!arena || fread(arena, 1, (size_t)hdr.arena_bytes, f) != (size_t)hdr.arena_bytes) {
			fprintf(stderr, "uapi_replay: truncated arena\n");
			free(arena);
			free(recs);
			fclose(f);
			return 1;
		}
	}
	fclose(f);

	uint32_t panthor_cnt = 0, kbase_cnt = 0, err_cnt = 0, tlv_cnt = 0;
	for (uint32_t i = 0; i < hdr.record_count; i++) {
		if (recs[i].backend == MALI_UAPI_BACKEND_PANTHOR) panthor_cnt++;
		if (recs[i].backend == MALI_UAPI_BACKEND_KBASE) kbase_cnt++;
		if (recs[i].ret < 0) err_cnt++;
		if (recs[i].extra_len > 0) tlv_cnt++;
	}

	if (mode_summary) {
		printf("MFR1 Flight-Recorder Summary: %s\n", in_path);
		printf("  version=%u records=%u total_recorded=%llu arena_bytes=%llu\n",
		       hdr.version, hdr.record_count,
		       (unsigned long long)hdr.total_recorded,
		       (unsigned long long)hdr.arena_bytes);
		printf("  panthor=%u kbase=%u errors=%u deep_chased_records=%u\n",
		       panthor_cnt, kbase_cnt, err_cnt, tlv_cnt);
	}

	if (jsonl_out) {
		FILE *fj = fopen(jsonl_out, "w");
		if (!fj) {
			fprintf(stderr, "uapi_replay: failed to write %s\n", jsonl_out);
			free(arena);
			free(recs);
			return 1;
		}
		for (uint32_t i = 0; i < hdr.record_count; i++) {
			const struct mali_uapi_fr_record *r = &recs[i];
			fprintf(fj,
				"{\"seq\":%llu,\"tid\":%u,\"backend\":\"%s\",\"name\":\"%s\","
				"\"nr\":%u,\"ret\":%d,\"errno\":%d,\"arg_len\":%u,\"extra_len\":%u}\n",
				(unsigned long long)r->seq, r->tid,
				r->backend == MALI_UAPI_BACKEND_KBASE ? "kbase" : "panthor",
				op_name(r->backend, r->op, r->ioctl_nr),
				r->ioctl_nr, r->ret, r->err_no, r->arg_len, r->extra_len);
		}
		fclose(fj);
	}

	if (mode_replay) {
		uint32_t replayed = 0, matched = 0, diverged = 0;
		if (kbase_cnt > 0) {
			struct kbase_ko_host_abi abi = kbase_ko_host_abi_default();
			struct kbase_ko_device *kdev = kbase_ko_device_create(&abi);
			struct kbase_ko_context *kctx = kdev ? kbase_ko_open(kdev) : NULL;
			if (kdev && kctx) {
				uint8_t arg_buf[512];
				for (uint32_t i = 0; i < hdr.record_count; i++) {
					const struct mali_uapi_fr_record *r = &recs[i];
					if (r->backend != MALI_UAPI_BACKEND_KBASE ||
					    r->op != MALI_UAPI_OP_IOCTL)
						continue;
					void *argp = NULL;
					if (r->arg_len > 0 && r->arg_len <= sizeof(arg_buf) &&
					    (uint64_t)r->arg_offset + r->arg_len <= hdr.arena_bytes) {
						memcpy(arg_buf, arena + r->arg_offset, r->arg_len);
						argp = arg_buf;
					}
					/* Skip pointer-bearing IOCTLs whose raw user pointers aren't remapped */
					if (r->ioctl_nr == 3 || r->ioctl_nr == 47 || r->ioctl_nr == 51)
						continue;
					/* READ_USER_PAGE (nr=60) is a union whose post-ioctl out.val_lo clobbers in.offset. */
					if (r->ioctl_nr == 60 && argp && r->ret >= 0)
						memset(arg_buf, 0, r->arg_len);
					int rc = kbase_ko_ioctl(kctx, (unsigned long)r->ioctl_req, argp);
					replayed++;
					if ((rc >= 0 && r->ret >= 0) || (rc < 0 && r->ret < 0))
						matched++;
					else
						diverged++;
				}
				kbase_ko_close(kctx);
				kbase_ko_device_destroy(kdev);
			}
		}
		printf("Deterministic Replay: replayed=%u matched_status=%u diverged=%u\n",
		       replayed, matched, diverged);
	}

	free(arena);
	free(recs);
	return 0;
}
