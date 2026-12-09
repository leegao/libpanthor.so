#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

#ifndef __user
#define __user
#endif
#include "drm/drm.h"
#include "drm/panthor_drm.h"
#include "generated/kbase_uapi_ioctls_gen.h"
#include "generated/panthor_uapi_ioctls_gen.h"
#include "gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h"
#include "gpu/arm/midgard/mali_kbase_ioctl.h"
#include "mali_emu_log.h"
#include "mali_uapi_recorder.h"
#include <fcntl.h>
#include "panthor_emu.h"

#define CHECK(cond) do { \
	if (!(cond)) { \
		std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		std::abort(); \
	} \
} while (0)

static void test_generated_ioctl_nr_parity() {
	/* Panthor driver IOCTLs */
	CHECK(PANTHOR_IOCTL_NR_DEV_QUERY == _IOC_NR(DRM_IOCTL_PANTHOR_DEV_QUERY));
	CHECK(PANTHOR_IOCTL_NR_VM_CREATE == _IOC_NR(DRM_IOCTL_PANTHOR_VM_CREATE));
	CHECK(PANTHOR_IOCTL_NR_VM_DESTROY == _IOC_NR(DRM_IOCTL_PANTHOR_VM_DESTROY));
	CHECK(PANTHOR_IOCTL_NR_VM_BIND == _IOC_NR(DRM_IOCTL_PANTHOR_VM_BIND));
	CHECK(PANTHOR_IOCTL_NR_VM_GET_STATE == _IOC_NR(DRM_IOCTL_PANTHOR_VM_GET_STATE));
	CHECK(PANTHOR_IOCTL_NR_BO_CREATE == _IOC_NR(DRM_IOCTL_PANTHOR_BO_CREATE));
	CHECK(PANTHOR_IOCTL_NR_BO_MMAP_OFFSET == _IOC_NR(DRM_IOCTL_PANTHOR_BO_MMAP_OFFSET));
	CHECK(PANTHOR_IOCTL_NR_GROUP_CREATE == _IOC_NR(DRM_IOCTL_PANTHOR_GROUP_CREATE));
	CHECK(PANTHOR_IOCTL_NR_GROUP_DESTROY == _IOC_NR(DRM_IOCTL_PANTHOR_GROUP_DESTROY));
	CHECK(PANTHOR_IOCTL_NR_GROUP_SUBMIT == _IOC_NR(DRM_IOCTL_PANTHOR_GROUP_SUBMIT));
	CHECK(PANTHOR_IOCTL_NR_GROUP_GET_STATE == _IOC_NR(DRM_IOCTL_PANTHOR_GROUP_GET_STATE));
	CHECK(PANTHOR_IOCTL_NR_TILER_HEAP_CREATE == _IOC_NR(DRM_IOCTL_PANTHOR_TILER_HEAP_CREATE));
	CHECK(PANTHOR_IOCTL_NR_TILER_HEAP_DESTROY == _IOC_NR(DRM_IOCTL_PANTHOR_TILER_HEAP_DESTROY));
	CHECK(PANTHOR_IOCTL_NR_BO_SET_LABEL == _IOC_NR(DRM_IOCTL_PANTHOR_BO_SET_LABEL));
	CHECK(PANTHOR_IOCTL_NR_SET_USER_MMIO_OFFSET == _IOC_NR(DRM_IOCTL_PANTHOR_SET_USER_MMIO_OFFSET));
	CHECK(PANTHOR_IOCTL_NR_BO_SYNC == _IOC_NR(DRM_IOCTL_PANTHOR_BO_SYNC));
	CHECK(PANTHOR_IOCTL_NR_BO_QUERY_INFO == _IOC_NR(DRM_IOCTL_PANTHOR_BO_QUERY_INFO));

	/* DRM core / PRIME / Syncobj IOCTLs */
	CHECK(DRM_CORE_IOCTL_NR_VERSION == _IOC_NR(DRM_IOCTL_VERSION));
	CHECK(DRM_CORE_IOCTL_NR_GEM_CLOSE == _IOC_NR(DRM_IOCTL_GEM_CLOSE));
	CHECK(DRM_CORE_IOCTL_NR_GET_CAP == _IOC_NR(DRM_IOCTL_GET_CAP));
	CHECK(DRM_CORE_IOCTL_NR_PRIME_HANDLE_TO_FD == _IOC_NR(DRM_IOCTL_PRIME_HANDLE_TO_FD));
	CHECK(DRM_CORE_IOCTL_NR_PRIME_FD_TO_HANDLE == _IOC_NR(DRM_IOCTL_PRIME_FD_TO_HANDLE));
	CHECK(DRM_CORE_IOCTL_NR_SYNCOBJ_CREATE == _IOC_NR(DRM_IOCTL_SYNCOBJ_CREATE));
	CHECK(DRM_CORE_IOCTL_NR_SYNCOBJ_DESTROY == _IOC_NR(DRM_IOCTL_SYNCOBJ_DESTROY));
	CHECK(DRM_CORE_IOCTL_NR_SYNCOBJ_WAIT == _IOC_NR(DRM_IOCTL_SYNCOBJ_WAIT));
	CHECK(DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_WAIT == _IOC_NR(DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT));
	CHECK(DRM_CORE_IOCTL_NR_SYNCOBJ_TIMELINE_SIGNAL == _IOC_NR(DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL));

	/* Mali Kbase & CSF IOCTLs */
	CHECK(KBASE_IOCTL_NR_VERSION_CHECK_RESERVED == _IOC_NR(KBASE_IOCTL_VERSION_CHECK_RESERVED));
	CHECK(KBASE_IOCTL_NR_SET_FLAGS == _IOC_NR(KBASE_IOCTL_SET_FLAGS));
	CHECK(KBASE_IOCTL_NR_GET_GPUPROPS == _IOC_NR(KBASE_IOCTL_GET_GPUPROPS));
	CHECK(KBASE_IOCTL_NR_MEM_ALLOC == _IOC_NR(KBASE_IOCTL_MEM_ALLOC));
	CHECK(KBASE_IOCTL_NR_MEM_FREE == _IOC_NR(KBASE_IOCTL_MEM_FREE));
	CHECK(KBASE_IOCTL_NR_MEM_ALLOC_EX == _IOC_NR(KBASE_IOCTL_MEM_ALLOC_EX));
	CHECK(KBASE_IOCTL_NR_CS_QUEUE_REGISTER == _IOC_NR(KBASE_IOCTL_CS_QUEUE_REGISTER));
	CHECK(KBASE_IOCTL_NR_CS_QUEUE_KICK == _IOC_NR(KBASE_IOCTL_CS_QUEUE_KICK));
	CHECK(KBASE_IOCTL_NR_CS_QUEUE_BIND == _IOC_NR(KBASE_IOCTL_CS_QUEUE_BIND));
	CHECK(KBASE_IOCTL_NR_KCPU_QUEUE_CREATE == _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_CREATE));
	CHECK(KBASE_IOCTL_NR_KCPU_QUEUE_ENQUEUE == _IOC_NR(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE));
	CHECK(KBASE_IOCTL_NR_CS_TILER_HEAP_INIT == _IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_INIT));
	CHECK(KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE_1_6 == _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6));
	CHECK(KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE_1_18 == _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_18));
#ifdef KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35
	CHECK(KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE == _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE));
#else
	CHECK(KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE_1_18 == _IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE));
#endif

	/* Verify name lookup helpers */
	CHECK(std::strcmp(mali_emu_drm_ioctl_name(PANTHOR_IOCTL_NR_VM_BIND), "DRM_IOCTL_PANTHOR_VM_BIND") == 0);
	CHECK(std::strcmp(mali_emu_drm_ioctl_name(PANTHOR_IOCTL_NR_BO_CREATE), "DRM_IOCTL_PANTHOR_BO_CREATE") == 0);
	CHECK(std::strcmp(mali_emu_kbase_ioctl_name(KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE_1_18),
			   "KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_18") == 0);
	CHECK(std::strcmp(mali_emu_kbase_ioctl_name(KBASE_IOCTL_NR_CS_QUEUE_GROUP_CREATE),
			   "KBASE_IOCTL_CS_QUEUE_GROUP_CREATE") == 0);
}

static void test_recorder_vm_bind_tlv_capture() {
	std::string prefix = "./v21_fr_vm_bind_test_" + std::to_string(getpid());
	mali_uapi_recorder_configure(64, prefix.c_str());
	mali_uapi_recorder_reset();
	CHECK(mali_uapi_recorder_enabled());

	/* 1. Record VM_BIND (0x43) with 2 vm_bind_op entries */
	struct drm_panthor_vm_bind_op ops[2];
	std::memset(ops, 0, sizeof(ops));
	ops[0].flags = DRM_PANTHOR_VM_BIND_OP_TYPE_MAP;
	ops[0].bo_handle = 7;
	ops[0].bo_offset = 0;
	ops[0].va = 0x10000000ULL;
	ops[0].size = 0x4000ULL;

	ops[1].flags = DRM_PANTHOR_VM_BIND_OP_TYPE_UNMAP;
	ops[1].va = 0x20000000ULL;
	ops[1].size = 0x8000ULL;

	struct drm_panthor_vm_bind vb;
	std::memset(&vb, 0, sizeof(vb));
	vb.vm_id = 1;
	vb.flags = DRM_PANTHOR_VM_BIND_ASYNC;
	vb.ops.stride = sizeof(ops[0]);
	vb.ops.count = 2;
	vb.ops.array = (uintptr_t)ops;

	mali_uapi_recorder_record_ioctl(MALI_UAPI_BACKEND_PANTHOR, 10,
					DRM_IOCTL_PANTHOR_VM_BIND, &vb, 0, 0);

	/* 2. Record BO_CREATE (0x45) — must NOT trigger VM_BIND TLV chasing */
	struct drm_panthor_bo_create bc;
	std::memset(&bc, 0, sizeof(bc));
	bc.size = 0x10000ULL;
	bc.flags = 0;
	bc.exclusive_vm_id = 1;
	bc.handle = 7;
	mali_uapi_recorder_record_ioctl(MALI_UAPI_BACKEND_PANTHOR, 10,
					DRM_IOCTL_PANTHOR_BO_CREATE, &bc, 0, 0);

	CHECK(mali_uapi_recorder_dump(prefix.c_str()) == 0);
	mali_uapi_recorder_configure(0, nullptr);

	std::string bin_path = prefix + ".bin";
	std::string jsonl_path = prefix + ".jsonl";
	FILE *f = std::fopen(bin_path.c_str(), "rb");
	CHECK(f != nullptr);

	struct mali_uapi_fr_header hdr;
	CHECK(std::fread(&hdr, sizeof(hdr), 1, f) == 1);
	CHECK(hdr.magic[0] == MALI_UAPI_FR_MAGIC0 && hdr.magic[3] == MALI_UAPI_FR_MAGIC3);
	CHECK(hdr.record_count == 2);

	std::vector<struct mali_uapi_fr_record> recs(hdr.record_count);
	CHECK(std::fread(recs.data(), sizeof(struct mali_uapi_fr_record), hdr.record_count, f) == hdr.record_count);

	std::vector<uint8_t> arena(hdr.arena_bytes);
	if (hdr.arena_bytes > 0) {
		CHECK(std::fread(arena.data(), 1, hdr.arena_bytes, f) == hdr.arena_bytes);
	}
	std::fclose(f);

	/* Validate VM_BIND record TLV */
	CHECK(recs[0].ioctl_nr == PANTHOR_IOCTL_NR_VM_BIND);
	CHECK(recs[0].extra_len == sizeof(struct mali_uapi_fr_tlv) + sizeof(ops));
	CHECK(recs[0].extra_offset + recs[0].extra_len <= arena.size());

	struct mali_uapi_fr_tlv tlv;
	std::memcpy(&tlv, arena.data() + recs[0].extra_offset, sizeof(tlv));
	CHECK(tlv.tag == MALI_UAPI_TAG_PANTHOR_VM_BIND_OPS);
	CHECK(tlv.len == sizeof(ops));

	struct drm_panthor_vm_bind_op captured[2];
	std::memcpy(captured, arena.data() + recs[0].extra_offset + sizeof(tlv), sizeof(captured));
	CHECK(captured[0].bo_handle == 7 && captured[0].va == 0x10000000ULL && captured[0].size == 0x4000ULL);
	CHECK(captured[1].va == 0x20000000ULL && captured[1].size == 0x8000ULL);

	/* Validate BO_CREATE record has zero extra TLV bytes */
	CHECK(recs[1].ioctl_nr == PANTHOR_IOCTL_NR_BO_CREATE);
	CHECK(recs[1].extra_len == 0);

	std::remove(bin_path.c_str());
	std::remove(jsonl_path.c_str());
}

static void test_panthor_bo_sync_and_query_info() {
	setenv("PANTHOR_EMU_FW_DIR", PANTHOR_TEST_FW_DIR, 1);
	int fd = panthor_emu_open_drm("/dev/dri/renderD128", O_RDWR, 0);
	CHECK(fd >= 0);

	/* Create a 16 KiB BO */
	struct drm_panthor_bo_create bc;
	std::memset(&bc, 0, sizeof(bc));
	bc.size = 16384;
	bc.flags = DRM_PANTHOR_BO_NO_MMAP;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_CREATE, &bc) == 0);
	CHECK(bc.handle > 0);

	/* Valid BO_QUERY_INFO */
	struct drm_panthor_bo_query_info qi;
	std::memset(&qi, 0, sizeof(qi));
	qi.handle = bc.handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_QUERY_INFO, &qi) == 0);
	CHECK(qi.create_flags == DRM_PANTHOR_BO_NO_MMAP);
	(void)qi.extra_flags;

	/* Invalid handle BO_QUERY_INFO -> -ENOENT */
	struct drm_panthor_bo_query_info bad_qi;
	std::memset(&bad_qi, 0, sizeof(bad_qi));
	bad_qi.handle = 0xdeadbeefU;
	int r = panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_QUERY_INFO, &bad_qi);
	CHECK(r < 0 && errno == ENOENT);

	/* Valid BO_SYNC (clean + invalidate within bounds) */
	struct drm_panthor_bo_sync_op sync_ops[2];
	std::memset(sync_ops, 0, sizeof(sync_ops));
	sync_ops[0].type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH;
	sync_ops[0].handle = bc.handle;
	sync_ops[0].offset = 0;
	sync_ops[0].size = 4096;
	sync_ops[1].type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH_AND_INVALIDATE;
	sync_ops[1].handle = bc.handle;
	sync_ops[1].offset = 4096;
	sync_ops[1].size = 4096;

	struct drm_panthor_bo_sync bs;
	std::memset(&bs, 0, sizeof(bs));
	bs.ops.stride = sizeof(sync_ops[0]);
	bs.ops.count = 2;
	bs.ops.array = (uintptr_t)sync_ops;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_SYNC, &bs) == 0);

	/* Zero-op BO_SYNC -> succeeds cleanly */
	struct drm_panthor_bo_sync empty_bs;
	std::memset(&empty_bs, 0, sizeof(empty_bs));
	empty_bs.ops.stride = sizeof(sync_ops[0]);
	empty_bs.ops.count = 0;
	empty_bs.ops.array = 0;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_SYNC, &empty_bs) == 0);

	/* Invalid handle BO_SYNC -> fails with ENOENT */
	struct drm_panthor_bo_sync_op bad_handle_op;
	std::memset(&bad_handle_op, 0, sizeof(bad_handle_op));
	bad_handle_op.type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH;
	bad_handle_op.handle = 999999U;
	bad_handle_op.offset = 0;
	bad_handle_op.size = 4096;
	bs.ops.count = 1;
	bs.ops.array = (uintptr_t)&bad_handle_op;
	r = panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_SYNC, &bs);
	CHECK(r < 0 && errno == ENOENT);

	/* Out-of-bounds BO_SYNC -> fails with EINVAL */
	struct drm_panthor_bo_sync_op oob_op;
	std::memset(&oob_op, 0, sizeof(oob_op));
	oob_op.type = DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH;
	oob_op.handle = bc.handle;
	oob_op.offset = 16384;
	oob_op.size = 4096;
	bs.ops.count = 1;
	bs.ops.array = (uintptr_t)&oob_op;
	r = panthor_emu_ioctl_drm(fd, DRM_IOCTL_PANTHOR_BO_SYNC, &bs);
	CHECK(r < 0 && errno == EINVAL);

	/* Close BO and fd */
	struct drm_gem_close gc;
	std::memset(&gc, 0, sizeof(gc));
	gc.handle = bc.handle;
	CHECK(panthor_emu_ioctl_drm(fd, DRM_IOCTL_GEM_CLOSE, &gc) == 0);
	panthor_emu_close_drm(fd);
}

int main() {
	test_generated_ioctl_nr_parity();
	test_recorder_vm_bind_tlv_capture();
	test_panthor_bo_sync_and_query_info();
	std::printf("test_v21_uapi_recorder_and_ioctls: ALL PASSED\n");
	return 0;
}
