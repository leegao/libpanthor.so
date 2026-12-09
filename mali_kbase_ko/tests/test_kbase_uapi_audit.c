#include "kbase_ko_host_abi.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define LOCAL_PAGE_SHIFT 12U
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_mem_flags.h>

#define CHECK(cond) do { \
	if (!(cond)) { \
		fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
		exit(1); \
	} \
} while (0)

int main(void)
{
	/* Verify r54p3 UAPI IOCTL numbers & struct sizes against ARM reference headers */
	CHECK(_IOC_TYPE(KBASE_IOCTL_VERSION_CHECK) == 0x80);
	CHECK(_IOC_NR(KBASE_IOCTL_VERSION_CHECK_RESERVED) == 0);
	CHECK(_IOC_NR(KBASE_IOCTL_SET_FLAGS) == 1);
	CHECK(_IOC_NR(KBASE_IOCTL_GET_GPUPROPS) == 3);
	CHECK(_IOC_NR(KBASE_IOCTL_MEM_ALLOC) == 5);
	CHECK(_IOC_NR(KBASE_IOCTL_MEM_QUERY) == 6);
	CHECK(_IOC_NR(KBASE_IOCTL_MEM_FREE) == 7);
	CHECK(_IOC_NR(KBASE_IOCTL_CS_QUEUE_REGISTER) == 36);
	CHECK(_IOC_NR(KBASE_IOCTL_CS_QUEUE_KICK) == 37);
	CHECK(_IOC_NR(KBASE_IOCTL_CS_QUEUE_BIND) == 39);
	CHECK(_IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_6) == 42);
	CHECK(_IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_18) == 58);
#ifdef KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35
	CHECK(_IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE_1_35) == 58);
	CHECK(_IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE) == 63);
#else
	CHECK(_IOC_NR(KBASE_IOCTL_CS_QUEUE_GROUP_CREATE) == 58);
#endif
	CHECK(_IOC_NR(KBASE_IOCTL_KCPU_QUEUE_CREATE) == 45);
	CHECK(_IOC_NR(KBASE_IOCTL_KCPU_QUEUE_ENQUEUE) == 47);
	CHECK(_IOC_NR(KBASE_IOCTL_CS_TILER_HEAP_INIT) == 48);
	CHECK(_IOC_NR(KBASE_IOCTL_CS_GET_GLB_IFACE) == 51);
	CHECK(_IOC_NR(KBASE_IOCTL_VERSION_CHECK) == 52);
	CHECK(_IOC_NR(KBASE_IOCTL_MEM_ALLOC_EX) == 59);
	CHECK(_IOC_NR(KBASE_IOCTL_READ_USER_PAGE) == 60);

	CHECK(sizeof(struct kbase_ioctl_version_check) == 4);
	CHECK(sizeof(struct kbase_ioctl_set_flags) == 4);
	CHECK(sizeof(struct kbase_ioctl_get_gpuprops) == 16);
	CHECK(sizeof(union kbase_ioctl_mem_alloc) == 32);
	CHECK(sizeof(struct kbase_ioctl_mem_free) == 8);
	CHECK(sizeof(struct kbase_ioctl_cs_queue_register) == 16);
	CHECK(sizeof(union kbase_ioctl_cs_queue_bind) == 16);
	CHECK(sizeof(struct kbase_ioctl_cs_queue_kick) == 8);
	CHECK(sizeof(union kbase_ioctl_cs_get_glb_iface) == 24);
	CHECK(sizeof(struct kbase_ioctl_kcpu_queue_enqueue) == 16);

	/* Special mmap offsets */
	CHECK(BASE_MEM_MAP_TRACKING_HANDLE == (3UL << 12));
	CHECK(BASEP_MEM_CSF_USER_REG_PAGE_HANDLE == (47UL << 12));
	CHECK(BASEP_MEM_CSF_USER_IO_PAGES_HANDLE == (48UL << 12));

	/* Verify TLV GPU property decoding from kbase_ko_device */
	struct kbase_ko_device *dev = kbase_ko_device_create(NULL);
	CHECK(dev != NULL);
	struct kbase_ko_context *kctx = kbase_ko_open(dev);
	CHECK(kctx != NULL);

	struct kbase_ioctl_version_check vc = { 0, 0 };
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK_RESERVED, &vc) == 0);
	CHECK(vc.major == 0 && vc.minor == 0);
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_VERSION_CHECK, &vc) == 0);
	CHECK(vc.major == BASE_UK_VERSION_MAJOR && vc.minor == BASE_UK_VERSION_MINOR);

	struct kbase_ioctl_get_gpuprops gp = { 0, 0, 0 };
	int sz = kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_GPUPROPS, &gp);
	CHECK(sz > 64 && sz <= 1024);

	uint8_t buf[1024];
	gp.buffer = (uintptr_t)buf;
	gp.size = (uint32_t)sz;
	CHECK(kbase_ko_ioctl(kctx, KBASE_IOCTL_GET_GPUPROPS, &gp) == sz);

	uint32_t product_id = 0, shader_present = 0, mmu_features = 0;
	size_t pos = 0;
	while (pos + 4 <= (size_t)sz) {
		uint32_t hdr = 0;
		memcpy(&hdr, buf + pos, 4);
		pos += 4;
		uint32_t id = hdr >> 2;
		uint32_t nbytes = 1U << (hdr & 3U);
		CHECK(pos + nbytes <= (size_t)sz);
		uint64_t val = 0;
		memcpy(&val, buf + pos, nbytes);
		pos += nbytes;
		if (id == KBASE_GPUPROP_PRODUCT_ID) product_id = (uint32_t)val;
		if (id == KBASE_GPUPROP_RAW_SHADER_PRESENT) shader_present = (uint32_t)val;
		if (id == KBASE_GPUPROP_RAW_MMU_FEATURES) mmu_features = (uint32_t)val;
	}
	CHECK(pos == (size_t)sz);
	CHECK(product_id == 0xb802U);
	CHECK(shader_present == 0x7fU);
	CHECK(mmu_features == 0x2830U);

	kbase_ko_close(kctx);
	kbase_ko_device_destroy(dev);
	printf("PASS: test_kbase_uapi_audit (r54p3 IOCTLs, structs, TLV GPU props)\n");
	return 0;
}
