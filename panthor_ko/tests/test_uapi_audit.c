/* SPDX-License-Identifier: MIT */
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>

#include "panthor_host_abi.h"
#include "drm/panthor_drm.h"

/* Verify Domain 4 valhall_shader_desc matches mali_kbase_emu.h byte-for-byte. */
_Static_assert(sizeof(struct valhall_shader_desc) == 56,
	       "valhall_shader_desc size mismatch with mali_kbase_emu.h");
_Static_assert(offsetof(struct valhall_shader_desc, shader_va) == 0, "shader_va offset");
_Static_assert(offsetof(struct valhall_shader_desc, shader_size) == 8, "shader_size offset");
_Static_assert(offsetof(struct valhall_shader_desc, nr_registers) == 12, "nr_registers offset");
_Static_assert(offsetof(struct valhall_shader_desc, fau_va) == 16, "fau_va offset");
_Static_assert(offsetof(struct valhall_shader_desc, resources_va) == 24, "resources_va offset");
_Static_assert(offsetof(struct valhall_shader_desc, output_va) == 32, "output_va offset");
_Static_assert(offsetof(struct valhall_shader_desc, workgroup_x) == 40, "workgroup_x offset");
_Static_assert(offsetof(struct valhall_shader_desc, workgroup_y) == 44, "workgroup_y offset");
_Static_assert(offsetof(struct valhall_shader_desc, workgroup_z) == 48, "workgroup_z offset");
_Static_assert(offsetof(struct valhall_shader_desc, flags) == 52, "flags offset");

/* Verify panthor_drm.h v1.9 UAPI constants and struct sizes. */
_Static_assert(DRM_PANTHOR_USER_MMIO_OFFSET_32BIT == (1ULL << 43), "32-bit MMIO offset");
_Static_assert(DRM_PANTHOR_USER_MMIO_OFFSET_64BIT == (1ULL << 56), "64-bit MMIO offset");
_Static_assert(DRM_PANTHOR_DEV_QUERY == 0, "DEV_QUERY id");
_Static_assert(DRM_PANTHOR_VM_BIND == 3, "VM_BIND id");
_Static_assert(DRM_PANTHOR_GROUP_SUBMIT == 9, "GROUP_SUBMIT id");
_Static_assert(DRM_PANTHOR_SET_USER_MMIO_OFFSET == 14, "SET_USER_MMIO_OFFSET id");
_Static_assert(DRM_PANTHOR_BO_SYNC == 15, "BO_SYNC id");
_Static_assert(DRM_PANTHOR_BO_QUERY_INFO == 16, "BO_QUERY_INFO id");

int main(void)
{
	printf("test_uapi_audit: valhall_shader_desc=%zuB, "
	       "panthor_dev_query=%zuB, vm_bind=%zuB, group_submit=%zuB, "
	       "bo_sync=%zuB, bo_query_info=%zuB\n",
	       sizeof(struct valhall_shader_desc),
	       sizeof(struct drm_panthor_dev_query),
	       sizeof(struct drm_panthor_vm_bind),
	       sizeof(struct drm_panthor_group_submit),
	       sizeof(struct drm_panthor_bo_sync),
	       sizeof(struct drm_panthor_bo_query_info));

	CHECK(sizeof(struct drm_panthor_dev_query) == 16);
	CHECK(sizeof(struct drm_panthor_bo_create) == 24);
	CHECK(sizeof(struct drm_panthor_vm_create) == 16);
	CHECK(sizeof(struct drm_panthor_tiler_heap_create) == 40);
	printf("test_uapi_audit: PASS\n");
	return 0;
}
