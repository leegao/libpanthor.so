/* SPDX-License-Identifier: MIT */
#include <linux/kernel.h>
#include <linux/slab.h>
#include <linux/scatterlist.h>
#include <linux/iosys-map.h>
#include <drm/drm_gem.h>

#include "panthor_device.h"
#include "panthor_gem.h"
#include "panthor_mmu.h"
#include "panthor_fw.h"
#include "panthor_sched.h"

static void panthor_gem_free_object_shim(struct drm_gem_object *obj)
{
	struct panthor_gem_object *bo = to_panthor_bo(obj);

	if (bo->dmap.sgt) {
		sg_free_table(bo->dmap.sgt);
		kfree(bo->dmap.sgt);
		bo->dmap.sgt = NULL;
	}
	if (bo->cmap.vaddr) {
		vunmap(bo->cmap.vaddr);
		bo->cmap.vaddr = NULL;
	}
	if (bo->backing.pages) {
		drm_gem_put_pages(obj, bo->backing.pages, false, false);
		bo->backing.pages = NULL;
	}
	drm_gem_object_release(obj);
	kfree(bo);
}

static const struct drm_gem_object_funcs panthor_gem_shim_funcs = {
	.free = panthor_gem_free_object_shim,
};

struct panthor_gem_object *panthor_gem_create_shim(struct panthor_device *ptdev,
						   size_t size, u32 flags)
{
	struct panthor_gem_object *bo;

	bo = kzalloc(sizeof(*bo), GFP_KERNEL);
	if (!bo)
		return ERR_PTR(-ENOMEM);

	size = PAGE_ALIGN(size ? size : PAGE_SIZE);
	drm_gem_object_init(&ptdev->base, &bo->base, size);
	bo->base.funcs = &panthor_gem_shim_funcs;
	bo->flags = flags;
	mutex_init(&bo->label.lock);
	refcount_set(&bo->backing.pin_count, 0);
	return bo;
}

struct sg_table *panthor_gem_get_dev_sgt(struct panthor_gem_object *bo)
{
	if (!bo)
		return ERR_PTR(-EINVAL);

	if (!bo->backing.pages) {
		bo->backing.pages = drm_gem_get_pages(&bo->base);
		if (IS_ERR(bo->backing.pages)) {
			void *err = bo->backing.pages;
			bo->backing.pages = NULL;
			return ERR_CAST(err);
		}
	}

	if (!bo->dmap.sgt) {
		struct sg_table *sgt = drm_prime_pages_to_sg(bo->base.dev,
							     bo->backing.pages,
							     bo->base.size >> PAGE_SHIFT);
		if (IS_ERR(sgt))
			return sgt;
		bo->dmap.sgt = sgt;
	}
	return bo->dmap.sgt;
}

int panthor_gem_pin(struct panthor_gem_object *bo)
{
	if (!bo)
		return -EINVAL;
	if (!bo->backing.pages) {
		bo->backing.pages = drm_gem_get_pages(&bo->base);
		if (IS_ERR(bo->backing.pages)) {
			int err = PTR_ERR(bo->backing.pages);
			bo->backing.pages = NULL;
			return err;
		}
	}
	refcount_inc(&bo->backing.pin_count);
	return 0;
}

void panthor_gem_unpin(struct panthor_gem_object *bo)
{
	if (bo && refcount_read(&bo->backing.pin_count) > 0)
		(void)refcount_dec_and_test(&bo->backing.pin_count);
}

int panthor_gem_swapin_locked(struct panthor_gem_object *bo)
{
	return IS_ERR(panthor_gem_get_dev_sgt(bo)) ? -ENOMEM : 0;
}

void panthor_gem_update_reclaim_state_locked(struct panthor_gem_object *bo,
					     enum panthor_gem_reclaim_state *old_state)
{
	if (old_state && bo)
		*old_state = bo->reclaim_state;
}

struct panthor_kernel_bo *
panthor_kernel_bo_create(struct panthor_device *ptdev, struct panthor_vm *vm,
			 size_t size, u32 bo_flags, u32 vm_map_flags,
			 u64 gpu_va, const char *name)
{
	struct panthor_kernel_bo *kbo;
	struct panthor_gem_object *bo;
	int ret;

	kbo = kzalloc(sizeof(*kbo), GFP_KERNEL);
	if (!kbo)
		return ERR_PTR(-ENOMEM);

	bo = panthor_gem_create_shim(ptdev, size, bo_flags);
	if (IS_ERR(bo)) {
		kfree(kbo);
		return ERR_CAST(bo);
	}
	bo->label.str = name;
	kbo->obj = &bo->base;

	if (vm) {
		kbo->va_node.start = gpu_va;
		kbo->va_node.size = bo->base.size;
		ret = panthor_vm_alloc_va(panthor_vm_get(vm), gpu_va,
					  bo->base.size, &kbo->va_node);
		if (ret) {
			panthor_vm_put(vm);
			drm_gem_object_put(kbo->obj);
			kfree(kbo);
			return ERR_PTR(ret);
		}
		kbo->vm = vm;

		ret = panthor_vm_map_bo_range(vm, bo, 0, bo->base.size,
					      kbo->va_node.start, vm_map_flags);
		if (ret) {
			panthor_vm_free_va(vm, &kbo->va_node);
			panthor_vm_put(vm);
			drm_gem_object_put(kbo->obj);
			kfree(kbo);
			return ERR_PTR(ret);
		}
	}

	return kbo;
}

void panthor_kernel_bo_destroy(struct panthor_kernel_bo *bo)
{
	if (IS_ERR_OR_NULL(bo))
		return;

	if (bo->kmap) {
		struct iosys_map map = IOSYS_MAP_INIT_VADDR(bo->kmap);
		drm_gem_vunmap(bo->obj, &map);
		bo->kmap = NULL;
	}
	if (bo->vm) {
		panthor_vm_unmap_range(bo->vm, bo->va_node.start, bo->va_node.size);
		panthor_vm_free_va(bo->vm, &bo->va_node);
		panthor_vm_put(bo->vm);
		bo->vm = NULL;
	}
	drm_gem_object_put(bo->obj);
	kfree(bo);
}

struct panthor_gem_object *panthor_dummy_bo_create(struct panthor_device *ptdev)
{
	return panthor_gem_create_shim(ptdev, PAGE_SIZE, 0);
}

__attribute__((weak))
void panthor_sched_report_fw_events(struct panthor_device *ptdev, u32 events)
{
	(void)ptdev;
	(void)events;
}

__attribute__((weak))
void panthor_sched_report_mmu_fault(struct panthor_device *ptdev)
{
	(void)ptdev;
}

__attribute__((weak))
void panthor_sched_prepare_for_vm_destruction(struct panthor_device *ptdev)
{
	(void)ptdev;
}
