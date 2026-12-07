/* SPDX-License-Identifier: MIT */
#include <linux/kernel.h>
#include <linux/slab.h>
#include <linux/scatterlist.h>
#include <linux/iosys-map.h>
#include <drm/drm_gem.h>

#include "panthor_device.h"
#include "panthor_devfreq.h"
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
	if (bo->exclusive_vm_root_gem) {
		drm_gem_object_put(bo->exclusive_vm_root_gem);
		bo->exclusive_vm_root_gem = NULL;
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

struct drm_gem_object *panthor_gem_create_object(struct drm_device *ddev, size_t size)
{
	struct panthor_device *ptdev = container_of(ddev, struct panthor_device, base);
	struct panthor_gem_object *bo = panthor_gem_create_shim(ptdev, size, 0);
	if (IS_ERR(bo))
		return ERR_CAST(bo);
	return &bo->base;
}

int panthor_gem_create_with_handle(struct drm_file *file,
				   struct drm_device *ddev,
				   struct panthor_vm *exclusive_vm,
				   u64 *size, u32 flags, u32 *handle)
{
	struct panthor_device *ptdev = container_of(ddev, struct panthor_device, base);
	if (!size || !handle)
		return -EINVAL;
	u64 aligned = PAGE_ALIGN(*size ? *size : PAGE_SIZE);
	struct panthor_gem_object *bo = panthor_gem_create_shim(ptdev, (size_t)aligned, flags);
	if (IS_ERR(bo))
		return (int)PTR_ERR(bo);

	if (exclusive_vm) {
		bo->exclusive_vm_root_gem = panthor_vm_root_gem(exclusive_vm);
		drm_gem_object_get(bo->exclusive_vm_root_gem);
		bo->base.resv = bo->exclusive_vm_root_gem->resv;
	}

	/* Eagerly allocate backing pages and mmap offset so mmap/VM_BIND work immediately. */
	struct page **pgs = drm_gem_get_pages(&bo->base);
	if (IS_ERR(pgs)) {
		int err = (int)PTR_ERR(pgs);
		drm_gem_object_put(&bo->base);
		return err;
	}
	bo->backing.pages = pgs;
	drm_gem_create_mmap_offset(&bo->base);

	int ret = drm_gem_handle_create(file, &bo->base, handle);
	drm_gem_object_put(&bo->base);
	if (ret)
		return ret;
	*size = aligned;
	return 0;
}

int panthor_gem_bo_mmap_offset(struct drm_file *file, u32 handle, u64 *offset)
{
	struct drm_gem_object *obj = drm_gem_object_lookup(file, handle);
	if (!obj)
		return -ENOENT;
	int ret = drm_gem_create_mmap_offset(obj);
	if (!ret && offset)
		*offset = drm_vma_node_offset_addr(&obj->vma_node);
	drm_gem_object_put(obj);
	return ret;
}

int panthor_gem_sync(struct drm_gem_object *obj, u32 type, u64 offset, u64 size)
{
	if (!obj)
		return -EINVAL;
	if (type != DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH &&
	    type != DRM_PANTHOR_BO_SYNC_CPU_CACHE_FLUSH_AND_INVALIDATE)
		return -EINVAL;
	if (size == 0)
		return 0;
	if (offset > obj->size || size > obj->size - offset)
		return -EINVAL;
	return 0;
}

void panthor_gem_bo_set_label(struct drm_gem_object *obj, const char *label)
{
	if (!obj)
		return;
	struct panthor_gem_object *bo = to_panthor_bo(obj);
	mutex_lock(&bo->label.lock);
	bo->label.str = label;
	mutex_unlock(&bo->label.lock);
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

int panthor_gem_shrinker_init(struct panthor_device *ptdev) { (void)ptdev; return 0; }
void panthor_gem_shrinker_unplug(struct panthor_device *ptdev) { (void)ptdev; }

int panthor_devfreq_init(struct panthor_device *ptdev) { (void)ptdev; return 0; }
void panthor_devfreq_resume(struct panthor_device *ptdev) { (void)ptdev; }
void panthor_devfreq_suspend(struct panthor_device *ptdev) { (void)ptdev; }
void panthor_devfreq_record_busy(struct panthor_device *ptdev) { (void)ptdev; }
void panthor_devfreq_record_idle(struct panthor_device *ptdev) { (void)ptdev; }
unsigned long panthor_devfreq_get_freq(struct panthor_device *ptdev) { (void)ptdev; return 800000000UL; }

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

void panthor_gem_init(struct panthor_device *ptdev)
{
	(void)ptdev;
}

struct drm_gem_object *panthor_gem_prime_import_sg_table(struct drm_device *ddev,
							 struct dma_buf_attachment *attach,
							 struct sg_table *sgt)
{
	(void)ddev; (void)attach; (void)sgt;
	return ERR_PTR(-ENOSYS);
}

struct drm_gem_object *panthor_gem_prime_import(struct drm_device *ddev,
						struct dma_buf *dma_buf)
{
	(void)ddev; (void)dma_buf;
	return ERR_PTR(-ENOSYS);
}
