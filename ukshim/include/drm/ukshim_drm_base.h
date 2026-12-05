/* SPDX-License-Identifier: MIT */
/*
 * Core DRM shim header (`ukshim_drm_base.h`) for compiling unmodified Panthor
 * kernel sources (`panthor_hw.c`, `panthor_gpu.c`, `panthor_pwr.c`, etc.).
 */
#ifndef UKSHIM_DRM_BASE_H
#define UKSHIM_DRM_BASE_H

#include "linux/ukshim_base.h"
#include "linux/xarray.h"
#include "linux/scatterlist.h"

struct drm_driver;
struct drm_device {
	struct device *dev;
	const struct drm_driver *driver;
	struct mutex gem_lru_mutex;
};

struct drm_file {
	void *driver_priv;
	u64 client_id;
};

struct drm_memory_stats {
	u64 shared;
	u64 private;
	u64 resident;
	u64 purgeable;
	u64 active;
};

struct drm_printer {
	void (*printfn)(struct drm_printer *p, const char *fmt, va_list args);
	void *arg;
};

static inline bool drm_dev_enter(struct drm_device *dev, int *idx)
{
	(void)dev;
	*idx = 0;
	return true;
}

static inline void drm_dev_exit(int idx)
{
	(void)idx;
}

static inline void *drmm_kzalloc(struct drm_device *dev, size_t size, gfp_t gfp)
{
	(void)dev;
	return kzalloc(size, gfp);
}

static inline int drmm_mutex_init(struct drm_device *dev, struct mutex *lock)
{
	(void)dev;
	mutex_init(lock);
	return 0;
}

static inline int drmm_add_action_or_reset(struct drm_device *dev,
					   void (*action)(struct drm_device *, void *),
					   void *data)
{
	(void)dev; (void)action; (void)data;
	return 0;
}

#define drm_err(drm, fmt, ...)   fprintf(stderr, "[drm ERR] " fmt "\n", ##__VA_ARGS__)
#define drm_warn(drm, fmt, ...)  fprintf(stderr, "[drm WARN] " fmt "\n", ##__VA_ARGS__)
#define drm_info_once(drm, fmt, ...) drm_info(drm, fmt, ##__VA_ARGS__)
#define drm_info(drm, fmt, ...)  fprintf(stderr, "[drm INFO] " fmt "\n", ##__VA_ARGS__)
#define drm_dbg(drm, fmt, ...)   do { (void)(drm); } while (0)
#define drm_WARN_ON(drm, cond)   ({ (void)(drm); WARN_ON(cond); })
#define drm_WARN_ON_ONCE(drm, cond) ({ (void)(drm); WARN_ON_ONCE(cond); })
#define drm_WARN(drm, cond, fmt, ...) ({ \
	int __r = !!(cond); \
	if (__r) fprintf(stderr, "[drm WARN] " fmt "\n", ##__VA_ARGS__); \
	__r; })

/* Minimal drm_gem_lru & panthor tracepoint no-ops */
struct drm_gem_lru {
	struct list_head list;
	long count;
};

static inline void drm_gem_lru_init(struct drm_gem_lru *lru)
{
	INIT_LIST_HEAD(&lru->list);
	lru->count = 0;
}


#include <linux/kref.h>
#include <linux/dma-resv.h>

struct drm_gem_object;
struct drm_gem_object_funcs {
	void (*free)(struct drm_gem_object *obj);
};

struct drm_gem_object {
	struct kref refcount;
	size_t size;
	struct drm_device *dev;
	const struct drm_gem_object_funcs *funcs;
	struct dma_resv *resv;
	struct dma_resv _resv;
	u64 mmap_offset;
	void *ukshim_backing;
	struct { u64 vm_offset; } vma_node;
	struct {
		struct list_head list;
		struct mutex lock;
	} gpuva;
};

static inline void drm_gem_object_get(struct drm_gem_object *obj)
{
	if (obj)
		kref_get(&obj->refcount);
}

void ukshim_drm_gem_object_free(struct kref *kref);

static inline void drm_gem_object_put(struct drm_gem_object *obj)
{
	if (obj)
		kref_put(&obj->refcount, ukshim_drm_gem_object_free);
}

static inline void drm_gem_gpuva_init(struct drm_gem_object *obj)
{
	INIT_LIST_HEAD(&obj->gpuva.list);
	mutex_init(&obj->gpuva.lock);
}

static inline bool drm_gem_is_imported(const struct drm_gem_object *obj)
{
	(void)obj;
	return false;
}

#define drm_printf(p, fmt, ...) do { (void)(p); fprintf(stderr, fmt, ##__VA_ARGS__); } while (0)
#define drm_dbg_core(drm, fmt, ...) do { (void)(drm); } while (0)
#define drm_WARN_ONCE(drm, cond, fmt, ...) drm_WARN(drm, cond, fmt, ##__VA_ARGS__)


#define drm_gem_for_each_gpuvm_bo(entry__, obj__) 	list_for_each_entry(entry__, &(obj__)->gpuva.list, list.entry.gem)
#define drm_gem_gpuva_assert_lock_held(gpuvm, obj) do { (void)(gpuvm); (void)(obj); } while (0)

static inline void drm_dev_get(struct drm_device *dev) { (void)dev; }
static inline void drm_dev_put(struct drm_device *dev) { (void)dev; }

static inline void drm_gem_private_object_init(struct drm_device *dev,
					       struct drm_gem_object *obj,
					       size_t size)
{
	obj->dev = dev;
	obj->size = size;
	kref_init(&obj->refcount);
	dma_resv_init(&obj->_resv);
	obj->resv = &obj->_resv;
	drm_gem_gpuva_init(obj);
}

static inline void drm_gem_object_release(struct drm_gem_object *obj)
{
	if (obj && obj->resv == &obj->_resv)
		dma_resv_fini(&obj->_resv);
}


struct sg_table;
struct drm_vma_offset_node {
	u64 vm_offset;
};
int drm_gem_object_init(struct drm_device *dev, struct drm_gem_object *obj, size_t size);
int drm_gem_create_mmap_offset(struct drm_gem_object *obj);
u64 drm_vma_node_offset_addr(struct drm_vma_offset_node *node);
struct page **drm_gem_get_pages(struct drm_gem_object *obj);
void drm_gem_put_pages(struct drm_gem_object *obj, struct page **pages, bool dirty, bool accessed);
void *vmap(struct page **pages, unsigned int count, unsigned long flags, pgprot_t prot);
void vunmap(const void *addr);
struct sg_table *drm_prime_pages_to_sg(struct drm_device *dev, struct page **pages, unsigned int nr_pages);


struct dma_buf;
struct dma_buf_attachment;
struct iosys_map;

static inline void *drmm_kmalloc(struct drm_device *dev, size_t size, gfp_t gfp)
{
	(void)dev;
	return kmalloc(size, gfp);
}

static inline void dma_sync_sgtable_for_device(struct device *dev, struct sg_table *sgt,
					       enum dma_data_direction dir)
{
	(void)dev; (void)sgt; (void)dir;
}

static inline void drm_gem_lru_move_tail_locked(struct drm_gem_lru *lru, struct drm_gem_object *obj)
{
	(void)lru; (void)obj;
}

static inline unsigned long drm_gem_lru_scan(struct drm_device *dev, struct drm_gem_lru *lru,
					     unsigned long nr_to_scan,
					     unsigned long *remaining,
					     bool (*shrink)(struct drm_gem_object *obj))
{
	(void)dev; (void)lru; (void)nr_to_scan; (void)remaining; (void)shrink;
	return 0;
}

int drm_gem_vmap(struct drm_gem_object *obj, struct iosys_map *map);
void drm_gem_vunmap(struct drm_gem_object *obj, struct iosys_map *map);
struct drm_gem_object *drm_gem_object_lookup(struct drm_file *filp, u32 handle);

#endif /* UKSHIM_DRM_BASE_H */
