/* SPDX-License-Identifier: MIT */
/*
 * Core DRM shim header (`ukshim_drm_base.h`) for compiling unmodified Panthor
 * kernel sources (`panthor_hw.c`, `panthor_gpu.c`, `panthor_pwr.c`,
 * `panthor_mmu.c`, `panthor_fw.c`, `panthor_heap.c`, `panthor_sched.c`,
 * `panthor_drv.c`, `panthor_device.c`).
 */
#ifndef UKSHIM_DRM_BASE_H
#define UKSHIM_DRM_BASE_H

#include "linux/ukshim_base.h"
#include "linux/xarray.h"
#include "linux/scatterlist.h"

struct drm_driver;
struct drm_file;
struct drm_device;
struct drm_gem_object;
struct dma_buf;
struct dma_buf_attachment;

struct drm_minor {
	struct drm_device *dev;
	int index;
};

struct drm_device {
	struct device *dev;
	const struct drm_driver *driver;
	struct mutex gem_lru_mutex;
	struct inode *anon_inode;
	struct inode _anon_inode;
	struct drm_minor *render;
	struct drm_minor _render;
	bool unplugged;
};

struct drm_file {
	void *driver_priv;
	u64 client_id;
	struct drm_minor *minor;
	struct xarray object_idr;
	struct xarray syncobj_xa;
	bool idrs_inited;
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

#define DRIVER_GEM              (1U << 0)
#define DRIVER_RENDER           (1U << 1)
#define DRIVER_SYNCOBJ          (1U << 2)
#define DRIVER_SYNCOBJ_TIMELINE (1U << 3)
#define DRM_RENDER_ALLOW        (1U << 0)


typedef int drm_ioctl_t(struct drm_device *dev, void *data, struct drm_file *file_priv);

struct drm_ioctl_desc {
	unsigned int cmd;
	u32 flags;
	drm_ioctl_t *func;
	const char *name;
};

#ifndef DRM_IOCTL_NR
#define DRM_IOCTL_NR(n) _IOC_NR(n)
#endif
#define DRM_IOCTL_DEF_DRV(ioctl, _func, _flags) \
	[DRM_IOCTL_NR(DRM_IOCTL_##ioctl) - DRM_COMMAND_BASE] = { \
		.cmd = DRM_IOCTL_##ioctl, \
		.func = _func, \
		.flags = _flags, \
		.name = #ioctl \
	}

struct drm_driver {
	u32 driver_features;
	int (*open)(struct drm_device *, struct drm_file *);
	void (*postclose)(struct drm_device *, struct drm_file *);
	const struct drm_ioctl_desc *ioctls;
	int num_ioctls;
	const struct file_operations *fops;
	const char *name;
	const char *desc;
	int major;
	int minor;
	struct drm_gem_object *(*gem_create_object)(struct drm_device *dev, size_t size);
	void (*show_fdinfo)(struct drm_printer *p, struct drm_file *f);
	struct drm_gem_object *(*gem_prime_import_sg_table)(struct drm_device *dev, struct dma_buf_attachment *attach, struct sg_table *sgt);
	struct drm_gem_object *(*gem_prime_import)(struct drm_device *dev, struct dma_buf *dma_buf);
};

static inline bool drm_core_check_feature(const struct drm_device *dev, u32 feature)
{
	if (!dev || !dev->driver)
		return true;
	return (dev->driver->driver_features & feature) == feature;
}

static inline bool drm_dev_enter(struct drm_device *dev, int *idx)
{
	*idx = 0;
	return dev ? !dev->unplugged : true;
}

static inline void drm_dev_exit(int idx)
{
	(void)idx;
}

static inline bool drm_dev_is_unplugged(const struct drm_device *dev) { return dev ? dev->unplugged : true; }
static inline bool drm_is_current_master(struct drm_file *f) { (void)f; return true; }
static inline void drm_fdinfo_print_size(struct drm_printer *p, const char *drv, const char *k, const char *r, u64 sz) { (void)p; (void)drv; (void)k; (void)r; (void)sz; }
static inline void drm_show_memory_stats(struct drm_printer *p, struct drm_file *f) { (void)p; (void)f; }
static inline void drm_dev_unplug(struct drm_device *dev)
{
	if (dev)
		dev->unplugged = true;
}

static inline int drm_dev_register(struct drm_device *dev, unsigned long flags)
{
	(void)dev; (void)flags;
	return 0;
}

static inline void drm_dev_unregister(struct drm_device *dev)
{
	(void)dev;
}

static inline void *__devm_drm_dev_alloc(struct device *parent,
					 const struct drm_driver *driver,
					 size_t size, size_t offset)
{
	void *p = kzalloc(size, GFP_KERNEL);
	if (!p)
		return ERR_PTR(-ENOMEM);
	struct drm_device *ddev = (struct drm_device *)((u8 *)p + offset);
	ddev->dev = parent;
	ddev->driver = driver;
	ddev->anon_inode = &ddev->_anon_inode;
	ddev->render = &ddev->_render;
	ddev->_render.dev = ddev;
	mutex_init(&ddev->gem_lru_mutex);
	return p;
}

#define devm_drm_dev_alloc(parent, driver, type, member) \
	((type *)__devm_drm_dev_alloc((parent), (driver), sizeof(type), offsetof(type, member)))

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
#define DRM_DEV_ERROR(dev, fmt, ...) fprintf(stderr, "[drm ERR] " fmt, ##__VA_ARGS__)
#define DRM_DEV_INFO(dev, fmt, ...)  fprintf(stderr, "[drm INFO] " fmt, ##__VA_ARGS__)
#define drm_dbg(drm, fmt, ...)   do { (void)(drm); } while (0)
#define drm_WARN_ON(drm, cond)   ({ (void)(drm); WARN_ON(cond); })
#define drm_WARN_ON_ONCE(drm, cond) ({ (void)(drm); WARN_ON_ONCE(cond); })
#define drm_WARN(drm, cond, fmt, ...) ({ \
	int __r = !!(cond); \
	if (__r) fprintf(stderr, "[drm WARN] " fmt "\n", ##__VA_ARGS__); \
	__r; })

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
#include <linux/dma-buf.h>
#include <linux/shrinker.h>

struct sg_table;
struct drm_vma_offset_node {
	u64 vm_offset;
};

enum drm_gem_object_status {
	DRM_GEM_OBJECT_RESIDENT  = BIT(0),
	DRM_GEM_OBJECT_PURGEABLE = BIT(1),
	DRM_GEM_OBJECT_ACTIVE    = BIT(2),
};

struct drm_gem_object_funcs {
	void (*free)(struct drm_gem_object *obj);
	int (*open)(struct drm_gem_object *obj, struct drm_file *file);
	void (*close)(struct drm_gem_object *obj, struct drm_file *file);
	void (*print_info)(struct drm_printer *p, unsigned int indent,
			   const struct drm_gem_object *obj);
	struct dma_buf *(*export)(struct drm_gem_object *obj, int flags);
	int (*pin)(struct drm_gem_object *obj);
	void (*unpin)(struct drm_gem_object *obj);
	struct sg_table *(*get_sg_table)(struct drm_gem_object *obj);
	int (*vmap)(struct drm_gem_object *obj, struct iosys_map *map);
	void (*vunmap)(struct drm_gem_object *obj, struct iosys_map *map);
	int (*mmap)(struct drm_gem_object *obj, struct vm_area_struct *vma);
	enum drm_gem_object_status (*status)(struct drm_gem_object *obj);
	const struct vm_operations_struct *vm_ops;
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
	unsigned int handle_count;
	struct file *filp;
	struct file _filp;
	struct address_space _mapping;
	struct dma_buf *dma_buf;
	struct dma_buf_attachment *import_attach;
	struct drm_vma_offset_node vma_node;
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

#define drm_gem_for_each_gpuvm_bo(entry__, obj__) \
	list_for_each_entry(entry__, &(obj__)->gpuva.list, list.entry.gem)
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
	obj->_filp.f_mapping = &obj->_mapping;
	obj->filp = &obj->_filp;
	drm_gem_gpuva_init(obj);
}

static inline void drm_gem_object_release(struct drm_gem_object *obj)
{
	if (obj && obj->resv == &obj->_resv)
		dma_resv_fini(&obj->_resv);
}

int drm_gem_object_init(struct drm_device *dev, struct drm_gem_object *obj, size_t size);
int drm_gem_create_mmap_offset(struct drm_gem_object *obj);
u64 drm_vma_node_offset_addr(struct drm_vma_offset_node *node);
struct page **drm_gem_get_pages(struct drm_gem_object *obj);
void drm_gem_put_pages(struct drm_gem_object *obj, struct page **pages, bool dirty, bool accessed);
void *vmap(struct page **pages, unsigned int count, unsigned long flags, pgprot_t prot);
void vunmap(const void *addr);
struct sg_table *drm_prime_pages_to_sg(struct drm_device *dev, struct page **pages, unsigned int nr_pages);

void ukshim_drm_file_init(struct drm_file *filp, struct drm_device *dev, u64 client_id);
void ukshim_drm_file_fini(struct drm_file *filp);
int drm_gem_handle_create(struct drm_file *filp, struct drm_gem_object *obj, u32 *handlep);
int drm_gem_handle_delete(struct drm_file *filp, u32 handle);
struct drm_gem_object *drm_gem_object_lookup(struct drm_file *filp, u32 handle);
struct drm_gem_object *ukshim_drm_gem_lookup_by_mmap_offset(struct drm_file *filp, u64 mmap_offset);
int ukshim_drm_gem_attach_backing(struct drm_gem_object *obj, int fd, void *host_va, uint64_t gpa, size_t size);
int ukshim_drm_gem_get_backing(struct drm_gem_object *obj, int *out_memfd,
			       void **out_host_va, uint64_t *out_gpa, size_t *out_size);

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

static inline int drm_open(struct inode *inode, struct file *filp) { (void)inode; (void)filp; return 0; }
static inline int drm_release(struct inode *inode, struct file *filp) { (void)inode; (void)filp; return 0; }
static inline long drm_ioctl(struct file *filp, unsigned int cmd, unsigned long arg) { (void)filp; (void)cmd; (void)arg; return 0; }
static inline long drm_compat_ioctl(struct file *filp, unsigned int cmd, unsigned long arg) { (void)filp; (void)cmd; (void)arg; return 0; }
static inline __poll_t drm_poll(struct file *filp, struct poll_table_struct *wait) { (void)filp; (void)wait; return 0; }
static inline ssize_t drm_read(struct file *filp, char *buf, size_t count, loff_t *off) { (void)filp; (void)buf; (void)count; (void)off; return 0; }
static inline unsigned long drm_gem_get_unmapped_area(struct file *f, unsigned long a, unsigned long l, unsigned long p, unsigned long fl) { (void)f; (void)a; (void)l; (void)p; (void)fl; return 0; }
static inline int drm_gem_mmap(struct file *filp, struct vm_area_struct *vma) { (void)filp; (void)vma; return 0; }
static inline void drm_show_fdinfo(void *m, struct file *f) { (void)m; (void)f; }
static inline void drm_print_memory_stats(struct drm_printer *p, const struct drm_memory_stats *stats,
					  int status,
					  const char *region)
{
	(void)p; (void)stats; (void)status; (void)region;
}
static inline void drm_gem_print_memory_stats(struct drm_printer *p, struct drm_file *file)
{
	(void)p; (void)file;
}
static inline struct drm_printer drm_info_printer(struct device *dev)
{
	(void)dev;
	struct drm_printer p = { .printfn = NULL, .arg = NULL };
	return p;
}
static inline struct drm_printer drm_debug_printer(const char *prefix)
{
	(void)prefix;
	struct drm_printer p = { .printfn = NULL, .arg = NULL };
	return p;
}
static inline int drm_gem_prime_handle_to_fd(struct drm_device *dev, struct drm_file *filp,
					     u32 handle, u32 flags, int *prime_fd)
{
	(void)dev; (void)filp; (void)handle; (void)flags; (void)prime_fd;
	return -ENOSYS;
}
static inline int drm_gem_prime_fd_to_handle(struct drm_device *dev, struct drm_file *filp,
					     int prime_fd, u32 *handle)
{
	(void)dev; (void)filp; (void)prime_fd; (void)handle;
	return -ENOSYS;
}


#define drm_dbg_driver(drm, fmt, ...) do { (void)(drm); } while (0)
#define drm_printf_indent(p, indent, fmt, ...) do { (void)(p); (void)(indent); } while (0)

static inline struct device *drm_dev_dma_dev(struct drm_device *dev)
{
	return dev ? dev->dev : NULL;
}

static inline int drm_gem_huge_mnt_create(struct drm_device *dev, const char *value)
{
	(void)dev; (void)value;
	return 0;
}

static inline void *drm_gem_get_huge_mnt(struct drm_device *dev)
{
	(void)dev;
	return NULL;
}

static inline void drm_gem_lru_move_tail(struct drm_gem_lru *lru, struct drm_gem_object *obj)
{
	(void)lru; (void)obj;
}

static inline void drm_gem_lru_remove(struct drm_gem_object *obj)
{
	(void)obj;
}

static inline void drm_vma_node_unmap(struct drm_vma_offset_node *node,
				      struct address_space *file_mapping)
{
	(void)node; (void)file_mapping;
}

static inline void drm_gem_vm_open(struct vm_area_struct *vma) { (void)vma; }

static inline void dma_sync_sgtable_for_cpu(struct device *dev, struct sg_table *sgt,
					    enum dma_data_direction dir)
{
	(void)dev; (void)sgt; (void)dir;
}

static inline void drm_prime_gem_destroy(struct drm_gem_object *obj, struct sg_table *sg)
{
	(void)obj; (void)sg;
}

static inline int drm_gem_map_attach(struct dma_buf *dma_buf, struct dma_buf_attachment *attach)
{
	(void)dma_buf; (void)attach;
	return 0;
}

static inline void drm_gem_map_detach(struct dma_buf *dma_buf, struct dma_buf_attachment *attach)
{
	(void)dma_buf; (void)attach;
}

static inline struct sg_table *drm_gem_map_dma_buf(struct dma_buf_attachment *attach,
						   enum dma_data_direction dir)
{
	(void)attach; (void)dir;
	return ERR_PTR(-ENOTSUPP);
}

static inline void drm_gem_unmap_dma_buf(struct dma_buf_attachment *attach,
					 struct sg_table *sgt,
					 enum dma_data_direction dir)
{
	(void)attach; (void)sgt; (void)dir;
}

static inline void drm_gem_dmabuf_release(struct dma_buf *dma_buf) { (void)dma_buf; }
static inline int drm_gem_dmabuf_mmap(struct dma_buf *dma_buf, struct vm_area_struct *vma)
{
	(void)dma_buf; (void)vma;
	return -ENOTSUPP;
}
static inline int drm_gem_dmabuf_vmap(struct dma_buf *dma_buf, struct iosys_map *map)
{
	(void)dma_buf; (void)map;
	return -ENOTSUPP;
}
static inline void drm_gem_dmabuf_vunmap(struct dma_buf *dma_buf, struct iosys_map *map)
{
	(void)dma_buf; (void)map;
}
static inline struct dma_buf *drm_gem_dmabuf_export(struct drm_device *dev,
						    struct dma_buf_export_info *exp_info)
{
	(void)dev; (void)exp_info;
	return ERR_PTR(-ENOTSUPP);
}
static inline struct drm_gem_object *drm_gem_prime_import(struct drm_device *dev,
							  struct dma_buf *dma_buf)
{
	(void)dev; (void)dma_buf;
	return ERR_PTR(-ENOTSUPP);
}
#ifndef DRM_DEBUG
#define DRM_DEBUG(fmt, ...) do { } while (0)
#endif
#endif /* UKSHIM_DRM_BASE_H */
