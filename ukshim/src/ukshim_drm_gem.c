/* SPDX-License-Identifier: MIT */
/*
 * GEM backing, shmem page allocation (`memfd_create` + `ukshim_phys_arena`),
 * `vmap`, `sg_table`, and `kmem_cache` runtime for unmodified `panthor_gem.c`
 * and `panthor_mmu.c`.
 */
#include "drm/ukshim_drm_base.h"
#include "linux/scatterlist.h"
#include "linux/iosys-map.h"

#include <stdlib.h>
#include <string.h>

struct ukshim_gem_backing {
	int memfd;
	void *host_va;
	uint64_t gpa;
	size_t size;
	size_t nr_pages;
	struct page **pages;
};

static u64 g_next_mmap_offset = 0x10000000ULL;

int drm_gem_object_init(struct drm_device *dev, struct drm_gem_object *obj, size_t size)
{
	drm_gem_private_object_init(dev, obj, size);
	return 0;
}

int drm_gem_create_mmap_offset(struct drm_gem_object *obj)
{
	if (!obj)
		return -EINVAL;
	if (obj->mmap_offset == 0) {
		obj->mmap_offset = g_next_mmap_offset;
		g_next_mmap_offset += ALIGN(obj->size ? obj->size : PAGE_SIZE, PAGE_SIZE) + PAGE_SIZE;
	}
	return 0;
}

u64 drm_vma_node_offset_addr(struct drm_vma_offset_node *node)
{
	return node ? node->vm_offset : 0;
}

struct page **drm_gem_get_pages(struct drm_gem_object *obj)
{
	if (!obj)
		return ERR_PTR(-EINVAL);

	size_t aligned = ALIGN(obj->size ? obj->size : PAGE_SIZE, PAGE_SIZE);
	size_t nr_pages = aligned >> PAGE_SHIFT;

	struct ukshim_gem_backing *bk = (struct ukshim_gem_backing *)calloc(1, sizeof(*bk));
	if (!bk)
		return ERR_PTR(-ENOMEM);
	bk->memfd = -1;
	bk->size = aligned;
	bk->nr_pages = nr_pages;

	const struct panthor_host_abi *abi = panthor_host_abi_get();
	if (abi && abi->mem_bo_alloc) {
		int ret = abi->mem_bo_alloc(abi->backend_ctx, aligned, 0,
					    &bk->memfd, &bk->host_va, &bk->gpa);
		if (ret != 0) {
			free(bk);
			return ERR_PTR(ret);
		}
	} else {
		bk->host_va = ukshim_phys_alloc_pages(nr_pages, &bk->gpa);
		if (!bk->host_va) {
			free(bk);
			return ERR_PTR(-ENOMEM);
		}
	}

	bk->pages = (struct page **)calloc(nr_pages, sizeof(struct page *));
	if (!bk->pages) {
		if (abi && abi->mem_bo_free && bk->memfd >= 0)
			abi->mem_bo_free(abi->backend_ctx, bk->memfd, bk->host_va, bk->size);
		free(bk);
		return ERR_PTR(-ENOMEM);
	}

	for (size_t i = 0; i < nr_pages; i++) {
		struct page *pg = (struct page *)calloc(1, sizeof(*pg));
		pg->host_va = (uint8_t *)bk->host_va + (i << PAGE_SHIFT);
		pg->gpa = bk->gpa + (i << PAGE_SHIFT);
		pg->order = 0;
		bk->pages[i] = pg;
	}

	obj->ukshim_backing = bk;
	return bk->pages;
}

void drm_gem_put_pages(struct drm_gem_object *obj, struct page **pages,
		       bool dirty, bool accessed)
{
	(void)dirty; (void)accessed;
	if (!obj || !obj->ukshim_backing)
		return;
	struct ukshim_gem_backing *bk = (struct ukshim_gem_backing *)obj->ukshim_backing;
	(void)pages;
	if (bk->pages) {
		for (size_t i = 0; i < bk->nr_pages; i++)
			free(bk->pages[i]);
		free(bk->pages);
	}
	const struct panthor_host_abi *abi = panthor_host_abi_get();
	if (abi && abi->mem_bo_free && bk->memfd >= 0)
		abi->mem_bo_free(abi->backend_ctx, bk->memfd, bk->host_va, bk->size);
	else if (bk->host_va)
		ukshim_phys_free_pages(bk->host_va, bk->nr_pages);
	free(bk);
	obj->ukshim_backing = NULL;
}

void *vmap(struct page **pages, unsigned int count, unsigned long flags, pgprot_t prot)
{
	(void)count; (void)flags; (void)prot;
	/* Our memfd/phys_arena backing is already contiguous in host VA! */
	return (pages && pages[0]) ? pages[0]->host_va : NULL;
}

void vunmap(const void *addr)
{
	(void)addr;
}

struct sg_table *drm_prime_pages_to_sg(struct drm_device *dev,
				       struct page **pages,
				       unsigned int nr_pages)
{
	(void)dev;
	if (!pages || nr_pages == 0)
		return ERR_PTR(-EINVAL);
	struct sg_table *sgt = (struct sg_table *)calloc(1, sizeof(*sgt));
	if (!sgt)
		return ERR_PTR(-ENOMEM);
	sgt->sgl = (struct scatterlist *)calloc(nr_pages, sizeof(struct scatterlist));
	if (!sgt->sgl) {
		free(sgt);
		return ERR_PTR(-ENOMEM);
	}
	sgt->nents = nr_pages;
	sgt->orig_nents = nr_pages;
	for (unsigned int i = 0; i < nr_pages; i++) {
		sgt->sgl[i].dma_address = pages[i]->gpa;
		sgt->sgl[i].length = PAGE_SIZE;
		sgt->sgl[i].page_link = (unsigned long)pages[i];
	}
	return sgt;
}

void sg_free_table(struct sg_table *table)
{
	if (!table)
		return;
	free(table->sgl);
	table->sgl = NULL;
	table->nents = 0;
	table->orig_nents = 0;
}

int dma_map_sgtable(struct device *dev, struct sg_table *sgt,
		    enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev; (void)sgt; (void)dir; (void)attrs;
	return 0;
}

void dma_unmap_sgtable(struct device *dev, struct sg_table *sgt,
		       enum dma_data_direction dir, unsigned long attrs)
{
	(void)dev; (void)sgt; (void)dir; (void)attrs;
}

/* kmem_cache backed by ukshim_phys_arena when size >= PAGE_SIZE (panthor_mmu pt_cache!) */
struct kmem_cache {
	char name[64];
	unsigned int size;
	unsigned int align;
};

struct kmem_cache *kmem_cache_create(const char *name, unsigned int size,
				     unsigned int align, unsigned int flags,
				     void (*ctor)(void *))
{
	(void)flags; (void)ctor;
	struct kmem_cache *c = (struct kmem_cache *)calloc(1, sizeof(*c));
	if (!c)
		return NULL;
	if (name)
		snprintf(c->name, sizeof(c->name), "%s", name);
	c->size = size;
	c->align = align;
	return c;
}

void kmem_cache_destroy(struct kmem_cache *s)
{
	free(s);
}

void *kmem_cache_alloc(struct kmem_cache *s, gfp_t gfp)
{
	if (!s)
		return NULL;
	if (s->size >= PAGE_SIZE) {
		size_t nr = (s->size + PAGE_SIZE - 1) >> PAGE_SHIFT;
		uint64_t gpa = 0;
		void *va = ukshim_phys_alloc_pages(nr, &gpa);
		if (va && (gfp & __GFP_ZERO))
			memset(va, 0, nr << PAGE_SHIFT);
		return va;
	}
	return ukshim_kmalloc(s->size, gfp);
}

void kmem_cache_free(struct kmem_cache *s, void *x)
{
	if (!s || !x)
		return;
	if (s->size >= PAGE_SIZE) {
		size_t nr = (s->size + PAGE_SIZE - 1) >> PAGE_SHIFT;
		ukshim_phys_free_pages(x, nr);
	} else {
		ukshim_kfree(x);
	}
}

int kmem_cache_alloc_bulk(struct kmem_cache *s, gfp_t flags, size_t size, void **p)
{
	for (size_t i = 0; i < size; i++) {
		p[i] = kmem_cache_alloc(s, flags);
		if (!p[i]) {
			for (size_t j = 0; j < i; j++)
				kmem_cache_free(s, p[j]);
			return 0;
		}
	}
	return (int)size;
}

void kmem_cache_free_bulk(struct kmem_cache *s, size_t size, void **p)
{
	for (size_t i = 0; i < size; i++) {
		if (p[i])
			kmem_cache_free(s, p[i]);
	}
}

int drm_gem_vmap(struct drm_gem_object *obj, struct iosys_map *map)
{
	if (!obj || !map)
		return -EINVAL;
	if (!obj->ukshim_backing) {
		struct page **pgs = drm_gem_get_pages(obj);
		if (IS_ERR(pgs))
			return (int)PTR_ERR(pgs);
	}
	struct ukshim_gem_backing *bk = (struct ukshim_gem_backing *)obj->ukshim_backing;
	iosys_map_set_vaddr(map, bk->host_va);
	return 0;
}

void drm_gem_vunmap(struct drm_gem_object *obj, struct iosys_map *map)
{
	(void)obj;
	if (map)
		iosys_map_clear(map);
}

struct drm_gem_object *drm_gem_object_lookup(struct drm_file *filp, u32 handle)
{
	(void)filp; (void)handle;
	return NULL;
}
