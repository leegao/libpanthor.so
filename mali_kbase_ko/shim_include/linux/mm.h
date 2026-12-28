#ifndef _KBASE_SHIM_LINUX_MM_H_
#define _KBASE_SHIM_LINUX_MM_H_

#include <mali_kbase.h>

#ifndef VM_READ
#define VM_READ         0x00000001UL
#define VM_WRITE        0x00000002UL
#define VM_EXEC         0x00000004UL
#define VM_SHARED       0x00000008UL
#define VM_MAYREAD      0x00000010UL
#define VM_MAYWRITE     0x00000020UL
#define VM_MAYEXEC      0x00000040UL
#define VM_MAYSHARE     0x00000080UL
#define VM_PFNMAP       0x00000400UL
#define VM_IO           0x00004000UL
#define VM_DONTEXPAND   0x00040000UL
#define VM_DONTCOPY     0x00020000UL
#define VM_MIXEDMAP     0x10000000UL
#define VM_DONTDUMP     0x04000000UL
#endif

#ifndef VM_FAULT_OOM
#define VM_FAULT_OOM    0x0001U
#define VM_FAULT_SIGBUS 0x0002U
#define VM_FAULT_NOPAGE 0x0100U
#define MM_FILEPAGES 0
#define SHRINK_EMPTY (~0UL - 1)
#endif

#ifndef FOLL_WRITE
#define FOLL_WRITE      0x0001U
#define FOLL_FORCE      0x0010U
#define FOLL_LONGTERM   0x00010000U
#endif

#ifndef FAULT_FLAG_WRITE
#define FAULT_FLAG_WRITE 0x01U
#endif

#ifndef PAGE_SHARED
#define PAGE_SHARED ((pgprot_t)0x3UL)
#endif

#ifndef pgprot_writecombine
#define pgprot_writecombine(prot) (prot)
#endif
#ifndef pgprot_noncached
#define pgprot_noncached(prot) (prot)
#endif
#ifndef pgprot_val
#define pgprot_val(x) (x)
#endif
#ifndef __pgprot
#define __pgprot(x) ((pgprot_t)(x))
#endif

typedef unsigned long vm_flags_t;
typedef unsigned long pgoff_t;

struct vm_area_struct;
struct vm_fault;
struct address_space;

struct vm_operations_struct {
	void (*open)(struct vm_area_struct *area);
	void (*close)(struct vm_area_struct *area);
	vm_fault_t (*fault)(struct vm_fault *vmf);
	int (*mremap)(struct vm_area_struct *area);
	int (*may_split)(struct vm_area_struct *area, unsigned long addr);
};

struct vm_fault {
	struct vm_area_struct *vma;
	unsigned int flags;
	pgoff_t pgoff;
	unsigned long address;
	struct page *page;
};

static inline unsigned long vma_pages(struct vm_area_struct *vma)
{
	return vma ? ((vma->vm_end - vma->vm_start) >> PAGE_SHIFT) : 0;
}

static inline void vm_flags_set(struct vm_area_struct *vma, vm_flags_t flags)
{
	if (vma)
		vma->vm_flags |= flags;
}

static inline void vm_flags_clear(struct vm_area_struct *vma, vm_flags_t flags)
{
	if (vma)
		vma->vm_flags &= ~flags;
}

static inline void mmap_read_lock(struct mm_struct *mm)
{
	if (mm)
		down_read(&mm->mmap_lock);
}

static inline int mmap_read_trylock(struct mm_struct *mm)
{
	return mm ? down_read_trylock(&mm->mmap_lock) : 1;
}

static inline void mmap_read_unlock(struct mm_struct *mm)
{
	if (mm)
		up_read(&mm->mmap_lock);
}

static inline void mmap_write_lock(struct mm_struct *mm)
{
	if (mm)
		down_write(&mm->mmap_lock);
}

static inline void mmap_write_unlock(struct mm_struct *mm)
{
	if (mm)
		up_write(&mm->mmap_lock);
}

static inline void mmap_assert_locked(struct mm_struct *mm)
{
	(void)mm;
}

static inline void mmap_assert_write_locked(struct mm_struct *mm)
{
	(void)mm;
}

static inline void mmgrab(struct mm_struct *mm)
{
	if (mm)
		atomic_inc(&mm->mm_count);
}

static inline void mmdrop(struct mm_struct *mm)
{
	if (mm)
		atomic_dec(&mm->mm_count);
}

static inline bool mmget_not_zero(struct mm_struct *mm)
{
	return mm ? (atomic_inc_return(&mm->mm_users) > 0) : false;
}

static inline void mmput(struct mm_struct *mm)
{
	if (mm)
		atomic_dec(&mm->mm_users);
}

static inline void get_page(struct page *p)
{
	if (p)
		atomic_inc(&p->_refcount);
}

static inline void put_page(struct page *p)
{
	if (p)
		atomic_dec(&p->_refcount);
}

static inline void unpin_user_page(struct page *p)
{
	put_page(p);
}

static inline void unpin_user_pages(struct page **pages, unsigned long npages)
{
	unsigned long i;
	for (i = 0; i < npages; i++)
		unpin_user_page(pages[i]);
}

static inline void unpin_user_pages_dirty_lock(struct page **pages, unsigned long npages,
					       bool make_dirty)
{
	(void)make_dirty;
	unpin_user_pages(pages, npages);
}

static inline void set_page_dirty_lock(struct page *p)
{
	(void)p;
}

static inline void set_page_dirty(struct page *p)
{
	(void)p;
}

/* Runtime-implemented mm/VMA shims in kbase_ko_shim_runtime.c */
vm_fault_t vmf_insert_pfn_prot(struct vm_area_struct *vma, unsigned long addr,
			       unsigned long pfn, pgprot_t pgprot);
vm_fault_t vmf_insert_pfn(struct vm_area_struct *vma, unsigned long addr,
			  unsigned long pfn);
int vm_insert_pfn(struct vm_area_struct *vma, unsigned long addr, unsigned long pfn);
int remap_pfn_range(struct vm_area_struct *vma, unsigned long addr,
		    unsigned long pfn, unsigned long size, pgprot_t prot);
void zap_vma_ptes(struct vm_area_struct *vma, unsigned long address, unsigned long size);
void unmap_mapping_range(struct address_space *mapping, loff_t const holebegin,
			 loff_t const holelen, int even_cows);
long get_user_pages_fast(unsigned long start, int nr_pages, unsigned int gup_flags,
			 struct page **pages);
long pin_user_pages_fast(unsigned long start, int nr_pages, unsigned int gup_flags,
			 struct page **pages);
long get_user_pages_remote(struct mm_struct *mm, unsigned long start, unsigned long nr_pages,
			   unsigned int gup_flags, struct page **pages, int *locked);
long pin_user_pages_remote(struct mm_struct *mm, unsigned long start, unsigned long nr_pages,
			   unsigned int gup_flags, struct page **pages, int *locked);
long get_user_pages(unsigned long start, unsigned long nr_pages, unsigned int gup_flags,
		    struct page **pages);
long pin_user_pages(unsigned long start, unsigned long nr_pages, unsigned int gup_flags,
		    struct page **pages);
struct vm_area_struct *find_vma(struct mm_struct *mm, unsigned long addr);
struct vm_area_struct *vma_lookup(struct mm_struct *mm, unsigned long addr);
void *vmap(struct page **pages, unsigned int count, unsigned long flags, pgprot_t prot);
void vunmap(const void *addr);
struct page *pfn_to_page(unsigned long pfn);
unsigned long page_to_pfn(struct page *p);

#ifndef PFN_DOWN
#define PFN_DOWN(x) ((unsigned long)((x) >> PAGE_SHIFT))
#endif
#ifndef PFN_UP
#define PFN_UP(x) ((unsigned long)(((x) + PAGE_SIZE - 1) >> PAGE_SHIFT))
#endif
#ifndef PFN_PHYS
#define PFN_PHYS(x) ((phys_addr_t)(x) << PAGE_SHIFT)
#endif

static inline unsigned long totalram_pages(void)
{
	return (1024UL * 1024UL); /* 4 GiB virtual RAM baseline */
}

static inline void *page_address(const struct page *page)
{
	return page ? page->va : NULL;
}

#ifndef VM_MAP
#define VM_MAP 0x00000004UL
#endif

#ifndef is_vmalloc_addr
static inline bool is_vmalloc_addr(const void *x)
{
	(void)x;
	return false;
}
#endif

#ifndef offset_in_page
#define offset_in_page(p) ((unsigned long)(p) & ~PAGE_MASK)
#endif

#ifndef ALIGN
#define ALIGN(x, a) (((x) + ((unsigned long)(a) - 1UL)) & ~((unsigned long)(a) - 1UL))
#endif

#ifndef SZ_2M
#define SZ_2M (2UL << 20)
#endif

#ifndef TASK_SIZE
#define TASK_SIZE 0x00007FFFF0000000UL
#endif

#ifndef TASK_UNMAPPED_BASE
#define TASK_UNMAPPED_BASE 0x0000010000000000UL
#endif

#ifndef kbase_mmap_min_addr
#define kbase_mmap_min_addr 0x10000UL
#endif

#ifndef IS_ERR_VALUE
#define IS_ERR_VALUE(x) ((unsigned long)(void *)(x) >= (unsigned long)-4095)
#endif

#ifndef VM_UNMAPPED_AREA_TOPDOWN
#define VM_UNMAPPED_AREA_TOPDOWN 1
#endif

struct vm_unmapped_area_info {
	unsigned long flags;
	unsigned long length;
	unsigned long low_limit;
	unsigned long high_limit;
	unsigned long align_mask;
	unsigned long align_offset;
};

struct ma_state {
	void *tree;
	unsigned long index;
	unsigned long last;
};

#define MA_STATE(name, mt, start, end) 	struct ma_state name = { .tree = (void *)(mt), .index = (start), .last = (end) }

static inline void mas_reset(struct ma_state *mas)
{
	if (mas) {
		mas->index = 0;
		mas->last = 0;
	}
}

int mas_empty_area_rev(struct ma_state *mas, unsigned long min,
		       unsigned long max, unsigned long size);

static inline unsigned long arch_get_mmap_base(unsigned long addr, unsigned long base)
{
	(void)addr;
	return base;
}

static inline unsigned long arch_get_mmap_end(unsigned long addr, unsigned long len,
					      unsigned long flags)
{
	(void)addr;
	(void)len;
	(void)flags;
	return TASK_SIZE;
}

static inline unsigned long kbase_mm_get_unmapped_area_helper(struct mm_struct *mm,
							      struct file *filp,
							      unsigned long addr,
							      unsigned long len,
							      unsigned long pgoff,
							      unsigned long flags)
{
	(void)mm;
	(void)filp;
	(void)addr;
	(void)len;
	(void)pgoff;
	(void)flags;
	return (unsigned long)-ENOMEM;
}

#endif /* _KBASE_SHIM_LINUX_MM_H_ */

