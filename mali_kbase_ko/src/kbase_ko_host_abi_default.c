#define _GNU_SOURCE
#include "kbase_ko_host_abi.h"
#include "kbase_ko_lifted_bridge.h"
#include "valhall_exec.h"
#include "linux/ukshim_phys_arena.h"

#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
extern void nterp_csf_bridge_invalidate_tlb(void) __attribute__((weak));
#include <sys/eventfd.h>
#include <time.h>
#include <unistd.h>

#define KBASE_PAGE_SIZE 4096ULL
#define KBASE_AS_MAX_MAPS 8192U

struct kbase_mmu_mapping {
	uint64_t gpu_va;
	uint64_t phys;
	void *host_va;
	size_t num_pages;
	uint64_t flags;
	bool active;
};

struct kbase_default_as {
	pthread_mutex_t lock;
	uint32_t va_bits;
	void *lifted_ctx;
	void *kbdev;
	struct kbase_mmu_mapping maps[KBASE_AS_MAX_MAPS];
	uint32_t count;
};

void kbase_ko_default_as_bind_lifted(void *as_handle, void *lifted_ctx, void *kbdev)
{
	struct kbase_default_as *as = (struct kbase_default_as *)as_handle;
	if (!as)
		return;
	pthread_mutex_lock(&as->lock);
	as->lifted_ctx = lifted_ctx;
	as->kbdev = kbdev;
	pthread_mutex_unlock(&as->lock);
}

struct kbase_csf_exec_ctx {
	const struct kbase_ko_host_abi *abi;
	struct kbase_default_as *as;
	struct kbase_ko_exec_ops exec;
	void *abi_ctx;
};

/* Domain 1: OS primitives backed by ukshim_phys_arena + Linux eventfd */

static void *default_alloc_pages(void *ctx, size_t num_pages, uint64_t *out_phys)
{
	(void)ctx;
	if (num_pages == 0)
		return NULL;
	size_t bytes = num_pages * (size_t)KBASE_PAGE_SIZE;
	uint64_t phys = 0;
	void *va = ukshim_phys_alloc_pages(num_pages, &phys);
	if (va) {
		memset(va, 0, bytes);
		if (out_phys)
			*out_phys = phys;
	}
	return va;
}

static void default_free_pages(void *ctx, void *host_va, size_t num_pages)
{
	(void)ctx;
	(void)num_pages;
	if (host_va)
		ukshim_phys_free_pages(host_va, num_pages);
}

static uint64_t default_host_to_phys(void *ctx, void *host_va)
{
	(void)ctx;
	return ukshim_virt_to_phys(host_va);
}

static void *default_phys_to_host(void *ctx, uint64_t phys)
{
	(void)ctx;
	return ukshim_phys_to_virt(phys);
}

static void *default_ioremap(void *ctx, uint64_t phys, size_t size)
{
	(void)ctx;
	(void)size;
	return ukshim_phys_to_virt(phys);
}

static void default_iounmap(void *ctx, void *addr)
{
	(void)ctx;
	(void)addr;
}

static int default_alloc_event_fd(void *ctx)
{
	(void)ctx;
	return eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
}

static void default_signal_event_fd(void *ctx, int fd)
{
	(void)ctx;
	if (fd < 0)
		return;
	uint64_t one = 1;
	ssize_t r = write(fd, &one, sizeof(one));
	(void)r;
}

static int default_wait_event_fd(void *ctx, int fd, int timeout_ms)
{
	(void)ctx;
	if (fd < 0)
		return -EBADF;
	struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
	int rc = poll(&pfd, 1, timeout_ms);
	if (rc > 0 && (pfd.revents & POLLIN)) {
		uint64_t val = 0;
		ssize_t r = read(fd, &val, sizeof(val));
		(void)r;
		return 1;
	}
	return rc;
}

static void default_close_event_fd(void *ctx, int fd)
{
	(void)ctx;
	if (fd >= 0)
		close(fd);
}

static uint64_t default_monotonic_ns(void *ctx)
{
	(void)ctx;
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Domain 2: /dev/mali0 MMU/VM address-space table */

static void *default_create_as(void *ctx, uint32_t va_bits)
{
	(void)ctx;
	struct kbase_default_as *as = (struct kbase_default_as *)calloc(1, sizeof(*as));
	if (!as)
		return NULL;
	pthread_mutex_init(&as->lock, NULL);
	as->va_bits = va_bits ? va_bits : 48U;
	return as;
}

static void default_destroy_as(void *ctx, void *as_handle)
{
	(void)ctx;
	struct kbase_default_as *as = (struct kbase_default_as *)as_handle;
	if (!as)
		return;
	pthread_mutex_destroy(&as->lock);
	free(as);
}

static int default_mmu_map(void *ctx, void *as_handle, uint64_t gpu_va, uint64_t phys,
			   void *host_va, size_t num_pages, uint64_t flags)
{
	(void)ctx;
	struct kbase_default_as *as = (struct kbase_default_as *)as_handle;
	if (!as || !host_va || num_pages == 0)
		return -EINVAL;

	pthread_mutex_lock(&as->lock);
	int slot = -1;
	for (uint32_t i = 0; i < KBASE_AS_MAX_MAPS; i++) {
		if (!as->maps[i].active) {
			slot = (int)i;
			break;
		}
	}
	if (slot < 0) {
		pthread_mutex_unlock(&as->lock);
		return -ENOMEM;
	}
	as->maps[slot].gpu_va = gpu_va;
	as->maps[slot].phys = phys;
	as->maps[slot].host_va = host_va;
	as->maps[slot].num_pages = num_pages;
	as->maps[slot].flags = flags;
	as->maps[slot].active = true;
	if ((uint32_t)slot >= as->count)
		as->count = (uint32_t)slot + 1U;
	pthread_mutex_unlock(&as->lock);
	return 0;
}

static int default_mmu_unmap(void *ctx, void *as_handle, uint64_t gpu_va, size_t num_pages)
{
	(void)ctx;
	(void)num_pages;
	struct kbase_default_as *as = (struct kbase_default_as *)as_handle;
	if (!as)
		return -EINVAL;

	pthread_mutex_lock(&as->lock);
	for (uint32_t i = 0; i < as->count; i++) {
		if (as->maps[i].active && as->maps[i].gpu_va == gpu_va) {
			as->maps[i].active = false;
			break;
		}
	}
	pthread_mutex_unlock(&as->lock);
	return 0;
}

static void default_mmu_flush_tlb(void *ctx, void *as_handle)
{
	if (nterp_csf_bridge_invalidate_tlb) nterp_csf_bridge_invalidate_tlb();
	(void)ctx;
	(void)as_handle;
}

static void *default_mmu_va_to_host(void *ctx, void *as_handle, uint64_t gpu_va,
				    size_t access_bytes)
{
	(void)ctx;
	struct kbase_default_as *as = (struct kbase_default_as *)as_handle;
	if (!as || gpu_va == 0)
		return NULL;
	if (access_bytes == 0)
		access_bytes = 1;

	if (as->lifted_ctx) {
		struct kbase_ko_lpae_result first;
		if (kbase_ko_lpae_translate(as->lifted_ctx, gpu_va, false, &first) != 0 ||
		    !first.host_ptr)
			return NULL;
		uint64_t page_off = gpu_va & (KBASE_PAGE_SIZE - 1ULL);
		if (page_off + access_bytes <= KBASE_PAGE_SIZE)
			return first.host_ptr;
		/* Multi-page span: verify every covered 4 KiB page in the real LPAE page tables. */
		uint64_t first_page_va = gpu_va & ~(KBASE_PAGE_SIZE - 1ULL);
		uint8_t *first_page_host = (uint8_t *)first.host_ptr - page_off;
		bool contiguous = true;
		for (uint64_t pva = first_page_va + KBASE_PAGE_SIZE;
		     pva < gpu_va + access_bytes; pva += KBASE_PAGE_SIZE) {
			struct kbase_ko_lpae_result next;
			if (kbase_ko_lpae_translate(as->lifted_ctx, pva, false, &next) != 0 ||
			    !next.host_ptr)
				return NULL;
			if ((uint8_t *)next.host_ptr != first_page_host + (pva - first_page_va))
				contiguous = false;
		}
		if (contiguous)
			return first.host_ptr;
		void *same_va = kbase_ko_lifted_find_same_va_host(as->lifted_ctx, gpu_va, access_bytes);
		return same_va ? same_va : first.host_ptr;
	}

	pthread_mutex_lock(&as->lock);
	void *res = NULL;
	for (uint32_t i = 0; i < as->count; i++) {
		if (!as->maps[i].active)
			continue;
		uint64_t start = as->maps[i].gpu_va;
		uint64_t end = start + (uint64_t)as->maps[i].num_pages * KBASE_PAGE_SIZE;
		if (gpu_va >= start && gpu_va + access_bytes <= end) {
			res = (uint8_t *)as->maps[i].host_va + (gpu_va - start);
			break;
		}
	}
	pthread_mutex_unlock(&as->lock);
	return res;
}

static uint64_t default_mmu_va_to_phys(void *ctx, void *as_handle, uint64_t gpu_va)
{
	(void)ctx;
	struct kbase_default_as *as = (struct kbase_default_as *)as_handle;
	if (!as || gpu_va == 0)
		return 0;

	if (as->lifted_ctx) {
		struct kbase_ko_lpae_result res;
		return (kbase_ko_lpae_translate(as->lifted_ctx, gpu_va, false, &res) == 0)
			? res.phys_addr
			: 0ULL;
	}

	pthread_mutex_lock(&as->lock);
	uint64_t res = 0;
	for (uint32_t i = 0; i < as->count; i++) {
		if (!as->maps[i].active)
			continue;
		uint64_t start = as->maps[i].gpu_va;
		uint64_t end = start + (uint64_t)as->maps[i].num_pages * KBASE_PAGE_SIZE;
		if (gpu_va >= start && gpu_va < end) {
			res = as->maps[i].phys + (gpu_va - start);
			break;
		}
	}
	pthread_mutex_unlock(&as->lock);
	return res;
}

/* Domain 3: CSF firmware & scheduler backend wired to third_party/csf_emu */

extern void kbase_ko_mmio_record_va_fault(uint64_t gpu_va, uint32_t fault_status);
extern int kbase_ko_irq_raise(unsigned int irq);

static void *kbase_csf_translate_cb(uint64_t gpu_va, size_t access_bytes, void *user)
{
	struct kbase_csf_exec_ctx *ectx = (struct kbase_csf_exec_ctx *)user;
	if (!ectx || !ectx->as)
		return NULL;
	void *host = default_mmu_va_to_host(NULL, ectx->as, gpu_va, access_bytes);
	if (!host && gpu_va != 0ULL) {
		kbase_ko_mmio_record_va_fault(gpu_va, 0x2C3U);
		(void)kbase_ko_irq_raise(33U);
	}
	return host;
}

static bool kbase_csf_lookup_page_cb(uint64_t gpu_va, MaliCsfPageInfo *out_info, void *user_data)
{
	struct kbase_csf_exec_ctx *ectx = (struct kbase_csf_exec_ctx *)user_data;
	if (!ectx || !ectx->as || !ectx->as->lifted_ctx || !out_info)
		return false;
	struct kbase_ko_lpae_result res;
	if (kbase_ko_lpae_translate(ectx->as->lifted_ctx, gpu_va & ~0xFFFULL, false, &res) != 0 ||
	    !res.host_ptr)
		return false;
	uint32_t perms = CSFFW_PERM_READ;
	if (res.writable)
		perms |= CSFFW_PERM_WRITE;
	if (res.executable)
		perms |= CSFFW_PERM_EXEC;
	out_info->host_ptr = res.host_ptr;
	out_info->phys_addr = res.phys_addr;
	out_info->perm_flags = perms;
	out_info->valid = true;
	return true;
}

static void kbase_csf_gpu_run_cb(struct csffw_emu_state *st,
				 const MaliCsfGpuRunInfo *info,
				 void *user)
{
	(void)st;
	struct kbase_csf_exec_ctx *ectx = (struct kbase_csf_exec_ctx *)user;
	if (!ectx || !info)
		return;
	(void)valhall_exec_on_gpu_run(st, info, NULL);
	switch (info->opcode) {
	case 0x04U: /* RUN_COMPUTE */
	case 0x09U: /* RUN_COMPUTE_INDIRECT */
		if (ectx->exec.on_compute)
			ectx->exec.on_compute(ectx->abi_ctx, info);
		break;
	case 0x07U: /* RUN_FRAGMENT */
	case 0x08U: /* RUN_FULLSCREEN */
		if (ectx->exec.on_fragment)
			ectx->exec.on_fragment(ectx->abi_ctx, info);
		break;
	default:
		if (ectx->exec.on_tiler)
			ectx->exec.on_tiler(ectx->abi_ctx, info);
		break;
	}
}

static void *default_create_cs_state(void *ctx)
{
	(void)ctx;
	struct csffw_emu_state *st = (struct csffw_emu_state *)calloc(1, sizeof(*st));
	if (!st)
		return NULL;
	csffw_emu_state_init(st);
	return st;
}

static void default_destroy_cs_state(void *ctx, void *cs_state)
{
	(void)ctx;
	free(cs_state);
}

static void subtract_csf_stats(const MaliCsfExecStats *after,
			       const MaliCsfExecStats *before,
			       MaliCsfExecStats *delta)
{
	if (!delta)
		return;
	delta->nonzero_words = after->nonzero_words - before->nonzero_words;
	delta->run_compute_ops = after->run_compute_ops - before->run_compute_ops;
	delta->run_tiler_idvs_ops = after->run_tiler_idvs_ops - before->run_tiler_idvs_ops;
	delta->run_fragment_ops = after->run_fragment_ops - before->run_fragment_ops;
	delta->run_fullscreen_ops = after->run_fullscreen_ops - before->run_fullscreen_ops;
	delta->run_compute_indirect_ops =
		after->run_compute_indirect_ops - before->run_compute_indirect_ops;
	delta->flush_cache_ops = after->flush_cache_ops - before->flush_cache_ops;
	delta->sync_ops = after->sync_ops - before->sync_ops;
	delta->fault_ops = after->fault_ops - before->fault_ops;
}

static int default_csf_exec_queue(void *ctx, void *as_handle, void *cs_state,
				  const struct kbase_ko_csf_queue_desc *desc,
				  uint64_t *io_extract,
				  bool *out_blocked,
				  MaliCsfExecStats *out_delta)
{
	struct csffw_emu_state *emu = (struct csffw_emu_state *)cs_state;
	struct kbase_default_as *as = (struct kbase_default_as *)as_handle;
	if (!emu || !as || !desc || !io_extract)
		return -EINVAL;
	if (!desc->buffer_gpu_va || desc->buffer_size == 0)
		return 0;

	struct kbase_csf_exec_ctx ectx = {
		.abi = NULL,
		.as = as,
		.exec = desc->exec_ops ? *desc->exec_ops : (struct kbase_ko_exec_ops){ 0 },
		.abi_ctx = ctx,
	};
	csffw_emu_set_va_translator(emu, kbase_csf_translate_cb, &ectx);
	csffw_emu_set_page_lookup(emu, kbase_csf_lookup_page_cb, &ectx);
	csffw_emu_set_gpu_run_hook(emu, kbase_csf_gpu_run_cb, &ectx);
	emu->dump_group_id = desc->group_handle;
	emu->dump_slot_id = desc->csi_index;

	MaliCsfExecStats before = emu->stats;
	uint64_t cur = *io_extract;
	bool blocked = false;
	while (cur < desc->insert_offset) {
		uint64_t ring_off = cur % desc->buffer_size;
		uint64_t rem = desc->insert_offset - cur;
		uint64_t to_wrap = desc->buffer_size - ring_off;
		uint64_t chunk = rem < to_wrap ? rem : to_wrap;
		csffw_emu_execute_ring(emu, desc->buffer_gpu_va + ring_off, (size_t)chunk, 262144U);
		cur += chunk;
		*io_extract = cur;
		if (emu->csi_state == CSFFW_CSI_BLOCKED_SYNC_WAIT) {
			blocked = true;
			break;
		}
	}
	if (out_blocked)
		*out_blocked = blocked;
	subtract_csf_stats(&emu->stats, &before, out_delta);
	return 0;
}

static int default_csf_resume_queue(void *ctx, void *as_handle, void *cs_state,
				    const struct kbase_ko_csf_queue_desc *desc,
				    uint64_t *io_extract,
				    bool *out_blocked,
				    MaliCsfExecStats *out_delta)
{
	struct csffw_emu_state *emu = (struct csffw_emu_state *)cs_state;
	struct kbase_default_as *as = (struct kbase_default_as *)as_handle;
	if (!emu || !as || !desc || !io_extract)
		return -EINVAL;

	struct kbase_csf_exec_ctx ectx = {
		.abi = NULL,
		.as = as,
		.exec = desc->exec_ops ? *desc->exec_ops : (struct kbase_ko_exec_ops){ 0 },
		.abi_ctx = ctx,
	};
	csffw_emu_set_va_translator(emu, kbase_csf_translate_cb, &ectx);
	csffw_emu_set_page_lookup(emu, kbase_csf_lookup_page_cb, &ectx);
	csffw_emu_set_gpu_run_hook(emu, kbase_csf_gpu_run_cb, &ectx);
	emu->dump_group_id = desc->group_handle;
	emu->dump_slot_id = desc->csi_index;

	MaliCsfExecStats before = emu->stats;
	csffw_emu_resume_ring(emu, 0, 262144U);
	bool blocked = (emu->csi_state == CSFFW_CSI_BLOCKED_SYNC_WAIT);
	if (out_blocked)
		*out_blocked = blocked;
	subtract_csf_stats(&emu->stats, &before, out_delta);
	return 0;
}

static void default_csf_ring_doorbell(void *ctx, uint32_t doorbell_id)
{
	(void)ctx;
	(void)doorbell_id;
}

struct kbase_ko_host_abi kbase_ko_host_abi_default(void)
{
	struct kbase_ko_host_abi abi;
	memset(&abi, 0, sizeof(abi));
	abi.abi_version = KBASE_KO_HOST_ABI_VERSION;
	abi.os.alloc_pages = default_alloc_pages;
	abi.os.free_pages = default_free_pages;
	abi.os.host_to_phys = default_host_to_phys;
	abi.os.phys_to_host = default_phys_to_host;
	abi.os.ioremap = default_ioremap;
	abi.os.iounmap = default_iounmap;
	abi.os.alloc_event_fd = default_alloc_event_fd;
	abi.os.signal_event_fd = default_signal_event_fd;
	abi.os.wait_event_fd = default_wait_event_fd;
	abi.os.close_event_fd = default_close_event_fd;
	abi.os.monotonic_ns = default_monotonic_ns;
	abi.mmu.create_as = default_create_as;
	abi.mmu.destroy_as = default_destroy_as;
	abi.mmu.map = default_mmu_map;
	abi.mmu.unmap = default_mmu_unmap;
	abi.mmu.flush_tlb = default_mmu_flush_tlb;
	abi.mmu.va_to_host = default_mmu_va_to_host;
	abi.mmu.va_to_phys = default_mmu_va_to_phys;
	abi.csf.create_cs_state = default_create_cs_state;
	abi.csf.destroy_cs_state = default_destroy_cs_state;
	abi.csf.exec_queue = default_csf_exec_queue;
	abi.csf.resume_queue = default_csf_resume_queue;
	abi.csf.ring_doorbell = default_csf_ring_doorbell;
	return abi;
}
