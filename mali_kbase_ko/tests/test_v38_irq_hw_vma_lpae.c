/*
 * Checkpoint v38 unit tests covering Phase G1 and Phase G2:
 *   - Real IRQ registration/dispatch via lifted backend/gpu/mali_kbase_irq_linux.c
 *   - Real GPU/MMU/PWR fault interrupt handling via lifted device/backend/mali_kbase_device_hw_csf.c
 *   - Real CPU VMA PTE zapping via unmap_mapping_range() + zap_vma_ptes() on MEM_COMMIT shrink
 *   - Real 4-level AArch64 LPAE page-table walking via kbase_ko_lpae_translate()
 */

#include <errno.h>
#include <setjmp.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include <mali_kbase.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <linux/interrupt.h>
#include <device/mali_kbase_device.h>
#include <mmu/mali_kbase_mmu_hw.h>
#include "kbase_ko_lifted_bridge.h"

#define V38_CHECK(cond)                                                               \
	do {                                                                          \
		if (!(cond)) {                                                        \
			fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
			abort();                                                      \
		}                                                                     \
	} while (0)

extern void *kbase_ko_kbdev_create(void);
extern void kbase_ko_kbdev_destroy(void *kbdev_opaque);
extern void kbase_ko_mmio_inject_mmu_fault(struct kbase_device *kbdev, u32 as_nr,
					   u64 fault_addr, u32 fault_status);
extern uint64_t kbase_ko_get_vma_pte_zaps(void);

static sigjmp_buf g_segv_jmp;
static volatile sig_atomic_t g_segv_caught;

static void segv_handler(int sig)
{
	(void)sig;
	g_segv_caught = 1;
	siglongjmp(g_segv_jmp, 1);
}

/* Returns true if reading *addr raises SIGSEGV. */
static bool probe_read_raises_segv(const volatile uint32_t *addr)
{
	struct sigaction sa, old_sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_handler = segv_handler;
	sigemptyset(&sa.sa_mask);
	sa.sa_flags = 0;

	g_segv_caught = 0;
	V38_CHECK(sigaction(SIGSEGV, &sa, &old_sa) == 0);

	if (sigsetjmp(g_segv_jmp, 1) == 0) {
		volatile uint32_t v = *addr;
		(void)v;
	}

	V38_CHECK(sigaction(SIGSEGV, &old_sa, NULL) == 0);
	return g_segv_caught != 0;
}

static void test_lifted_irq_registration_and_fault_dispatch(void)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V38_CHECK(kbdev != NULL);

	/* kbase_install_interrupts() in lifted mali_kbase_irq_linux.c registers IRQs 32, 33, 34. */
	V38_CHECK(kbdev->nr_irqs == 3U);
	V38_CHECK(kbase_ko_irq_is_registered(32U) == 1);
	V38_CHECK(kbase_ko_irq_is_registered(33U) == 1);
	V38_CHECK(kbase_ko_irq_is_registered(34U) == 1);

	/* kbase_synchronize_irqs() calls lifted synchronize_irq() for all 3 lines. */
	kbase_synchronize_irqs(kbdev);

	/* Inject an AS0 MMU fault and raise IRQ 33 -> lifted kbase_mmu_irq_handler(). */
	unsigned long mmu_cnt_before = kbase_ko_irq_get_count(33U);
	kbase_ko_mmio_inject_mmu_fault(kbdev, 0U, 0x000012340000ULL, 0x2C3U);
	V38_CHECK((kbase_reg_read32(kbdev, MMU_CONTROL_ENUM(IRQ_STATUS)) & 1U) == 1U);

	int handled = kbase_ko_irq_raise(33U);
	V38_CHECK(handled >= 1);
	V38_CHECK(kbase_ko_irq_get_count(33U) == mmu_cnt_before + 1UL);
	/* Lifted kbase_mmu_interrupt() masks/handles the fault bit in MMU_IRQ_STATUS. */
	V38_CHECK((kbase_reg_read32(kbdev, MMU_CONTROL_ENUM(IRQ_STATUS)) & 1U) == 0U);

	/* Inject a GPU fault and raise IRQ 34 -> lifted kbase_gpu_irq_handler() -> kbase_gpu_interrupt(). */
	unsigned long gpu_cnt_before = kbase_ko_irq_get_count(34U);
	kbase_ko_mmio_inject_gpu_fault(kbdev, 0x0000CAFE0000ULL, 0x00000042U);
	V38_CHECK((kbase_reg_read32(kbdev, GPU_CONTROL_ENUM(GPU_IRQ_STATUS)) & GPU_FAULT) != 0U);

	handled = kbase_ko_irq_raise(34U);
	V38_CHECK(handled >= 1);
	V38_CHECK(kbase_ko_irq_get_count(34U) == gpu_cnt_before + 1UL);
	/* Lifted kbase_gpu_interrupt() in mali_kbase_device_hw_csf.c clears GPU_FAULT via GPU_IRQ_CLEAR. */
	V38_CHECK((kbase_reg_read32(kbdev, GPU_CONTROL_ENUM(GPU_IRQ_STATUS)) & GPU_FAULT) == 0U);

	/* Releasing kbdev calls lifted kbase_release_interrupts() -> free_irq() for all 3 lines. */
	kbase_ko_kbdev_destroy(kbdev);
	V38_CHECK(kbase_ko_irq_is_registered(32U) == 0);
	V38_CHECK(kbase_ko_irq_is_registered(33U) == 0);
	V38_CHECK(kbase_ko_irq_is_registered(34U) == 0);

	fprintf(stderr, "  [PASS] lifted IRQ registration + MMU/GPU fault dispatch (mali_kbase_irq_linux.c + mali_kbase_device_hw_csf.c)\n");
}

static void test_vma_pte_zap_and_lpae_page_table_walk(void)
{
	struct kbase_device *kbdev = (struct kbase_device *)kbase_ko_kbdev_create();
	V38_CHECK(kbdev != NULL);

	void *lctx = kbase_ko_lifted_open(kbdev, NULL, NULL, NULL, NULL, NULL);
	V38_CHECK(lctx != NULL);
	V38_CHECK(kbase_ko_lifted_ensure_kctx(lctx) == 0);

	/* Allocate a 4-page RW SAME_VA buffer. */
	union kbase_ioctl_mem_alloc alloc_rw;
	memset(&alloc_rw, 0, sizeof(alloc_rw));
	alloc_rw.in.va_pages = 4;
	alloc_rw.in.commit_pages = 4;
	alloc_rw.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			    BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			    BASE_MEM_SAME_VA;
	V38_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_ALLOC, &alloc_rw) == 0);
	uint64_t rw_cookie = alloc_rw.out.gpu_va;
	V38_CHECK(rw_cookie != 0ULL);

	/* Map the 4-page SAME_VA buffer into host CPU space (assigns gpu_va == cpu_ptr and inserts LPAE PTEs). */
	void *cpu_ptr = NULL;
	V38_CHECK(kbase_ko_lifted_mmap(lctx, NULL, 4 * 4096, PROT_READ | PROT_WRITE,
				       MAP_SHARED, (off_t)rw_cookie, &cpu_ptr) == 0);
	V38_CHECK(cpu_ptr != NULL);
	uint64_t rw_va = (uint64_t)(uintptr_t)cpu_ptr;

	/* Verify LPAE page-table walk resolves all 4 pages with write permission. */
	struct kbase_ko_lpae_result res;
	for (uint64_t p = 0; p < 4; p++) {
		V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + p * 4096ULL, true, &res) == 0);
		V38_CHECK(res.status == KBASE_KO_LPAE_OK);
		V38_CHECK(res.writable == true);
		V38_CHECK(res.phys_addr != 0ULL);
		V38_CHECK(res.host_ptr != NULL);
	}

	/* Write distinct sentinel words to each of the 4 pages. */
	volatile uint32_t *words = (volatile uint32_t *)cpu_ptr;
	for (uint32_t p = 0; p < 4; p++)
		words[(p * 4096U) / 4U] = 0x5A000000U | p;

	/* Shrink commit from 4 pages to 2 pages via KBASE_IOCTL_MEM_COMMIT. */
	uint64_t zaps_before = kbase_ko_get_vma_pte_zaps();
	struct kbase_ioctl_mem_commit commit_req;
	memset(&commit_req, 0, sizeof(commit_req));
	commit_req.gpu_addr = rw_va;
	commit_req.pages = 2;
	V38_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_COMMIT, &commit_req) == 0);

	/* Verify unmap_mapping_range() -> zap_vma_ptes() zapped pages 2 and 3. */
	uint64_t zaps_after = kbase_ko_get_vma_pte_zaps();
	V38_CHECK(zaps_after >= zaps_before + 2ULL);

	/* Pages 0 and 1 remain intact and readable. */
	V38_CHECK(words[0] == 0x5A000000U);
	V38_CHECK(words[4096U / 4U] == 0x5A000001U);

	/* Pages 2 and 3 are PROT_NONE guard pages and must trigger real SIGSEGV. */
	V38_CHECK(probe_read_raises_segv(&words[(2U * 4096U) / 4U]) == true);
	V38_CHECK(probe_read_raises_segv(&words[(3U * 4096U) / 4U]) == true);

	/* LPAE walk must now succeed on pages 0..1 and return -EFAULT on shrunk pages 2..3. */
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 0 * 4096ULL, true, &res) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 1 * 4096ULL, true, &res) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 2 * 4096ULL, false, &res) == -EFAULT);
	V38_CHECK(res.status == KBASE_KO_LPAE_TRANSLATION_FAULT);
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 3 * 4096ULL, false, &res) == -EFAULT);
	V38_CHECK(res.status == KBASE_KO_LPAE_TRANSLATION_FAULT);

	/* Regrow back to 4 pages and verify LPAE restores pages 2..3. */
	commit_req.pages = 4;
	V38_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_COMMIT, &commit_req) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 2 * 4096ULL, true, &res) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 3 * 4096ULL, true, &res) == 0);

	V38_CHECK(kbase_ko_lifted_munmap(lctx, cpu_ptr, 4 * 4096) == 0);

	/* Allocate a GPU read-only buffer (no BASE_MEM_PROT_GPU_WR) and verify LPAE permission fault. */
	union kbase_ioctl_mem_alloc alloc_ro;
	memset(&alloc_ro, 0, sizeof(alloc_ro));
	alloc_ro.in.va_pages = 2;
	alloc_ro.in.commit_pages = 2;
	alloc_ro.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR | BASE_MEM_PROT_GPU_RD | BASE_MEM_SAME_VA;
	V38_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_ALLOC, &alloc_ro) == 0);
	uint64_t ro_cookie = alloc_ro.out.gpu_va;
	V38_CHECK(ro_cookie != 0ULL);
	void *ro_cpu = NULL;
	V38_CHECK(kbase_ko_lifted_mmap(lctx, NULL, 2 * 4096, PROT_READ, MAP_SHARED, (off_t)ro_cookie, &ro_cpu) == 0);
	uint64_t ro_va = (uint64_t)(uintptr_t)ro_cpu;

	/* GPU read succeeds, GPU write fails with -EACCES permission fault. */
	V38_CHECK(kbase_ko_lpae_translate(lctx, ro_va, false, &res) == 0);
	V38_CHECK(res.status == KBASE_KO_LPAE_OK);
	V38_CHECK(res.writable == false);
	V38_CHECK(kbase_ko_lpae_translate(lctx, ro_va, true, &res) == -EACCES);
	V38_CHECK(res.status == KBASE_KO_LPAE_PERMISSION_FAULT);

	/* Unmapping a SAME_VA buffer tears down its LPAE page tables via kbase_vma_close(). */
	V38_CHECK(kbase_ko_lifted_munmap(lctx, ro_cpu, 2 * 4096) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, ro_va, false, &res) == -EFAULT);
	V38_CHECK(res.status == KBASE_KO_LPAE_TRANSLATION_FAULT);

	kbase_ko_lifted_close(lctx);
	kbase_ko_kbdev_destroy(kbdev);

	fprintf(stderr, "  [PASS] real VMA PTE zap (SIGSEGV on shrunk tail) + 4-level AArch64 LPAE walk (RW/RO/shrink/free)\n");
}

static void test_relaxed_mmu_parity_with_strict_lpae(void)
{
	/* Sprint 5 S5.1: Verify mali_kbase_ko flat-interval relaxed MMU parity
	 * (RW alloc, shrink/regrow, RO -EACCES, munmap -EFAULT) with lpae_walks == 0. */
	setenv("PANTHOR_MMU_MODE", "relaxed", 1);
	void *kbdev = kbase_ko_kbdev_create();
	V38_CHECK(kbdev != NULL);
	void *lctx = kbase_ko_lifted_open(kbdev, NULL, NULL, NULL, NULL, NULL);
	V38_CHECK(lctx != NULL);
	V38_CHECK(kbase_ko_lifted_ensure_kctx(lctx) == 0);

	union kbase_ioctl_mem_alloc alloc_rw;
	memset(&alloc_rw, 0, sizeof(alloc_rw));
	alloc_rw.in.va_pages = 4;
	alloc_rw.in.commit_pages = 4;
	alloc_rw.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			    BASE_MEM_PROT_GPU_RD | BASE_MEM_PROT_GPU_WR |
			    BASE_MEM_SAME_VA;
	V38_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_ALLOC, &alloc_rw) == 0);
	void *cpu_ptr = NULL;
	V38_CHECK(kbase_ko_lifted_mmap(lctx, NULL, 4 * 4096, PROT_READ | PROT_WRITE,
				       MAP_SHARED, (off_t)alloc_rw.out.gpu_va, &cpu_ptr) == 0);
	uint64_t rw_va = (uint64_t)(uintptr_t)cpu_ptr;

	struct kbase_ko_lpae_result res;
	for (uint64_t p = 0; p < 4; p++) {
		V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + p * 4096ULL, true, &res) == 0);
		V38_CHECK(res.status == KBASE_KO_LPAE_OK && res.writable && res.host_ptr != NULL);
	}

	/* Shrink to 2 pages -> pages 2..3 must fault with -EFAULT in relaxed flat table. */
	struct kbase_ioctl_mem_commit commit_req;
	memset(&commit_req, 0, sizeof(commit_req));
	commit_req.gpu_addr = rw_va;
	commit_req.pages = 2;
	V38_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_COMMIT, &commit_req) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 1 * 4096ULL, true, &res) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 2 * 4096ULL, false, &res) == -EFAULT);
	V38_CHECK(res.status == KBASE_KO_LPAE_TRANSLATION_FAULT);

	/* Regrow back to 4 pages -> pages 2..3 restored in relaxed flat table. */
	commit_req.pages = 4;
	V38_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_COMMIT, &commit_req) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, rw_va + 3 * 4096ULL, true, &res) == 0);
	V38_CHECK(kbase_ko_lifted_munmap(lctx, cpu_ptr, 4 * 4096) == 0);

	/* RO buffer -> read OK, write -EACCES, post-munmap -EFAULT. */
	union kbase_ioctl_mem_alloc alloc_ro;
	memset(&alloc_ro, 0, sizeof(alloc_ro));
	alloc_ro.in.va_pages = 2;
	alloc_ro.in.commit_pages = 2;
	alloc_ro.in.flags = BASE_MEM_PROT_CPU_RD | BASE_MEM_PROT_CPU_WR |
			    BASE_MEM_PROT_GPU_RD | BASE_MEM_SAME_VA;
	V38_CHECK(kbase_ko_lifted_ioctl(lctx, KBASE_IOCTL_MEM_ALLOC, &alloc_ro) == 0);
	void *ro_cpu = NULL;
	V38_CHECK(kbase_ko_lifted_mmap(lctx, NULL, 2 * 4096, PROT_READ, MAP_SHARED,
				       (off_t)alloc_ro.out.gpu_va, &ro_cpu) == 0);
	uint64_t ro_va = (uint64_t)(uintptr_t)ro_cpu;
	V38_CHECK(kbase_ko_lpae_translate(lctx, ro_va, false, &res) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, ro_va, true, &res) == -EACCES);
	V38_CHECK(res.status == KBASE_KO_LPAE_PERMISSION_FAULT);
	V38_CHECK(kbase_ko_lifted_munmap(lctx, ro_cpu, 2 * 4096) == 0);
	V38_CHECK(kbase_ko_lpae_translate(lctx, ro_va, false, &res) == -EFAULT);

	struct kbase_ko_mmu_stats st;
	kbase_ko_lifted_get_mmu_stats(lctx, &st);
	V38_CHECK(st.lpae_walks == 0ULL);
	V38_CHECK(st.flat_mmu_hits >= 8ULL);
	V38_CHECK(st.flat_mmu_misses >= 2ULL);

	kbase_ko_lifted_close(lctx);
	kbase_ko_kbdev_destroy(kbdev);
	fprintf(stderr, "  [PASS] relaxed flat-VMA parity with strict LPAE (lpae_walks=0, flat_hits=%llu, flat_misses=%llu)\n",
		(unsigned long long)st.flat_mmu_hits, (unsigned long long)st.flat_mmu_misses);
}

int main(void)
{
	fprintf(stderr, "=== Checkpoint v38: Real IRQ/HW Faults + VMA PTE Zap + LPAE Walk ===\n");
	setenv("PANTHOR_MMU_MODE", "strict", 1);
	test_lifted_irq_registration_and_fault_dispatch();
	test_vma_pte_zap_and_lpae_page_table_walk();
	test_relaxed_mmu_parity_with_strict_lpae();
	fprintf(stderr, "=== ALL v38 TESTS PASSED ===\n");
	return 0;
}
