#ifndef KBASE_CTS_COMMON_HPP
#define KBASE_CTS_COMMON_HPP

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

extern "C" {
#include "kbase_ko_host_abi.h"
}

#include <gpu/arm/midgard/mali_base_kernel.h>
#include <gpu/arm/midgard/mali_kbase_ioctl.h>
#include <gpu/arm/midgard/mali_kbase_mem_flags.h>
#include <gpu/arm/midgard/csf/mali_base_csf_kernel.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_ioctl.h>
#include <gpu/arm/midgard/csf/mali_kbase_csf_mem_flags.h>

namespace kbase_cts {

inline int g_pass = 0;
inline int g_fail = 0;

inline void check_impl(bool cond, const char *expr, const char *file, int line)
{
	if (cond) {
		g_pass++;
	} else {
		std::fprintf(stderr, "FAIL [%s:%d]: %s (errno=%d: %s)\n",
			     file, line, expr, errno, std::strerror(errno));
		g_fail++;
	}
}

#define CTS_CHECK(expr) ::kbase_cts::check_impl((expr), #expr, __FILE__, __LINE__)

inline int summary(const char *suite_name)
{
	std::printf("[%s] pass=%d fail=%d\n", suite_name, g_pass, g_fail);
	return g_fail == 0 ? 0 : 1;
}

class KbaseSession {
public:
	KbaseSession()
	{
		dev_ = kbase_ko_device_create(nullptr);
		if (dev_)
			ctx_ = kbase_ko_open(dev_);
	}
	~KbaseSession()
	{
		if (ctx_)
			kbase_ko_close(ctx_);
		if (dev_)
			kbase_ko_device_destroy(dev_);
	}
	KbaseSession(const KbaseSession &) = delete;
	KbaseSession &operator=(const KbaseSession &) = delete;

	struct kbase_ko_device *dev() const { return dev_; }
	struct kbase_ko_context *ctx() const { return ctx_; }
	bool valid() const { return dev_ != nullptr && ctx_ != nullptr; }

	int ioctl_call(unsigned long req, void *arg) const
	{
		return kbase_ko_ioctl(ctx_, req, arg);
	}

	bool handshake_and_set_flags(uint32_t create_flags = 0) const
	{
		struct kbase_ioctl_version_check vc {};
		if (ioctl_call(KBASE_IOCTL_VERSION_CHECK, &vc) != 0)
			return false;
		struct kbase_ioctl_set_flags sf {};
		sf.create_flags = create_flags;
		return ioctl_call(KBASE_IOCTL_SET_FLAGS, &sf) == 0;
	}

	void *alloc_same_va(uint64_t pages, uint64_t flags, uint64_t *out_gpu_va = nullptr) const
	{
		union kbase_ioctl_mem_alloc ma {};
		ma.in.va_pages = pages;
		ma.in.commit_pages = pages;
		ma.in.flags = flags | BASE_MEM_SAME_VA;
		if (ioctl_call(KBASE_IOCTL_MEM_ALLOC, &ma) != 0)
			return nullptr;
		void *p = kbase_ko_mmap(ctx_, nullptr, static_cast<size_t>(pages * 4096ULL),
					PROT_READ | PROT_WRITE, MAP_SHARED,
					static_cast<off_t>(ma.out.gpu_va));
		if (p == MAP_FAILED)
			return nullptr;
		if (out_gpu_va)
			*out_gpu_va = reinterpret_cast<uint64_t>(p);
		return p;
	}

	int free_va(uint64_t gpu_va) const
	{
		struct kbase_ioctl_mem_free mf {};
		mf.gpu_addr = gpu_va;
		return ioctl_call(KBASE_IOCTL_MEM_FREE, &mf);
	}

private:
	struct kbase_ko_device *dev_ = nullptr;
	struct kbase_ko_context *ctx_ = nullptr;
};

/* Minimal Valhall CSF bytecode encoders. */
inline uint64_t csf_mov48(uint8_t dst_reg, uint64_t imm48)
{
	return (1ULL << 56) | (static_cast<uint64_t>(dst_reg) << 48) | (imm48 & 0xFFFFFFFFFFFFULL);
}

inline uint64_t csf_mov32(uint8_t dst_reg, uint32_t imm32)
{
	return (2ULL << 56) | (static_cast<uint64_t>(dst_reg) << 48) | static_cast<uint64_t>(imm32);
}

inline uint64_t csf_sync_add32(uint8_t addr_reg, uint8_t data_reg)
{
	return (37ULL << 56) | (static_cast<uint64_t>(addr_reg) << 40) |
	       (static_cast<uint64_t>(data_reg) << 32);
}

inline uint64_t csf_sync_set32(uint8_t addr_reg, uint8_t data_reg)
{
	return (38ULL << 56) | (static_cast<uint64_t>(addr_reg) << 40) |
	       (static_cast<uint64_t>(data_reg) << 32);
}

/* SYNC_WAIT32 (opcode 0x26): wait until *(uint32_t*)addr_reg > data_reg (cond=1 GT) */
inline uint64_t csf_sync_wait32_gt(uint8_t addr_reg, uint8_t data_reg)
{
	return (39ULL << 56) | (static_cast<uint64_t>(addr_reg) << 40) |
	       (static_cast<uint64_t>(data_reg) << 32) | (1ULL << 28);
}

} // namespace kbase_cts

#endif
