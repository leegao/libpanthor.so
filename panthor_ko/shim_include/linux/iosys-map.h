#ifndef _UKSHIM_LINUX_IOSYS_MAP_H
#define _UKSHIM_LINUX_IOSYS_MAP_H
#include "linux/ukshim_base.h"

struct iosys_map {
	union {
		void __iomem *vaddr_iomem;
		void *vaddr;
	};
	bool is_iomem;
};

#define IOSYS_MAP_INIT_VADDR(addr_) { .vaddr = (addr_), .is_iomem = false }
static inline void iosys_map_set_vaddr(struct iosys_map *map, void *vaddr) { map->vaddr = vaddr; map->is_iomem = false; }
static inline void iosys_map_clear(struct iosys_map *map) { map->vaddr = NULL; map->is_iomem = false; }
static inline bool iosys_map_is_null(const struct iosys_map *map) { return map->vaddr == NULL; }
static inline void memcpy_fromio(void *to, const volatile void __iomem *from, size_t count)
{
	memcpy(to, (const void *)from, count);
}
static inline void memcpy_toio(volatile void __iomem *to, const void *from, size_t count)
{
	memcpy((void *)to, from, count);
}
static inline void iosys_map_memcpy_to(struct iosys_map *dst, size_t dst_offset,
				       const void *src, size_t len)
{
	if (dst->is_iomem)
		memcpy_toio((u8 __iomem *)dst->vaddr_iomem + dst_offset, src, len);
	else
		memcpy((u8 *)dst->vaddr + dst_offset, src, len);
}
#endif
