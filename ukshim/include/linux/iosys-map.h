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
#endif
