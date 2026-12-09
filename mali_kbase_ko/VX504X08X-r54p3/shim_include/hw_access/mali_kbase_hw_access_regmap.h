#ifndef _KBASE_HW_ACCESS_REGMAP_SHIM_H_
#define _KBASE_HW_ACCESS_REGMAP_SHIM_H_
#include <gpu/arm/midgard/gpu/mali_kbase_gpu_regmap.h>
#include <gpu/arm/midgard/gpu/backend/mali_kbase_gpu_regmap_csf.h>
#include <gpu/arm/midgard/gpu/mali_kbase_gpu_id.h>
#include <gpu/arm/midgard/gpu/mali_kbase_gpu_coherency.h>
#ifndef GPU_ID_ARCH_MAKE
#define GPU_ID_ARCH_MAKE(maj, min, rev) (((u32)(maj) << 24) | ((u32)(min) << 16) | ((u32)(rev) << 8))
#endif
#ifndef GPU_ID_PRODUCT_ID_GET
#define GPU_ID_PRODUCT_ID_GET(x) (((x) >> 16) & 0xFFFFU)
#endif
#ifndef GPU_ID_VERSION_MAJOR_GET
#define GPU_ID_VERSION_MAJOR_GET(x) (((x) >> 12) & 0xFU)
#endif
#ifndef GPU_ID_VERSION_MINOR_GET
#define GPU_ID_VERSION_MINOR_GET(x) (((x) >> 4) & 0xFFU)
#endif
#ifndef GPU_ID_VERSION_STATUS_GET
#define GPU_ID_VERSION_STATUS_GET(x) ((x) & 0xFU)
#endif
#ifndef GPU_ID_ARCH_MAJOR_GET
#define GPU_ID_ARCH_MAJOR_GET(x) (((x) >> 28) & 0xFU)
#endif
#ifndef GPU_ID_ARCH_MINOR_GET
#define GPU_ID_ARCH_MINOR_GET(x) (((x) >> 24) & 0xFU)
#endif
#ifndef GPU_ID_ARCH_REV_GET
#define GPU_ID_ARCH_REV_GET(x) (((x) >> 20) & 0xFU)
#endif
#ifndef GPU_ID_PRODUCT_MAJOR_GET
#define GPU_ID_PRODUCT_MAJOR_GET(x) (((x) >> 16) & 0xFU)
#endif
#ifndef GPU_ID_MODEL_MAKE
#define GPU_ID_MODEL_MAKE(amaj, pmaj) (((u32)(amaj) << 4) | (u32)(pmaj))
#endif
#ifndef KBASE_L2_HASH_PRESENT
#define KBASE_L2_HASH_PRESENT (1U << 24)
#endif
#include_next <hw_access/mali_kbase_hw_access_regmap.h>
#endif
