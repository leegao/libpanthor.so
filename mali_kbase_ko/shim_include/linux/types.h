/* SPDX-License-Identifier: MIT */
#ifndef _KBASE_SHIM_LINUX_TYPES_H_
#define _KBASE_SHIM_LINUX_TYPES_H_

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

typedef uint8_t u8, __u8;
typedef uint16_t u16, __u16, __le16, __be16;
typedef uint32_t u32, __u32, __le32, __be32;
typedef unsigned long long u64, __u64, __le64, __be64;
typedef int8_t s8, __s8;
typedef int16_t s16, __s16;
typedef int32_t s32, __s32;
typedef long long s64, __s64;

typedef size_t __kernel_size_t;

#ifndef __user
#define __user
#endif

#endif /* _KBASE_SHIM_LINUX_TYPES_H_ */
