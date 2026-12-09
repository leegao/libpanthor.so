/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_UAPI_DRM_H
#define _UKSHIM_UAPI_DRM_H

#include <stdint.h>
#include <sys/ioctl.h>

typedef uint8_t  __u8;
typedef uint16_t __u16;
typedef uint32_t __u32;
typedef unsigned long long __u64;
typedef int8_t   __s8;
typedef int16_t  __s16;
typedef int32_t  __s32;
typedef long long __s64;

#define DRM_IOCTL_BASE        'd'
#define DRM_IO(nr)            _IO(DRM_IOCTL_BASE, nr)
#define DRM_IOR(nr, type)     _IOR(DRM_IOCTL_BASE, nr, type)
#define DRM_IOW(nr, type)     _IOW(DRM_IOCTL_BASE, nr, type)
#define DRM_IOWR(nr, type)    _IOWR(DRM_IOCTL_BASE, nr, type)
#define DRM_COMMAND_BASE      0x40
#define DRM_COMMAND_END       0xA0

#endif /* _UKSHIM_UAPI_DRM_H */
