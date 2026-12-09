#ifndef _KBASE_SHIM_LINUX_FIRMWARE_H_
#define _KBASE_SHIM_LINUX_FIRMWARE_H_
#include <mali_kbase.h>
struct firmware { size_t size; const u8 *data; };
int request_firmware(const struct firmware **fw, const char *name, struct device *dev);
void release_firmware(const struct firmware *fw);
#endif
