#ifndef _UKSHIM_LINUX_FIRMWARE_H
#define _UKSHIM_LINUX_FIRMWARE_H
#include "linux/ukshim_base.h"

struct firmware {
	size_t size;
	const u8 *data;
};

static inline int request_firmware(const struct firmware **fw_out, const char *name, struct device *dev)
{
	(void)dev;
	const struct panthor_host_abi *abi = panthor_host_abi_get();
	if (!abi || !abi->os_request_firmware)
		return -ENOENT;
	const uint8_t *data = NULL;
	size_t size = 0;
	int ret = abi->os_request_firmware(abi->backend_ctx, name, &data, &size);
	if (ret != 0)
		return ret;
	struct firmware *fw = (struct firmware *)calloc(1, sizeof(*fw));
	if (!fw) {
		if (abi->os_release_firmware)
			abi->os_release_firmware(abi->backend_ctx, data);
		return -ENOMEM;
	}
	fw->data = data;
	fw->size = size;
	*fw_out = fw;
	return 0;
}

static inline void release_firmware(const struct firmware *fw)
{
	if (!fw)
		return;
	const struct panthor_host_abi *abi = panthor_host_abi_get();
	if (abi && abi->os_release_firmware)
		abi->os_release_firmware(abi->backend_ctx, fw->data);
	free((void *)fw);
}
#endif
