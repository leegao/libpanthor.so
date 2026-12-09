/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_EVENTFD_H
#define _UKSHIM_LINUX_EVENTFD_H

#include "linux/ukshim_base.h"
#include <errno.h>
#include <unistd.h>

struct eventfd_ctx {
	int dup_fd;
	atomic_t refcnt;
};

static inline struct eventfd_ctx *eventfd_ctx_fdget(int fd)
{
	if (fd < 0)
		return ERR_PTR(-EBADF);
	int dfd = dup(fd);
	if (dfd < 0)
		return ERR_PTR(-errno);
	struct eventfd_ctx *ctx = (struct eventfd_ctx *)kzalloc(sizeof(*ctx), GFP_KERNEL);
	if (!ctx) {
		close(dfd);
		return ERR_PTR(-ENOMEM);
	}
	ctx->dup_fd = dfd;
	atomic_set(&ctx->refcnt, 1);
	return ctx;
}

static inline void eventfd_ctx_put(struct eventfd_ctx *ctx)
{
	if (!ctx)
		return;
	if (atomic_dec_and_test(&ctx->refcnt)) {
		if (ctx->dup_fd >= 0)
			close(ctx->dup_fd);
		kfree(ctx);
	}
}

static inline void eventfd_signal(struct eventfd_ctx *ctx)
{
	if (!ctx || ctx->dup_fd < 0)
		return;
	uint64_t one = 1;
	ssize_t r = write(ctx->dup_fd, &one, sizeof(one));
	(void)r;
}

#endif /* _UKSHIM_LINUX_EVENTFD_H */
