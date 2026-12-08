/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_FILE_H
#define _UKSHIM_LINUX_FILE_H

#include <linux/fs.h>
#include <linux/cleanup.h>

extern struct file *fget(unsigned int fd);
extern void fput(struct file *file);
extern int get_unused_fd_flags(unsigned int flags);
extern void fd_install(unsigned int fd, struct file *file);
extern void put_unused_fd(unsigned int fd);

struct fd {
	struct file *file;
};

static inline struct file *fd_file(struct fd f)
{
	return f.file;
}

static inline bool fd_empty(struct fd f)
{
	return f.file == NULL;
}

static inline struct fd fdget(unsigned int fd)
{
	struct fd f = { .file = fget(fd) };
	return f;
}

static inline void fdput(struct fd f)
{
	if (f.file)
		fput(f.file);
}

DEFINE_CLASS(fd, struct fd, fdput(_T), fdget(fd), unsigned int fd)

#endif
