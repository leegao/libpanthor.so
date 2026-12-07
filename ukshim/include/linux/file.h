/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_FILE_H
#define _UKSHIM_LINUX_FILE_H

#include <linux/fs.h>

extern struct file *fget(unsigned int fd);
extern void fput(struct file *file);
extern int get_unused_fd_flags(unsigned int flags);
extern void fd_install(unsigned int fd, struct file *file);
extern void put_unused_fd(unsigned int fd);

#endif
