/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_ANON_INODES_H
#define _UKSHIM_LINUX_ANON_INODES_H

#include <linux/fs.h>

extern struct file *anon_inode_getfile(const char *name,
				       const struct file_operations *fops,
				       void *priv, int flags);

#endif
