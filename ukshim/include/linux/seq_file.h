/* SPDX-License-Identifier: MIT */
#ifndef _UKSHIM_LINUX_SEQ_FILE_H
#define _UKSHIM_LINUX_SEQ_FILE_H
#include "linux/ukshim_base.h"
struct seq_file;
static inline void seq_printf(struct seq_file *m, const char *f, ...) { (void)m; (void)f; }
static inline void seq_puts(struct seq_file *m, const char *s) { (void)m; (void)s; }
#endif
