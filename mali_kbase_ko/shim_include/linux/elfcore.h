#ifndef _KBASE_SHIM_LINUX_ELFCORE_H
#define _KBASE_SHIM_LINUX_ELFCORE_H

#include <linux/elf.h>

struct elf_siginfo {
	int si_signo;
	int si_code;
	int si_errno;
};

#endif
