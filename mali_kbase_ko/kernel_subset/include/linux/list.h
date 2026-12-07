#ifndef _KBASE_UKSHIM_LINUX_LIST_H_
#define _KBASE_UKSHIM_LINUX_LIST_H_

struct list_head {
	struct list_head *next, *prev;
};

#endif /* _KBASE_UKSHIM_LINUX_LIST_H_ */
