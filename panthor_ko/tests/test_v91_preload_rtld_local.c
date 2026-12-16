#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef void (*passthrough_fn_t)(void);
typedef int (*drm_get_devices2_fn_t)(unsigned int flags, void **devices, int max_devices);
typedef void *(*drm_get_version_fn_t)(int fd);

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

int main(void) {
    /* Load libdrm.so.2 strictly with RTLD_LOCAL (mirroring vulkend load_icd()
     * loading libvulkan_radeon.so / libvulkan_lvp.so). Before v91, dlsym(RTLD_NEXT,
     * "drmGetDevices2") inside libpanthor_emu.so returned NULL whenever the host
     * process did not globally link libdrm.so.2, causing RADV to see count=0. */
    void *libdrm = dlopen("libdrm.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!libdrm) {
        printf("test_v91_preload_rtld_local: SKIP (libdrm.so.2 not installed)\n");
        return 0;
    }

    passthrough_fn_t enter_pt = (passthrough_fn_t)dlsym(RTLD_DEFAULT, "panthor_emu_push_host_drm_passthrough");
    passthrough_fn_t leave_pt = (passthrough_fn_t)dlsym(RTLD_DEFAULT, "panthor_emu_pop_host_drm_passthrough");
    CHECK(enter_pt != NULL);
    CHECK(leave_pt != NULL);

    /* Resolve drmGetDevices2 through global preload interposer (same PLT path RADV uses). */
    drm_get_devices2_fn_t interposer_get_devs = (drm_get_devices2_fn_t)dlsym(RTLD_DEFAULT, "drmGetDevices2");
    drm_get_devices2_fn_t real_get_devs = (drm_get_devices2_fn_t)dlsym(libdrm, "drmGetDevices2");
    CHECK(interposer_get_devs != NULL);
    CHECK(real_get_devs != NULL);
    CHECK(interposer_get_devs != real_get_devs);

    /* Outside passthrough: interposer returns 1 synthetic Panthor device. */
    int synth_cnt = interposer_get_devs(0, NULL, 0);
    CHECK(synth_cnt >= 1);

    /* Inside host DRM passthrough: interposer must forward to real libdrm.so.2
     * via dlopen(RTLD_NOLOAD/RTLD_LOCAL) fallback even though RTLD_NEXT is NULL. */
    enter_pt();
    int pt_cnt = interposer_get_devs(0, NULL, 0);
    int real_cnt = real_get_devs(0, NULL, 0);
    leave_pt();
    CHECK(pt_cnt == real_cnt);

    /* Also verify drmGetVersion(-1) forwards cleanly without crashing. */
    drm_get_version_fn_t interposer_get_ver = (drm_get_version_fn_t)dlsym(RTLD_DEFAULT, "drmGetVersion");
    CHECK(interposer_get_ver != NULL);
    enter_pt();
    void *ver = interposer_get_ver(-1);
    leave_pt();
    CHECK(ver == NULL);

    dlclose(libdrm);
    printf("test_v91_preload_rtld_local: PASS (synth=%d passthrough=%d real=%d)\n",
           synth_cnt, pt_cnt, real_cnt);
    return 0;
}
