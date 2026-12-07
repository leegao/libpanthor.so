#include "kbase_cts_common.hpp"

#define CTS_KBASE_IOCTL_TEST_TYPE  (KBASE_IOCTL_TYPE + 1)
#define CTS_KBASE_KINSTR_PRFCNT_READER 0xBF

struct cts_tlstream_stats {
	uint32_t bytes_collected;
	uint32_t bytes_generated;
};
struct cts_prfcnt_control_cmd {
	uint16_t cmd;
	uint16_t pad[3];
	uint64_t user_data;
};
struct cts_prfcnt_sample_access {
	uint64_t sequence;
	uint64_t sample_metadata_ptr;
};

#define CTS_IOCTL_TLSTREAM_STATS         _IOR(CTS_KBASE_IOCTL_TEST_TYPE, 2, struct cts_tlstream_stats)
#define CTS_IOCTL_KINSTR_PRFCNT_CMD      _IOW(CTS_KBASE_KINSTR_PRFCNT_READER, 0x00, struct cts_prfcnt_control_cmd)
#define CTS_IOCTL_KINSTR_PRFCNT_GET_SAMP _IOR(CTS_KBASE_KINSTR_PRFCNT_READER, 0x01, struct cts_prfcnt_sample_access)
#define CTS_IOCTL_KINSTR_PRFCNT_PUT_SAMP _IOW(CTS_KBASE_KINSTR_PRFCNT_READER, 0x10, struct cts_prfcnt_sample_access)

using namespace kbase_cts;

/*
 * mali_kbase CTS: Timeline Stream & Hardware Performance Counter Probe.
 * Covers: TLSTREAM_FLUSH (19), TLSTREAM_ACQUIRE (18), TLSTREAM_STATS (TEST_TYPE, 2),
 *         KINSTR_PRFCNT_ENUM_INFO (56), KINSTR_PRFCNT_SETUP (57),
 *         KINSTR_PRFCNT_CMD / GET_SAMPLE / PUT_SAMPLE (reader FD IOCTLs).
 */
int main()
{
	KbaseSession sess;
	CTS_CHECK(sess.valid());
	CTS_CHECK(sess.handshake_and_set_flags());

	/* 1. KINSTR_PRFCNT_ENUM_INFO returns 0 items cleanly */
	struct kbase_ioctl_kinstr_prfcnt_enum_info ei {};
	ei.info_item_size = 0xDEADBEEFU;
	ei.info_item_count = 0xCAFEBABEU;
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KINSTR_PRFCNT_ENUM_INFO, &ei) == 0);
	CTS_CHECK(ei.info_item_size == 0 && ei.info_item_count == 0);

	/* 2. TLSTREAM_FLUSH succeeds as a clean no-op */
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_TLSTREAM_FLUSH, nullptr) == 0);

	/* 3. Non-graphics / HW counter reader IOCTLs cleanly return -ENOTTY */
	struct kbase_ioctl_tlstream_acquire ta {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_TLSTREAM_ACQUIRE, &ta) == -ENOTTY);

	struct cts_tlstream_stats ts {};
	CTS_CHECK(sess.ioctl_call(CTS_IOCTL_TLSTREAM_STATS, &ts) == -ENOTTY);

	union kbase_ioctl_kinstr_prfcnt_setup ps {};
	CTS_CHECK(sess.ioctl_call(KBASE_IOCTL_KINSTR_PRFCNT_SETUP, &ps) == -ENOTTY);

	struct cts_prfcnt_control_cmd pcmd {};
	CTS_CHECK(sess.ioctl_call(CTS_IOCTL_KINSTR_PRFCNT_CMD, &pcmd) == -ENOTTY);

	struct cts_prfcnt_sample_access psa {};
	CTS_CHECK(sess.ioctl_call(CTS_IOCTL_KINSTR_PRFCNT_GET_SAMP, &psa) == -ENOTTY);
	CTS_CHECK(sess.ioctl_call(CTS_IOCTL_KINSTR_PRFCNT_PUT_SAMP, &psa) == -ENOTTY);

	return summary("mali_kbase_cts:tlstream_prfcnt");
}
