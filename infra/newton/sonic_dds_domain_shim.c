/* LD_PRELOAD shim for the delivered g1_deploy_onnx_ref, which hard-codes DDS domain 0
 * (ChannelFactory::Instance()->Init(0, interface)). With SONIC_DDS_DOMAIN set, domain 0 is mapped to that id in
 * dds_create_domain and dds_create_participant, so several controllers can share one host loopback, each in its
 * own CycloneDDS domain (its own UDP ports), where no private network namespace is available (scripts/hb.sh).
 * dds_create_domain_with_rawconfig is mapped the same way (libddscxx imports all three).
 * Other domain ids, including DDS_DOMAIN_DEFAULT, pass through unchanged. Built on first use by hb.sh:
 *   gcc -shared -fPIC -O2 -o cache/sonic_dds_domain/libsonic_dds_domain.so infra/newton/sonic_dds_domain_shim.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>

typedef int32_t dds_entity_t;
typedef uint32_t dds_domainid_t;

static dds_domainid_t mapped(dds_domainid_t domain)
{
    const char *wanted = getenv("SONIC_DDS_DOMAIN");
    if (domain != 0 || wanted == NULL || *wanted == '\0')
        return domain;
    return (dds_domainid_t) strtoul(wanted, NULL, 10);
}

dds_entity_t dds_create_domain(dds_domainid_t domain, const char *config)
{
    dds_entity_t (*real)(dds_domainid_t, const char *) = dlsym(RTLD_NEXT, "dds_create_domain");
    return real(mapped(domain), config);
}

dds_entity_t dds_create_domain_with_rawconfig(dds_domainid_t domain, const void *config)
{
    dds_entity_t (*real)(dds_domainid_t, const void *) = dlsym(RTLD_NEXT, "dds_create_domain_with_rawconfig");
    return real(mapped(domain), config);
}

dds_entity_t dds_create_participant(dds_domainid_t domain, const void *qos, const void *listener)
{
    dds_entity_t (*real)(dds_domainid_t, const void *, const void *) = dlsym(RTLD_NEXT, "dds_create_participant");
    return real(mapped(domain), qos, listener);
}
