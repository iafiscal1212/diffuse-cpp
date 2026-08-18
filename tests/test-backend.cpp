#include "diffuse.h"

#include <cstdio>
#include <set>
#include <string>

#define ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); \
        return 1; \
    } \
} while (0)

int main() {
    const auto devices = diffuse_available_devices();
    ASSERT(!devices.empty(), "at least one compute device should be available");

    bool found_cpu = false;
    std::set<std::string> names;

    for (const auto & device : devices) {
        ASSERT(!device.name.empty(), "device name should not be empty");
        ASSERT(!device.description.empty(), "device description should not be empty");
        ASSERT(device.type != diffuse_device_type::UNKNOWN, "device type should be recognized");
        ASSERT(device.memory_free <= device.memory_total, "free memory should not exceed total memory");
        ASSERT(names.insert(device.name).second, "device names should be unique");

        found_cpu = found_cpu || device.type == diffuse_device_type::CPU;
        printf("%-8s %-16s %s\n",
               diffuse_device_type_name(device.type),
               device.name.c_str(),
               device.description.c_str());
    }

    ASSERT(found_cpu, "CPU fallback device should be available");
    return 0;
}
