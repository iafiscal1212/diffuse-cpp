#include "diffuse.h"

#include "ggml-backend.h"

static diffuse_device_type to_diffuse_device_type(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return diffuse_device_type::CPU;
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return diffuse_device_type::GPU;
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return diffuse_device_type::IGPU;
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return diffuse_device_type::ACCEL;
    }
    return diffuse_device_type::UNKNOWN;
}

const char * diffuse_device_type_name(diffuse_device_type type) {
    switch (type) {
        case diffuse_device_type::CPU:   return "CPU";
        case diffuse_device_type::GPU:   return "GPU";
        case diffuse_device_type::IGPU:  return "IGPU";
        case diffuse_device_type::ACCEL: return "ACCEL";
        case diffuse_device_type::UNKNOWN: break;
    }
    return "UNKNOWN";
}

std::vector<diffuse_device_info> diffuse_available_devices() {
    std::vector<diffuse_device_info> devices;
    devices.reserve(ggml_backend_dev_count());

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_dev_get(i), &props);

        diffuse_device_info info;
        info.name         = props.name != nullptr ? props.name : "";
        info.description  = props.description != nullptr ? props.description : "";
        info.type         = to_diffuse_device_type(props.type);
        info.memory_free  = props.memory_free;
        info.memory_total = props.memory_total;
        info.async        = props.caps.async;
        devices.push_back(info);
    }

    return devices;
}
