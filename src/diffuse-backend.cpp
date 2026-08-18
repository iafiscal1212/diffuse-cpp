#include "diffuse-common.h"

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

bool diffuse_backend_sched_prepare(
        diffuse_context * ctx,
        struct ggml_cgraph * graph,
        const char * graph_name,
        bool & placement_logged) {
    ggml_backend_sched_reset(ctx->sched);
    if (!ggml_backend_sched_alloc_graph(ctx->sched, graph)) {
        DIFFUSE_LOG("failed to allocate scheduled %s graph", graph_name);
        return false;
    }

    int device_nodes = 0;
    int cpu_nodes = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(
            ctx->sched, ggml_graph_node(graph, i));
        if (backend == ctx->model->backend) ++device_nodes;
        if (backend == ctx->model->cpu_backend) ++cpu_nodes;
    }
    if (!placement_logged) {
        DIFFUSE_LOG("  %s graph placement: %s=%d nodes, CPU=%d nodes",
                    graph_name, ctx->model->device_name.c_str(), device_nodes, cpu_nodes);
        placement_logged = true;
    }
    if (device_nodes == 0) {
        DIFFUSE_LOG("scheduled %s graph did not place any operations on %s",
                    graph_name, ctx->model->device_name.c_str());
        return false;
    }

    return true;
}

bool diffuse_backend_sched_compute(
        diffuse_context * ctx,
        struct ggml_cgraph * graph) {
    return ggml_backend_sched_graph_compute(ctx->sched, graph) == GGML_STATUS_SUCCESS;
}
