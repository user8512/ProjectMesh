#pragma once

#include <cuda_runtime.h>

namespace meshblock::quality::device {

inline constexpr float kDegenerateEdgeEpsilon = 1.0e-14f;

struct DeviceVec3 {
    float x;
    float y;
    float z;
};

__device__ inline DeviceVec3 sub(DeviceVec3 a, DeviceVec3 b) {
    return DeviceVec3{a.x - b.x, a.y - b.y, a.z - b.z};
}

__device__ inline DeviceVec3 cross(DeviceVec3 a, DeviceVec3 b) {
    return DeviceVec3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

__device__ inline float dot(DeviceVec3 a, DeviceVec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ inline float norm(DeviceVec3 v) {
    return sqrtf(dot(v, v));
}

__device__ inline float clampUnit(float value) {
    if (value < -1.0f) {
        return -1.0f;
    }
    if (value > 1.0f) {
        return 1.0f;
    }
    return value;
}

__device__ inline void cornerEdges(const DeviceVec3* points, unsigned int corner, DeviceVec3 (&edges)[3]) {
    constexpr unsigned int kCornerNeighbors[24] = {
        1, 3, 4,
        2, 0, 5,
        3, 1, 6,
        0, 2, 7,
        7, 5, 0,
        4, 6, 1,
        5, 7, 2,
        6, 4, 3,
    };

    for (unsigned int i = 0; i < 3; ++i) {
        edges[i] = sub(points[kCornerNeighbors[corner * 3 + i]], points[corner]);
    }
}

__device__ inline float scaledJacobian(const DeviceVec3* points, bool& degenerate) {
    float value = 1.0f;
    for (unsigned int corner = 0; corner < 8; ++corner) {
        DeviceVec3 edges[3];
        cornerEdges(points, corner, edges);
        const float denom = norm(edges[0]) * norm(edges[1]) * norm(edges[2]);
        if (denom <= kDegenerateEdgeEpsilon) {
            degenerate = true;
            value = fminf(value, 0.0f);
        } else {
            value = fminf(value, clampUnit(dot(cross(edges[0], edges[1]), edges[2]) / denom));
        }
    }
    return value;
}

} // namespace meshblock::quality::device
