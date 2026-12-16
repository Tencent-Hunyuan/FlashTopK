// SPDX-License-Identifier: Apache-2.0
// Experimental QSA indexer. One CTA shares four queries across four 16-key pages.
// Input: contiguous BF16 [B,4,4,128], [physical_pages,16,128], int32 [B,pages].
// Output IDs are logical (not physical) block numbers.
#include <cuda_runtime.h>
#include <cub/block/block_merge_sort.cuh>
#include <stdint.h>

namespace {
using Key = unsigned long long;
using u32 = unsigned;
__device__ inline void cp(u32 to, const uint4 *from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(to), "l"(from) : "memory");
}
__device__ inline void load_matrix(u32 (&r)[4], u32 smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem));
}
__device__ inline void dot(float (&s)[4], const u32 (&a)[4], u32 x, u32 y) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(s[0]), "+f"(s[1]), "+f"(s[2]), "+f"(s[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x), "r"(y));
}
__device__ inline int swizzle(int i) { return (i ^ ((i >> 4) & 7)) * 16; }

constexpr int pitch = 260;
__device__ inline int bucket(float x) {
    // Monotone coarse bins starting at 2^-2, with five mantissa bits.
    // Saturation only increases recovery work, never removes a winner.
    return x <= 0.f ? 0 : min(255, max(0, int(__float_as_uint(x) >> 18) - 125 * 32));
}
template <bool Histogram>
__global__ void score(const uint4 *__restrict__ q, const uint4 *__restrict__ kv, const int *pages,
                      const int *ks, const int *ke, float *logits, int width, int physical, float scale,
                      int *counts) {
    __shared__ __align__(128) uint4 tile[5 * 256];
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int b = blockIdx.x, page = blockIdx.y * 4 + warp, row = b * 4;
    int stride = width / 16;
    int last = 0, first = width;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        first = min(first, ks[row + i]);
        last = max(last, ke[row + i]);
    }
    bool use = (page < stride && 16 * page < last && 16 * (page + 1) > first);
    int pg = use ? pages[b * stride + page] : -1;
    // A negative page is padding. Also prevent out-of-range physical reads.
    bool active = (unsigned)pg < (unsigned)physical;
    u32 qs = __cvta_generic_to_shared(tile), kvs = qs + (warp + 1) * 4096;
#pragma unroll
    for (int i = tid; i < 256; i += 128)
        cp(qs + swizzle(i), q + b * 256 + i);
    if (active) {
#pragma unroll
        for (int i = lane; i < 256; i += 32)
            cp(kvs + swizzle(i), kv + int64_t(pg) * 256 + i);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (page >= stride)
        return;
    float s[2][4] = {};
    if (active) {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            u32 a[4], v[4];
            int off = swizzle((lane % 16) * 16 + (lane >> 4) + 2 * j);
            load_matrix(a, kvs + off);
            load_matrix(v, qs + off);
            dot(s[0], a, v[0], v[2]);
            dot(s[1], a, v[1], v[3]);
        }
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
#pragma unroll
        for (int r = 0; r < 2; r++) {
            int id = page * 16 + (lane >> 2) + r * 8, t = row + i * 2 + ((lane >> 1) & 1);
            float f = fmaxf(0.f, s[i][r * 2]) + fmaxf(0.f, s[i][r * 2 + 1]);
            f += __shfl_xor_sync(0xffffffff, f, 1);
            if (!(lane & 1)) {
                bool valid = active && ks[t] <= id && id < ke[t];
                float v = valid ? f * scale : -__int_as_float(0x7f800000);
                logits[t * width + id] = v;
                if constexpr (Histogram) {
                    int h = valid ? t * pitch + bucket(v) : -1;
                    unsigned peers = __match_any_sync(0x55555555u, h);
                    if (h >= 0 && __ffs(peers) == lane + 1)
                        atomicAdd(counts + h, __popc(peers));
                }
            }
        }
    }
}

// Ascending packed keys represent better scores. Nonnegative FP32, then logical ID.
constexpr Key invalid = ~Key(0);
__device__ inline Key pack(float v, int i) {
    // Canonicalize signed zero before converting the nonnegative score to bits.
    if (v == 0.f)
        v = 0.f;
    return v < 0.f ? invalid : ((Key(0x7fffffff - __float_as_uint(v)) << 16) | i);
}
struct Less {
    __device__ bool operator()(Key a, Key b) const { return a < b; }
};

// Each lane handles eight high-to-low histogram bins. One prefix scan per warp.
__device__ inline int cutoff(const int *h, int lane) {
    constexpr unsigned all = 0xffffffffu;
    int start = 255 - 8 * lane;
    int bins[8], total = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        bins[j] = h[start - j];
        total += bins[j];
    }
    int through = total;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        int y = __shfl_up_sync(all, through, delta);
        if (lane >= delta)
            through += y;
    }
    int before = through - total, d = start;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        before += bins[j];
        d -= before < 512;
    }
    unsigned mask = __ballot_sync(all, through >= 512);
    if (!mask)
        return 0;
    return __shfl_sync(all, d, __ffs(mask) - 1);
}

__global__ void collect(const float *logits, int width, int *hist, Key *candidates) {
    int row = blockIdx.x;
    int *h = hist + row * pitch;
    int lane = threadIdx.x & 31;
    int cut = cutoff(h, lane);
    for (int i = threadIdx.x + blockIdx.y * blockDim.x; i < width; i += gridDim.y * blockDim.x) {
        float x = logits[row * width + i];
        if (x >= 0 && bucket(x) >= cut) {
            int dst = atomicAdd(h + 256, 1);
            if (dst < 1024)
                candidates[row * 1024 + dst] = pack(x, i);
        }
    }
}

// A coarse histogram narrows the search. The threshold bucket is included in full.
// If over 1024 keys survive (e.g. identical logits), refine by all six bytes of the
// unique key before compaction. Never drop a tie based on arrival order.
template <bool Collected>
__global__ void select512(const float *logits, int width, int *result, const int *hist,
                          const Key *candidates) {
    const int t = threadIdx.x;
    const float *x = logits + blockIdx.x * width;
    int *out = result + blockIdx.x * 512;
    using Sort = cub::BlockMergeSort<Key, 256, 4>;
    __shared__ union {
        struct {
            int hist[256];
            Key items[1024];
        } scan;
        typename Sort::TempStorage sort;
    } tmp;
    int *h = tmp.scan.hist;
    Key *items = tmp.scan.items;
    __shared__ int threshold, size, used;
    Key keys[4];
    // Collection order can vary. The final comparator orders every valid item uniquely.
    if (Collected && hist[blockIdx.x * pitch + 256] <= 1024) {
        int count = hist[blockIdx.x * pitch + 256];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            keys[j] = 4 * t + j < count ? candidates[blockIdx.x * 1024 + 4 * t + j] : invalid;
    } else if (width <= 1024) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int i = 4 * t + j;
            keys[j] = i < width ? pack(x[i], i) : invalid;
        }
    } else {
        if (t == 0)
            used = 0;
        if constexpr (!Collected) {
            h[t] = 0;
            __syncthreads();
            for (int i = t; i < width; i += 256) {
                float v = x[i];
                if (v >= 0)
                    atomicAdd(h + bucket(v), 1);
            }
            __syncthreads();
            if (t == 0) {
                int n = 0, d = 256;
                while (n < 512 && d > 0)
                    n += h[--d];
                threshold = d;
                size = n;
            }
        } else if (t == 0) {
            // The collected buffer overflowed. Revisit ALL logits for this row.
            size = 1025;
        }
        __syncthreads();
        Key limit = invalid;
        const bool refine = size > 1024;
        if (refine) {
            Key prefix = 0, mask = 0;
            int rank = 512;
            for (int shift = 40; shift >= 0; shift -= 8) {
                h[t] = 0;
                __syncthreads();
                for (int i = t; i < width; i += 256) {
                    Key k = pack(x[i], i);
                    if ((k & mask) == prefix)
                        atomicAdd(h + ((k >> shift) & 255), 1);
                }
                __syncthreads();
                if (t == 0) {
                    int d = 0;
                    while (d < 255 && rank > h[d])
                        rank -= h[d++];
                    threshold = d;
                }
                __syncthreads();
                prefix |= Key(threshold) << shift;
                mask |= Key(255) << shift;
            }
            limit = prefix;
        }
        for (int i = t; i < width; i += 256) {
            float v = x[i];
            Key k = pack(v, i);
            if (refine ? k <= limit : (v >= 0 && bucket(v) >= threshold))
                items[atomicAdd(&used, 1)] = k;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j)
            keys[j] = 4 * t + j < used ? items[4 * t + j] : invalid;
    }
    __syncthreads();
    Sort(tmp.sort).Sort(keys, Less{});
    if (t < 128) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            out[4 * t + j] = (keys[j] == invalid) ? -1 : int(keys[j] & 65535);
    }
}
} // namespace

extern "C" int qsa(const uint4 *q, const uint4 *k, const int *pages, const int *ks, const int *ke,
                   float *logits, int *ids, int *hist, Key *candidates, int batch, int width,
                   int physical, float scale, cudaStream_t stream) {
    if (hist) {
        int rc = cudaMemsetAsync(hist, 0, batch * 4 * pitch * sizeof(int), stream);
        if (rc)
            return rc;
        score<true><<<dim3(batch, (width + 63) / 64), 128, 0, stream>>>(q, k, pages, ks, ke, logits,
                                                                        width, physical, scale, hist);
        if ((rc = cudaGetLastError()))
            return rc;
        collect<<<dim3(batch * 4, min(128, (width + 127) / 128)), 128, 0, stream>>>(logits, width, hist,
                                                                                    candidates);
        if ((rc = cudaGetLastError()))
            return rc;
        select512<true><<<4 * batch, 256, 0, stream>>>(logits, width, ids, hist, candidates);
        return cudaGetLastError();
    }
    score<false><<<dim3(batch, (width + 63) / 64), 128, 0, stream>>>(q, k, pages, ks, ke, logits, width,
                                                                     physical, scale, nullptr);
    int rc = cudaGetLastError();
    if (rc || !ids)
        return rc;
    select512<false><<<4 * batch, 256, 0, stream>>>(logits, width, ids, nullptr, nullptr);
    return cudaGetLastError();
}
