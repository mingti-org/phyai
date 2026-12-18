// 16-byte vector load/store helpers for Iluvatar fp16, bf16, and fp32.

#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

__device__ inline uint4 iluvatar_load_u4(const void* ptr) { return *reinterpret_cast<const uint4*>(ptr); }

__device__ inline uint2 iluvatar_load_u2(const void* ptr) { return *reinterpret_cast<const uint2*>(ptr); }

__device__ inline unsigned iluvatar_load_u1(const void* ptr) { return *reinterpret_cast<const unsigned*>(ptr); }

__device__ inline void iluvatar_store_u4(void* ptr, uint4 value) { *reinterpret_cast<uint4*>(ptr) = value; }

__device__ inline void iluvatar_store_u2(void* ptr, uint2 value) { *reinterpret_cast<uint2*>(ptr) = value; }

__device__ inline void iluvatar_store_u1(void* ptr, unsigned value) { *reinterpret_cast<unsigned*>(ptr) = value; }

__device__ inline void iluvatar_unpack_half2(unsigned bits, float& lo, float& hi) {
  __half2 value = *reinterpret_cast<const __half2*>(&bits);
  lo = __low2float(value);
  hi = __high2float(value);
}

__device__ inline unsigned iluvatar_pack_half2(float lo, float hi) {
  __half2 value = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<unsigned*>(&value);
}

__device__ inline void iluvatar_unpack_bf2(unsigned bits, float& lo, float& hi) {
  __ix_bfloat162 value = *reinterpret_cast<const __ix_bfloat162*>(&bits);
  lo = __low2float(value);
  hi = __high2float(value);
}

__device__ inline unsigned iluvatar_pack_bf2(float lo, float hi) {
  __ix_bfloat162 value = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<unsigned*>(&value);
}

template<typename T, int VEC>
__device__ void iluvatar_load(const T* ptr, float* out);

template<typename T, int VEC>
__device__ void iluvatar_store(T* ptr, const float* in);

template<>
__device__ inline void iluvatar_load<__half, 8>(const __half* ptr, float* out) {
  uint4 raw = iluvatar_load_u4(ptr);
  iluvatar_unpack_half2(raw.x, out[0], out[1]);
  iluvatar_unpack_half2(raw.y, out[2], out[3]);
  iluvatar_unpack_half2(raw.z, out[4], out[5]);
  iluvatar_unpack_half2(raw.w, out[6], out[7]);
}

template<>
__device__ inline void iluvatar_store<__half, 8>(__half* ptr, const float* in) {
  uint4 raw;
  raw.x = iluvatar_pack_half2(in[0], in[1]);
  raw.y = iluvatar_pack_half2(in[2], in[3]);
  raw.z = iluvatar_pack_half2(in[4], in[5]);
  raw.w = iluvatar_pack_half2(in[6], in[7]);
  iluvatar_store_u4(ptr, raw);
}

template<>
__device__ inline void iluvatar_load<__half, 4>(const __half* ptr, float* out) {
  uint2 raw = iluvatar_load_u2(ptr);
  iluvatar_unpack_half2(raw.x, out[0], out[1]);
  iluvatar_unpack_half2(raw.y, out[2], out[3]);
}

template<>
__device__ inline void iluvatar_store<__half, 4>(__half* ptr, const float* in) {
  uint2 raw;
  raw.x = iluvatar_pack_half2(in[0], in[1]);
  raw.y = iluvatar_pack_half2(in[2], in[3]);
  iluvatar_store_u2(ptr, raw);
}

template<>
__device__ inline void iluvatar_load<__half, 2>(const __half* ptr, float* out) {
  iluvatar_unpack_half2(iluvatar_load_u1(ptr), out[0], out[1]);
}

template<>
__device__ inline void iluvatar_store<__half, 2>(__half* ptr, const float* in) {
  iluvatar_store_u1(ptr, iluvatar_pack_half2(in[0], in[1]));
}

template<>
__device__ inline void iluvatar_load<__ix_bfloat16, 8>(const __ix_bfloat16* ptr, float* out) {
  uint4 raw = iluvatar_load_u4(ptr);
  iluvatar_unpack_bf2(raw.x, out[0], out[1]);
  iluvatar_unpack_bf2(raw.y, out[2], out[3]);
  iluvatar_unpack_bf2(raw.z, out[4], out[5]);
  iluvatar_unpack_bf2(raw.w, out[6], out[7]);
}

template<>
__device__ inline void iluvatar_store<__ix_bfloat16, 8>(__ix_bfloat16* ptr, const float* in) {
  uint4 raw;
  raw.x = iluvatar_pack_bf2(in[0], in[1]);
  raw.y = iluvatar_pack_bf2(in[2], in[3]);
  raw.z = iluvatar_pack_bf2(in[4], in[5]);
  raw.w = iluvatar_pack_bf2(in[6], in[7]);
  iluvatar_store_u4(ptr, raw);
}

template<>
__device__ inline void iluvatar_load<__ix_bfloat16, 4>(const __ix_bfloat16* ptr, float* out) {
  uint2 raw = iluvatar_load_u2(ptr);
  iluvatar_unpack_bf2(raw.x, out[0], out[1]);
  iluvatar_unpack_bf2(raw.y, out[2], out[3]);
}

template<>
__device__ inline void iluvatar_store<__ix_bfloat16, 4>(__ix_bfloat16* ptr, const float* in) {
  uint2 raw;
  raw.x = iluvatar_pack_bf2(in[0], in[1]);
  raw.y = iluvatar_pack_bf2(in[2], in[3]);
  iluvatar_store_u2(ptr, raw);
}

template<>
__device__ inline void iluvatar_load<__ix_bfloat16, 2>(const __ix_bfloat16* ptr, float* out) {
  iluvatar_unpack_bf2(iluvatar_load_u1(ptr), out[0], out[1]);
}

template<>
__device__ inline void iluvatar_store<__ix_bfloat16, 2>(__ix_bfloat16* ptr, const float* in) {
  iluvatar_store_u1(ptr, iluvatar_pack_bf2(in[0], in[1]));
}

template<>
__device__ inline void iluvatar_load<float, 4>(const float* ptr, float* out) {
  uint4 raw = iluvatar_load_u4(ptr);
  out[0] = __uint_as_float(raw.x);
  out[1] = __uint_as_float(raw.y);
  out[2] = __uint_as_float(raw.z);
  out[3] = __uint_as_float(raw.w);
}

template<>
__device__ inline void iluvatar_store<float, 4>(float* ptr, const float* in) {
  uint4 raw;
  raw.x = __float_as_uint(in[0]);
  raw.y = __float_as_uint(in[1]);
  raw.z = __float_as_uint(in[2]);
  raw.w = __float_as_uint(in[3]);
  iluvatar_store_u4(ptr, raw);
}

template<>
__device__ inline void iluvatar_load<float, 8>(const float* ptr, float* out) {
  iluvatar_load<float, 4>(ptr, out);
  iluvatar_load<float, 4>(ptr + 4, out + 4);
}

template<>
__device__ inline void iluvatar_store<float, 8>(float* ptr, const float* in) {
  iluvatar_store<float, 4>(ptr, in);
  iluvatar_store<float, 4>(ptr + 4, in + 4);
}

template<>
__device__ inline void iluvatar_load<float, 2>(const float* ptr, float* out) {
  uint2 raw = iluvatar_load_u2(ptr);
  out[0] = __uint_as_float(raw.x);
  out[1] = __uint_as_float(raw.y);
}

template<>
__device__ inline void iluvatar_store<float, 2>(float* ptr, const float* in) {
  uint2 raw;
  raw.x = __float_as_uint(in[0]);
  raw.y = __float_as_uint(in[1]);
  iluvatar_store_u2(ptr, raw);
}

template<typename T>
__device__ float iluvatar_as_float(T value);

template<>
__device__ inline float iluvatar_as_float<__half>(__half value) {
  return __half2float(value);
}

template<>
__device__ inline float iluvatar_as_float<__ix_bfloat16>(__ix_bfloat16 value) {
  return __bfloat162float(value);
}

template<>
__device__ inline float iluvatar_as_float<float>(float value) {
  return value;
}

template<typename T>
__device__ T iluvatar_from_float(float value);

template<>
__device__ inline __half iluvatar_from_float<__half>(float value) {
  return __float2half(value);
}

template<>
__device__ inline __ix_bfloat16 iluvatar_from_float<__ix_bfloat16>(float value) {
  return __float2bfloat16(value);
}

template<>
__device__ inline float iluvatar_from_float<float>(float value) {
  return value;
}

// Force an IEEE round-to-nearest-even float -> T -> float precision barrier
// that LLVM -O3 cannot elide as a no-op fpext(fptrunc(v)).
template<typename T>
__device__ inline float iluvatar_round_float(float value);

template<>
__device__ inline float iluvatar_round_float<float>(float value) {
  return value;
}

template<>
__device__ inline float iluvatar_round_float<__ix_bfloat16>(float value) {
  unsigned int u = __float_as_uint(value);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    u |= 0x00400000u;
  } else {
    u += 0x7fffu + ((u >> 16) & 1u);
  }
  return __uint_as_float(u & 0xffff0000u);
}

template<>
__device__ inline float iluvatar_round_float<__half>(float value) {
  unsigned int tmp = static_cast<unsigned int>(__half_as_ushort(__float2half_rn(value)));
  asm volatile("" : "+r"(tmp));
  return __half2float(__ushort_as_half(static_cast<unsigned short>(tmp)));
}
