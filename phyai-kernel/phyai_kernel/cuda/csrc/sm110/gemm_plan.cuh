#pragma once

static void ck(cutlass::Status s) {
  if (s != cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(s));
}
static void cu(cudaError_t s) {
  if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
struct Plan {
  void* workspace = nullptr;
  Gemm gemm;
  Gemm::Arguments args;
  Plan(int m, int n, int k, void* x, void* w, void* b, void* y, cudaStream_t stream, int swizzle, int raster) {
#ifdef FIXED_K
    if (k != FIXED_K) throw std::runtime_error("unexpected reduction dimension");
#endif
#ifdef PHYAI_G13_TAIL
    if (m != 560 || n != 2560) throw std::runtime_error("unexpected prefix projection shape");
#elif defined(PHYAI_G13_DYNAMIC)
    if ((m != 528 && m != 624) || n != 2560) throw std::runtime_error("unexpected prefix projection shape");
#endif
    int mm = ORIENT ? n : m, nn = ORIENT ? m : n;
    auto sa = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideA{}, make_shape(mm, k, 1));
    auto sb = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideB{}, make_shape(nn, k, 1));
    auto sd = cutlass::make_cute_packed_stride(typename Gemm::GemmKernel::StrideD{}, make_shape(mm, nn, 1));
    int active_device = 0;
    cu(cudaGetDevice(&active_device));
    int sms = 0;
    cu(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, active_device));
    cutlass::KernelHardwareInfo hw;
    hw.device_id = active_device;
    hw.sm_count = sms;
    args = {cutlass::gemm::GemmUniversalMode::kGemm,
#ifdef FIXED_K
            ProblemShape{mm, nn, Int<FIXED_K>{}, 1},
#else
            {mm, nn, k, 1},
#endif
            {(Element*)(ORIENT ? w : x), sa, (Element*)(ORIENT ? x : w), sb},
            {{}, (Element*)y, sd, (Element*)y, sd},
            hw};
    if (swizzle < 0 || swizzle > 32 || raster < 0 || raster > 2) throw std::runtime_error("Invalid scheduler configuration");
    args.scheduler.max_swizzle_size = swizzle;
    using Raster = decltype(args.scheduler.raster_order);
#ifdef PHYAI_DENSE_SCHEDULER
    if (raster != 0) throw std::runtime_error("Dense scheduler requires raster 0");
    args.scheduler.raster_order = Raster::AlongM;
#else
    args.scheduler.raster_order = raster == 1 ? Raster::AlongM : raster == 2 ? Raster::AlongN : Raster::Heuristic;
#endif

    set_bias(args.epilogue.thread, (Element*)b);
    ck(Gemm::can_implement(args));
    size_t bytes = Gemm::get_workspace_size(args);
    if (bytes) cu(cudaMalloc(&workspace, bytes));
    try {
      ck(gemm.initialize(args, workspace, stream));
    } catch (...) {
      if (workspace) cudaFree(workspace);
      throw;
    }
  }
  ~Plan() {
    if (workspace) cudaFree(workspace);
  }
  void run(void* x, void* w, void* b, void* y, cudaStream_t stream) {
    args.mainloop.ptr_A = (Element*)(ORIENT ? w : x);
    args.mainloop.ptr_B = (Element*)(ORIENT ? x : w);
    args.epilogue.ptr_C = (Element*)y;
    args.epilogue.ptr_D = (Element*)y;
    set_bias(args.epilogue.thread, (Element*)b);
    ck(Kernel::initialize_workspace(args, workspace, stream));
    ck(gemm.update(args, workspace));
    ck(gemm.run(stream, nullptr, kLaunchWithPdl));
  }
};

#include "gemm_ffi.cuh"
