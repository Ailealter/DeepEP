/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */
// Modified by zhu-mingzhe71 2026

#ifndef DEEPEP_EP_GMM_FUSED_UDMA_LAUNCH_HPP
#define DEEPEP_EP_GMM_FUSED_UDMA_LAUNCH_HPP

#include <ATen/ATen.h>
#include <acl/acl.h>
#include <cstdint>

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

#include "catlass/catlass.hpp"
#include "catccos/dgemm/device/kernel_adapter.hpp"

namespace deepep::ep_gmm_fused {

template <class Kernel, class Params>
void LaunchUdmaKernel(const Params& params, uint32_t blockDim, aclrtStream stream, uint64_t fftsAddress)
{
    // Match DeviceDGemm::Run: zero selects the adapter without an explicit FFTS base.
    if (fftsAddress == 0) {
        Catccos::DGemm::Device::KernelAdapter<Kernel><<<blockDim, nullptr, stream>>>(params, nullptr);
    } else {
        Catccos::DGemm::Device::KernelAdapter<Kernel><<<blockDim, nullptr, stream>>>(params, fftsAddress, nullptr);
    }
}

template <class Config>
void LaunchUdma(const char* name, typename Config::Device::Arguments& arguments, const at::Tensor& anchor,
                uint32_t blockDim, aclrtStream stream, uint64_t fftsAddress)
{
    typename Config::Device deviceOp;
    const Catlass::Status initializeStatus = deviceOp.Initialize(arguments);
    TORCH_CHECK(initializeStatus == Catlass::Status::kSuccess, "failed to initialize the CatCCOS device operator");
    typename Config::Device::Params params = deviceOp.params();
    at::Tensor schedulerWorkspace;
    if constexpr (Config::kUseGmScheduler) {
        using Scheduler = typename Config::BlockMmadScheduler;
        const int64_t bytes = static_cast<int64_t>(blockDim * Scheduler::WORKSPACE_BYTES);
        schedulerWorkspace = at::empty({bytes}, anchor.options().dtype(at::kByte));
        TORCH_CHECK(reinterpret_cast<uintptr_t>(schedulerWorkspace.data_ptr()) % 64 == 0,
                    "scheduler workspace must be cache-line aligned");
        c10_npu::NPUCachingAllocator::recordStream(schedulerWorkspace.storage().data_ptr(),
                                                   c10_npu::getCurrentNPUStream());
        params.ptrSchedulerWorkspace = reinterpret_cast<uint8_t*>(schedulerWorkspace.data_ptr());
    }
    auto launch = [=]() -> int {
        // The callback may be queued. Retain the allocation until the kernel is submitted.
        (void)schedulerWorkspace;
        LaunchUdmaKernel<typename Config::Kernel>(params, blockDim, stream, fftsAddress);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi(name, launch);
}

}  // namespace deepep::ep_gmm_fused
#endif
