/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef CATCCOS_DGEMM_KERNEL_ALLTOALLV_GMM_EXPERT_ROWS_HPP
#define CATCCOS_DGEMM_KERNEL_ALLTOALLV_GMM_EXPERT_ROWS_HPP

#include "catlass/gemm/block/block_mmad.hpp"
#include "catccos/catccos.hpp"
#include "catccos/dgemm/forward_expert_rows.hpp"

namespace Catccos::DGemm::Kernel::ExpertRows {

struct Input {
    __gm__ bfloat16_t* base;
    RowWindow window;
    uint32_t stride;
    uint32_t column;
    uint32_t columns;
};

template <class Coord, class Shape>
CATLASS_DEVICE Input GetTile(const Input& input, const Coord& coord, const Shape& shape)
{
    // BlockMmad's GM A prefetch selects K slabs; M already describes one tile.
    return {input.base, input.window, input.stride, input.column + static_cast<uint32_t>(tla::get<1>(coord)),
            static_cast<uint32_t>(tla::get<1>(shape))};
}

struct GatherToL1 {
    template <class L1Tensor>
    CATLASS_DEVICE void operator()(const L1Tensor& dst, const Input& input) const
    {
        AscendC::GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(input.base);
        // RowMajor BF16 -> zN, matching Ascend950 CATLASS GM-to-L1. One
        // logical M-row in this K panel starts on a full 32-byte C0 boundary.
        AscendC::Nd2NzParams copy{};
        copy.ndNum = 1;
        copy.dValue = input.columns;
        copy.srcDValue = input.stride;
        copy.dstNzC0Stride = tla::get<1, 1>(dst.stride()) / 16;
        copy.dstNzNStride = tla::get<0, 0>(dst.stride()) / 16;
        uint32_t row = 0;
        auto window = input.window;
        while (window.rows != 0) {
            const auto part = window.Take();
            copy.nValue = part.rows;
            const auto l1Offset = dst.layout()(tla::MakeCoord(row, 0U));
            AscendC::DataCopy(dst.data()[l1Offset],
                              gm[static_cast<uint64_t>(part.inputRow) * input.stride + input.column], copy);
            row += part.rows;
        }
    }
};

struct Output {
    __gm__ bfloat16_t* base;
    RowWindow window;
    uint32_t stride;
    uint32_t column;
    uint32_t columns;
};

struct ScatterFromL0C {
    template <class L0Tensor>
    CATLASS_DEVICE void operator()(const Output& output, const L0Tensor& src) const
    {
        AscendC::GlobalTensor<bfloat16_t> gm;
        gm.SetGlobalBuffer(output.base);
        AscendC::DataCopyCO12DstParams copy{};
        copy.nSize = output.columns;
        copy.dstStride = output.stride;
        copy.srcStride = tla::get<1, 1>(src.stride()) / tla::get<0, 0>(src.stride());
        copy.quantPre = QuantMode_t::F322BF16;
        copy.nz2ndEn = true;
        copy.unitFlag = 0;
        AscendC::SetFixpipeNz2ndFlag(1, 1, 1);
        uint32_t row = 0;
        auto window = output.window;
        while (window.rows != 0) {
            const auto part = window.TakeOutput();
            copy.mSize = part.rows;
            const auto l0Offset = src.layout()(tla::Add(src.coord(), tla::MakeCoord(row, 0U)));
            AscendC::DataCopy(gm[static_cast<uint64_t>(part.outputRow) * output.stride + output.column],
                              src.data()[l0Offset], copy);
            row += part.rows;
        }
    }
};

template <class OriginalCopy>
struct TileCopy : OriginalCopy {
    template <class Tensor>
    using CopyGmToL1A = GatherToL1;
    template <class Tensor>
    using CopyL0CToDst = ScatterFromL0C;
};

template <class OriginalBlock>
using Block = Catlass::Gemm::Block::BlockMmadTla<
    Catlass::Gemm::MmadPingpong<typename OriginalBlock::ArchTag, false>, typename OriginalBlock::L1TileShape,
    typename OriginalBlock::L0TileShape, typename OriginalBlock::ElementA, typename OriginalBlock::ElementB,
    typename OriginalBlock::ElementC, void, TileCopy<typename OriginalBlock::TileCopy>>;

}  // namespace Catccos::DGemm::Kernel::ExpertRows

#endif
