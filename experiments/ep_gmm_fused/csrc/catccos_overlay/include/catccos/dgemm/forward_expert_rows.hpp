/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef CATCCOS_DGEMM_FORWARD_EXPERT_ROWS_HPP
#define CATCCOS_DGEMM_FORWARD_EXPERT_ROWS_HPP

#include <cstdint>

#include "catlass/catlass.hpp"

namespace Catccos::DGemm {

// Sequential expert fragments for one source rank. The tables remain in GM;
// only this 16-byte cursor stays local. Clear the previous active entries before
// publishing the next fragments, so consumers never see stale token counts.
struct ForwardActiveCursor {
    uint32_t expert{0};
    uint32_t consumed{0};
    uint32_t previousBegin{0};
    uint32_t previousEnd{0};

    template <class Sink>
    CATLASS_DEVICE void Update(Sink& sink, uint32_t experts, uint32_t rows)
    {
        for (uint32_t e = previousBegin; e < previousEnd; ++e) {
            sink.Clear(e);
        }
        previousBegin = expert;
        uint32_t offset = 0;
        while (expert < experts && offset < rows) {
            const uint32_t count = sink.Count(expert);
            if (consumed == count) {
                ++expert;
                consumed = 0;
                continue;
            }
            const uint32_t available = count - consumed;
            const uint32_t remaining = rows - offset;
            const uint32_t take = available < remaining ? available : remaining;
            sink.Emit(expert, consumed, offset, take);
            consumed += take;
            offset += take;
            if (consumed == count) {
                ++expert;
                consumed = 0;
            }
        }
        previousEnd = expert + (consumed != 0);
    }
};

namespace Kernel::ExpertRows {

struct Span {
    uint32_t rows;
    uint32_t inputRow;
    uint32_t outputRow;
};

// A tile is a borrowed interval of one expert's source spans. K panels reuse
// the first span and both copy engines see precisely the same logical rows.
struct RowWindow {
    const Span* next;
    uint32_t skip;
    uint32_t rows;

    CATLASS_DEVICE Span Take()
    {
        Span part = *next++;
        part.inputRow += skip;
        part.outputRow += skip;
        const uint32_t available = part.rows - skip;
        part.rows = available < rows ? available : rows;
        rows -= part.rows;
        skip = 0;
        return part;
    }

    // Adjacent output rows may come from disjoint staging buffers. Coalesce
    // writes only when this round covers a contiguous range in the result.
    CATLASS_DEVICE Span TakeOutput()
    {
        Span part = Take();
        while (rows != 0 && next->outputRow == part.outputRow + part.rows) {
            part.rows += Take().rows;
        }
        return part;
    }
};

// Store at most one span per source, in rank order. The staging capacity
// bounds input rows and the Host validates the uint32 output row count.
template <uint32_t MaxSources>
struct RowMap {
    Span spans[MaxSources];

    template <class Scheduler>
    CATLASS_DEVICE uint32_t ReadExpert(Scheduler& scheduler, uint32_t expert, uint32_t stage, uint32_t stageRows)
    {
        const uint32_t ranks = scheduler.problemShape.rankSize();
        uint32_t count = 0;
        uint32_t total = 0;
        for (uint32_t peer = 0; peer < ranks; ++peer) {
            const auto index = Scheduler::TableIndex(expert, peer);
            const uint32_t rows = scheduler.commContext.tokenNumList[index];
            if (rows != 0) {
                const uint32_t inputRow = (stage * ranks + peer) * stageRows +
                                          static_cast<uint32_t>(scheduler.commContext.tokenOffsetList[index]);
                const uint32_t outputRow = static_cast<uint32_t>(scheduler.outputOffsetList[index] +
                                                                 scheduler.commContext.inGroupOffsetList[index]);
                spans[count++] = {rows, inputRow, outputRow};
                total += rows;
            }
        }
        return total;
    }

    // Called for a nonempty tile contained in the interval returned by ReadExpert.
    CATLASS_DEVICE RowWindow Slice(uint32_t first, uint32_t rows) const
    {
        const Span* part = spans;
        while (first >= part->rows) {
            first -= part->rows;
            ++part;
        }
        return {part, first, rows};
    }
};

}  // namespace Kernel::ExpertRows
}  // namespace Catccos::DGemm

#endif  // CATCCOS_DGEMM_FORWARD_EXPERT_ROWS_HPP
