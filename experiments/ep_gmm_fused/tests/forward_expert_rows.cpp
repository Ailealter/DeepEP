#include <cassert>
#include <cstdint>
#include <initializer_list>

#include "catccos/dgemm/forward_expert_rows.hpp"
#include "tiling_validation.hpp"

namespace {
using Catccos::DGemm::ForwardActiveCursor;
using Catccos::DGemm::Kernel::ExpertRows::RowMap;
using deepep::ep_gmm_fused::TilingValidation::FullKLocalCopyColumns;

constexpr uint32_t kMaxRanks = 128;
constexpr uint32_t kExperts = 4;
constexpr uint32_t kStageRows = 128;

// Present the same expert-major table interface to the production cursor and row map.
struct Schedule {
    struct {
        uint32_t ranks;
        uint32_t rankSize() const
        {
            return ranks;
        }
    } problemShape;
    struct {
        uint32_t tokenNumList[kExperts * kMaxRanks]{};
        uint64_t inGroupOffsetList[kExperts * kMaxRanks]{};
        uint64_t tokenOffsetList[kExperts * kMaxRanks]{};
    } commContext;
    uint64_t outputOffsetList[kExperts * kMaxRanks]{};

    static uint32_t TableIndex(uint32_t expert, uint32_t rank)
    {
        return expert * kMaxRanks + rank;
    }
};

struct Source {
    Schedule& schedule;
    uint32_t rank;

    uint32_t Count(uint32_t expert) const
    {
        // One row per source, an empty expert, a split expert and a sparse tail.
        const uint32_t rows[] = {1, 0, 257, rank % 3};
        return rows[expert];
    }

    void Clear(uint32_t expert)
    {
        schedule.commContext.tokenNumList[Schedule::TableIndex(expert, rank)] = 0;
    }

    void Emit(uint32_t expert, uint32_t consumed, uint32_t offset, uint32_t count)
    {
        const auto index = Schedule::TableIndex(expert, rank);
        schedule.commContext.tokenNumList[index] = count;
        schedule.commContext.inGroupOffsetList[index] = consumed;
        schedule.commContext.tokenOffsetList[index] = offset;
    }
};

void CheckRows(uint32_t ranks)
{
    Schedule schedule{};
    schedule.problemShape.ranks = ranks;
    ForwardActiveCursor cursors[kMaxRanks]{};
    // Exercise offsets above INT32_MAX without allocating the output tensor.
    uint64_t output = UINT32_MAX - 40000U;
    for (uint32_t expert = 0; expert < kExperts; ++expert) {
        for (uint32_t rank = 0; rank < ranks; ++rank) {
            schedule.outputOffsetList[Schedule::TableIndex(expert, rank)] = output;
            output += Source{schedule, rank}.Count(expert);
        }
    }

    const uint64_t sparseRows = output - schedule.outputOffsetList[Schedule::TableIndex(3, 0)];

    // Reuse the first slot on round 2, then drain once to catch stale fragments.
    for (uint32_t round = 0; round < 4; ++round) {
        for (uint32_t rank = 0; rank < ranks; ++rank) {
            Source source{schedule, rank};
            cursors[rank].Update(source, kExperts, kStageRows);
        }
        const uint32_t slot = round % 2;
        RowMap<kMaxRanks> map;
        assert(map.ReadExpert(schedule, 1, slot, kStageRows) == 0);
        assert(map.ReadExpert(schedule, 0, slot, kStageRows) == (round == 0 ? ranks : 0));
        if (round == 0) {
            auto tile = map.Slice(0, ranks);
            auto scatter = tile;
            assert(scatter.TakeOutput().rows == ranks && scatter.rows == 0);
            for (uint32_t rank = 0; rank < ranks; ++rank) {
                auto row = tile.Take();
                assert(row.rows == 1 && row.inputRow == rank * kStageRows);
                assert(row.outputRow == schedule.outputOffsetList[rank]);
            }
        }
        // The first expert occupies one slot row per rank before the 257-row expert.
        const uint32_t counts[] = {127, 128, 2, 0};
        assert(map.ReadExpert(schedule, 2, slot, kStageRows) == counts[round] * ranks);
        if (round < 3) {
            // Start inside the penultimate source and cross a gap in the output.
            auto tile = map.Slice(counts[round] * (ranks - 1) - 1, 2);
            const uint32_t consumed[] = {0, 127, 255};
            const auto base = Schedule::TableIndex(2, ranks - 2);
            const auto input = (slot * ranks + ranks - 2) * kStageRows + (round == 0);
            auto first = tile.TakeOutput();
            assert(first.inputRow == input + counts[round] - 1);
            assert(first.rows == 1 &&
                   first.outputRow == schedule.outputOffsetList[base] + consumed[round] + counts[round] - 1);
            auto second = tile.TakeOutput();
            assert(second.rows == 1 && second.outputRow == schedule.outputOffsetList[base + 1] + consumed[round]);
            assert(second.inputRow == input + kStageRows && tile.rows == 0);
        }
        assert(map.ReadExpert(schedule, 3, slot, kStageRows) == (round == 2 ? sparseRows : 0U));
    }
}
}  // namespace

int main()
{
    for (uint32_t ranks : {16U, 32U, 64U, 128U}) {
        CheckRows(ranks);
    }

    constexpr uint32_t bytes = 2 * 4 * 3584 * sizeof(uint16_t) + 256;
    assert(FullKLocalCopyColumns(3584, 256, 4, bytes) == 3584);
    assert(FullKLocalCopyColumns(3584, 256, 4, bytes - 1) == 0);
    assert(FullKLocalCopyColumns(3583, 256, 4, bytes) == 0);
    assert(FullKLocalCopyColumns(3968, 256, 16, 256 * 1024) == 0);
}
