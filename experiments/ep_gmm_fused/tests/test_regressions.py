# Copyright (c) 2026, Lu Lu
# Modified by zhu-mingzhe71 2026

"""CPU regressions for tiling compatibility, resource budgets and Tensor contracts."""

import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

COMPONENT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tiling():
    path = COMPONENT / "python/deep_ep_experimental/ep_gmm_fused/_tiling.py"
    spec = importlib.util.spec_from_file_location("ep_gmm_tiling", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("reported_ub", [248 * 1024, 256 * 1024])
@pytest.mark.parametrize("rows", [29, 30])
def test_inverse_copy_budget(tiling, reported_ub, rows):
    case = dict(operator=tiling.GROUPED_MATMUL, shape=dict(m=128, k=256, n=2176), world_size=2, expert_num=2)
    profile = tiling.default_tiling(case)
    assert profile["local_copy_tile_rows"] == 29
    profile["local_copy_tile_rows"] = rows
    arguments = dict(n=2176, m=128, k=256, world_size=2, aic_cores=32, ub_bytes=reported_ub)
    if rows == 30:
        with pytest.raises(ValueError, match="UB capacity"):
            tiling.validate_tiling(tiling.GROUPED_MATMUL, profile, **arguments)
    else:
        tiling.validate_tiling(tiling.GROUPED_MATMUL, profile, **arguments)


def test_forward_copy_budget(tiling):
    case = dict(operator=tiling.ALL_TO_ALLV, shape=dict(m=128, k=256, n=256), world_size=2, expert_num=2)
    profile = tiling.default_tiling(case)
    for rows in (247, 248):
        profile["local_copy_tile_rows"] = rows
        if rows == 248:
            with pytest.raises(ValueError, match="UB capacity"):
                tiling.validate_tiling(tiling.ALL_TO_ALLV, profile, ub_bytes=256 * 1024)
        else:
            tiling.validate_tiling(tiling.ALL_TO_ALLV, profile)


@pytest.mark.parametrize(
    "world,experts,k,n,export,values",
    [
        (8, 256, 2048, 1024, False, (128, 256, 256, 128, 1536, 2, 64, 1, 0, 1)),
        (8, 256, 2048, 1024, True, (256, 256, 256, 32, 1280, 3, 16, 1, 24, 8)),
        (8, 256, 2048, 512, False, (256, 128, 256, 128, 1536, 2, 64, 1, 0, 1)),
        (8, 256, 2048, 512, True, (256, 128, 256, 64, 1280, 2, 8, 1, 0, 8)),
        (4, 28, 3584, 6144, True, (256, 256, 256, 32, 2048, 2, 16, 1, 8, 4)),
        (4, 28, 3584, 3072, True, (256, 256, 256, 32, 2048, 2, 16, 1, 8, 8)),
    ],
)
def test_forward_fixed_profiles(tiling, world, experts, k, n, export, values):
    case = dict(
        operator=tiling.ALL_TO_ALLV,
        shape=dict(m=131072, k=k, n=n),
        world_size=world,
        expert_num=experts,
        output_all_to_allv=export,
    )
    assert tiling.default_tiling(case) == dict(zip(tiling.TILING_FIELDS[tiling.ALL_TO_ALLV], values))
    if world == 4:
        for changes in (
            dict(output_all_to_allv=False),
            dict(expert_num=32),
            dict(world_size=8),
            dict(shape=dict(m=131071, k=k, n=n)),
            dict(shape=dict(m=131072, k=k + 1, n=n)),
            dict(shape=dict(m=131072, k=k, n=n + 1)),
        ):
            assert tiling.default_tiling(dict(case, **changes))["m0"] == 128


@pytest.mark.parametrize(
    "world,experts,k,n,values",
    [
        (8, 256, 1024, 2048, (128, 256, 256, 10, 4, 0, 2, 1)),
        (8, 256, 512, 2048, (128, 256, 256, 16, 16, 0, 2, 1)),
        (4, 28, 3072, 3584, (256, 256, 256, 8, 8, 2048, 3, 8)),
        (4, 28, 6144, 3584, (256, 256, 256, 8, 8, 2048, 2, 8)),
    ],
)
def test_inverse_fixed_profiles_and_legacy_overrides(tiling, world, experts, k, n, values):
    expected = dict(zip(tiling.TILING_FIELDS[tiling.GROUPED_MATMUL], values))
    # Rank-local M must not select different schedules under imbalanced routing.
    for m in (1, 131084, 262144):
        case = dict(operator=tiling.GROUPED_MATMUL, shape=dict(m=m, k=k, n=n), world_size=world, expert_num=experts)
        assert tiling.default_tiling(case) == expected
    legacy = {name: expected[name] for name in tiling.TILING_FIELDS[tiling.GROUPED_MATMUL][:5]}
    for profile in (expected, legacy):
        normalized = tiling.validate_tiling(tiling.GROUPED_MATMUL, profile, n=n, world_size=world, aic_cores=32)
        assert normalized == (
            expected if profile is expected else dict(legacy, stage_rows=0, workspace_stages=2, self_copy_cores=1)
        )
    assert len(legacy) == 5
    if world == 4:
        for changes in (dict(expert_num=32), dict(world_size=8), dict(shape=dict(m=1, k=k + 1, n=n))):
            default = tiling.default_tiling(dict(case, **changes))
            assert (default["stage_rows"], default["workspace_stages"], default["self_copy_cores"]) == (0, 2, 1)


@pytest.mark.parametrize("shape", [(128, 256, 256), (256, 128, 256), (256, 256, 256)])
@pytest.mark.parametrize("stages", [2, 3])
def test_inverse_physical_staging_bounds(tiling, shape, stages):
    profile = dict(zip(tiling.TILING_FIELDS[tiling.GROUPED_MATMUL], (*shape, 1, 8, 2048, stages, 8)))
    arguments = dict(n=3584, world_size=4, aic_cores=30, ub_bytes=256 * 1024)
    # Explicit staging works even when core count / EP is not divisible.
    assert tiling.validate_tiling(tiling.GROUPED_MATMUL, profile, **arguments) == profile
    for changes, match in (
        (dict(stage_rows=0), "divisible"),
        (dict(stage_rows=2049), "divisible"),
        (dict(workspace_stages=4), "workspace_stages"),
        (dict(self_copy_cores=0), "self_copy_cores"),
        (dict(self_copy_cores=30), "worker pool"),
        (dict(stage_rows=8192), "workspace"),
        (dict(local_copy_tile_rows=18), "UB capacity"),
    ):
        with pytest.raises(ValueError, match=match):
            tiling.validate_tiling(tiling.GROUPED_MATMUL, dict(profile, **changes), **arguments)


def test_search_deduplicates_derived_and_explicit_staging(tiling):
    case = dict(operator=tiling.GROUPED_MATMUL, shape=dict(m=131072, k=1024, n=2048), world_size=8, expert_num=256)
    candidates = tiling.candidates_for_case(
        case,
        space=dict(
            stage_rows=[0, 640],
            comm_interval=[10, 11],
            workspace_stages=[2],
            self_copy_cores=[1],
            local_copy_tile_rows=[4],
            **{"mmad": [[128, 256, 256]]},
        ),
        strategy="exhaustive",
        max_candidates=None,
        aic_cores=32,
    )
    assert candidates == [tiling.default_tiling(case)]


def test_small_ep_inverse_keeps_derived_staging(tiling):
    shape = dict(m=65536, k=3072, n=3584)
    case = dict(operator=tiling.GROUPED_MATMUL, shape=shape, world_size=8, expert_num=56)
    profile = tiling.default_tiling(case)
    assert profile["stage_rows"] == 0
    args = dict(**shape, world_size=8, aic_cores=30)
    with pytest.raises(ValueError, match="divisible"):
        tiling.validate_tiling(tiling.GROUPED_MATMUL, profile, **args)
    tiling.validate_tiling(tiling.GROUPED_MATMUL, dict(profile, stage_rows=128), **args)


@pytest.mark.parametrize("world", [16, 64, 128])
def test_large_ep_staging_bounds(tiling, world):
    for op, k, n in ((tiling.ALL_TO_ALLV, 3584, 6144), (tiling.GROUPED_MATMUL, 6144, 3584)):
        shape = dict(m=65536, k=k, n=n)
        case = dict(operator=op, shape=shape, world_size=world, expert_num=world * 7)
        profile = tiling.default_tiling(case)
        args = dict(**shape, world_size=world, aic_cores=32)
        tiling.validate_tiling(op, profile, **args)
        tiling.validate_tiling(op, dict(profile, stage_rows=128), **args)
        tiling.validate_tiling(op, dict(profile, m0=256, stage_rows=256), **args)
        if world > 32:
            with pytest.raises(ValueError, match="self_copy_cores"):
                tiling.validate_tiling(op, dict(profile, self_copy_cores=2), **args)


@pytest.mark.parametrize("world", [8, 128])
def test_symmetric_workspace_limit(tiling, world):
    # Each BF16 stage holds 32768 rows across ranks, with 4096 columns per row.
    stage_rows = 32768 // world
    for op in (tiling.ALL_TO_ALLV, tiling.GROUPED_MATMUL):
        shape = dict(m=65536, k=4096, n=4096)
        case = dict(operator=op, shape=shape, world_size=world, expert_num=world * 7)
        profile = dict(tiling.default_tiling(case), stage_rows=stage_rows)
        args = dict(**shape, world_size=world, aic_cores=32)
        tiling.validate_tiling(op, profile, **args)
        with pytest.raises(ValueError, match="512 MiB"):
            tiling.validate_tiling(op, dict(profile, stage_rows=stage_rows + profile["m0"]), **args)


@pytest.fixture
def ep(monkeypatch, tiling):
    # Load the Python operators and record calls at the native boundary.
    monkeypatch.delenv("DEEPEP_UDMA_RANKS_PER_NODE", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    name = "_test_ep_gmm"
    package = ModuleType(name)
    package.__path__ = [str(COMPONENT / "python/deep_ep_experimental/ep_gmm_fused")]
    monkeypatch.setitem(sys.modules, name, package)
    monkeypatch.setitem(sys.modules, name + "._tiling", tiling)
    monkeypatch.setitem(sys.modules, name + "._C", ModuleType(name + "._C"))
    package.core, package.native = Mock(), Mock()
    package.core.create_udma_runtime.side_effect = lambda *args: SimpleNamespace(capacity=args[3])
    torch = Mock(Tensor=object, ops=SimpleNamespace(deep_ep_ep_gmm_fused=package.native))
    torch.is_tensor.return_value = False
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch_npu", Mock())
    monkeypatch.setitem(sys.modules, "deep_ep._native", SimpleNamespace(require_native=lambda _: package.core))
    try:
        importlib.import_module(name + ".ops")
        yield package
    finally:
        for module in ("runtime", "ops", "routing"):
            sys.modules.pop(name + "." + module, None)


@pytest.mark.parametrize("world,width", [(8, 4), (16, 4), (32, 8), (64, 8), (128, 8)])
def test_bootstrap_and_export_route(ep, monkeypatch, world, width):
    rank = world - 1
    env = dict(WORLD_SIZE=world, LOCAL_WORLD_SIZE=width, RANK=rank, LOCAL_RANK=rank % width, GROUP_RANK=rank // width)
    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    config = ep.runtime.init_udma_group(init_method="tcp://127.0.0.1:29501")
    capacity = 512 * 1024**2 + 4096
    assert ep.core.create_udma_runtime.call_args.args[3] == capacity
    assert config.ranks_per_node == (width if world > 8 else 0)
    assert ep.native._attach_udma.call_args.args[4:] == ((capacity, width) if world > 8 else (capacity,))

    rows, experts = 257, world * 7
    local, received = ep.routing.build_rank_route_tables(rows, rank, world, experts)
    assert sum(local) == sum(received) == rows
    x = SimpleNamespace(shape=(rows, 256), device=config.device, dtype="bf16")
    weight = SimpleNamespace(shape=(7, 256, 256))
    ep.ops.alltoallv_gmm(x, weight, local, received, ep_size=world, expert_num=experts, output_all_to_allv=True)
    metadata = ep.native.all_to_allv_grouped_mat_mul_udma_export.call_args.args[-2]
    assert (metadata is None) == (world > 8)


def test_node_width_requires_contiguous_world_or_explicit_group_layout(ep, monkeypatch):
    for key, value in dict(WORLD_SIZE=16, LOCAL_WORLD_SIZE=8, RANK=9, LOCAL_RANK=1, GROUP_RANK=1).items():
        monkeypatch.setenv(key, str(value))
    width = ep.runtime._node_width
    world = tuple(range(16))
    subgroup = tuple(range(0, 32, 2))
    assert width(9, 16, world) == 8
    assert width(9, 16, subgroup) == 0
    monkeypatch.setenv("GROUP_RANK", "0")
    assert width(9, 16, world) == 0
    monkeypatch.setenv("DEEPEP_UDMA_RANKS_PER_NODE", "4")
    assert width(9, 16, subgroup) == 4
    assert width(0, 8, ()) == 0
    monkeypatch.setenv("DEEPEP_UDMA_RANKS_PER_NODE", "0")
    assert width(9, 16, subgroup) == 0


@pytest.mark.parametrize("width", ["-1", "3", "16", "bad"])
def test_invalid_node_width_rejected_before_allocation(ep, monkeypatch, width):
    monkeypatch.setenv("DEEPEP_UDMA_RANKS_PER_NODE", width)
    with pytest.raises(ValueError, match="DEEPEP_UDMA_RANKS_PER_NODE"):
        ep.runtime.init_udma_group(rank=0, world_size=16, local_rank=0, init_method="tcp://127.0.0.1:29501")
    ep.core.create_udma_runtime.assert_not_called()


@pytest.mark.parametrize("world", [1, 8, 16, 128])
@pytest.mark.parametrize("experts", [1, 33, 64, 65])
def test_both_operators_check_local_expert_count_before_dispatch(ep, world, experts):
    config = ep.runtime.init_udma_group(rank=0, world_size=world, local_rank=0, init_method="tcp://127.0.0.1:29501")
    count = world * experts
    route = [1] * count
    x = SimpleNamespace(shape=(count, 256), device=config.device, dtype="bf16")
    weight = SimpleNamespace(shape=(experts, 256, 256))
    for op in (ep.ops.alltoallv_gmm, ep.ops.gmm_alltoallv):
        if experts > 64:
            with pytest.raises(ValueError, match="local expert count must not exceed 64"):
                op(x, weight, route, route, ep_size=world, expert_num=count)
        else:
            op(x, weight, route, route, ep_size=world, expert_num=count)
    assert ep.native.all_to_allv_grouped_mat_mul_udma.call_count == int(experts <= 64)
    assert ep.native.grouped_mat_mul_all_to_allv_udma_out.call_count == int(experts <= 64)


@pytest.mark.parametrize("world,heap", [(129, 1 << 30), (8, 512 * 1024**2), (128, 512 * 1024**2 + 4096)])
def test_invalid_domain_rejected_before_allocation(ep, world, heap):
    with pytest.raises(ValueError):
        ep.runtime.init_udma_group(
            rank=0, world_size=world, local_rank=0, init_method="tcp://127.0.0.1:29501", heap_size=heap
        )
    ep.core.create_udma_runtime.assert_not_called()


def test_group_bootstrap_attaches_large_workspace(ep, monkeypatch):
    dist = ep.runtime.torch.distributed
    dist.get_backend.return_value = "gloo"
    dist.get_rank.return_value = 1
    dist.get_world_size.return_value = 16
    dist.get_process_group_ranks.return_value = list(range(16))
    ep.core.runtime_busy.return_value = False
    ep.core.udma_unique_id_size.return_value = 16
    agree = Mock()
    monkeypatch.setattr(ep.runtime, "_agree", agree)
    ep.runtime.init_udma_group(group=object(), local_rank=1)
    assert agree.call_args.args[3] is True
    assert ep.native._attach_udma.call_args.args[-1] == 512 * 1024**2 + 4096


def test_native_tiling_validation(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler required for production Host validation")
    source = tmp_path / "budget.cpp"
    source.write_text(
        """#include "tiling_validation.hpp"
#include <cassert>
using namespace deepep::ep_gmm_fused::TilingValidation;
int main() {
    assert(LocalCopyRowCapacity(2176, 256 * 1024) == 29);
    assert(LocalCopyRowCapacity(2176, 248 * 1024) == 29);
    assert(LocalCopyRowCapacity(2176, 128 * 1024) == 15);
    assert(LocalCopyRowCapacity(2176, 256) == 0);
    assert(LocalCopyRowCapacity(0, 256 * 1024) == 0);
    GroupedMatMul inverse{128, 256, 256, 10, 29};
    assert(ValidateGroupedMatMul(inverse, 2176, 2, 32, 256 * 1024) == nullptr);
    inverse.localCopyTileRows = 30;
    assert(ValidateGroupedMatMul(inverse, 2176, 2, 32, 256 * 1024) != nullptr);
    AllToAllV forward{128, 256, 256, 64, 1280, 2, 247, 1, 0, 1};
    assert(ValidateAllToAllV(forward, 128, 256, 2, 32, 256 * 1024) == nullptr);
    forward.localCopyTileRows = 248;
    assert(ValidateAllToAllV(forward, 128, 256, 2, 32, 256 * 1024) != nullptr);
    int64_t physical[]{256, 256, 256, 1, 8, 2048, 3, 8};
    int64_t legacy[]{128, 256, 256, 10, 4};
    assert(ParseGroupedMatMul(physical, 8, inverse) == nullptr);
    assert(ValidateGroupedMatMul(inverse, 3584, 4, 30, 248 * 1024) == nullptr);
    inverse.selfCopyCores = 30;
    assert(ValidateGroupedMatMul(inverse, 3584, 4, 30, 248 * 1024) != nullptr);
    assert(ParseGroupedMatMul(legacy, 5, inverse) == nullptr);
    assert(inverse.stageRows == 0 && inverse.workspaceStages == 2 && inverse.selfCopyCores == 1);
    assert(ParseGroupedMatMul(physical, 7, inverse) != nullptr);
    physical[6] = 4;
    assert(ParseGroupedMatMul(physical, 8, inverse) != nullptr);
}
""",
        encoding="utf-8",
    )
    binary = tmp_path / ("budget.exe" if sys.platform == "win32" else "budget")
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I" + str(COMPONENT / "csrc"),
            str(source),
            "-o",
            str(binary),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, capture_output=True, timeout=10)


@pytest.fixture(scope="module")
def torch_contracts(tmp_path_factory):
    torch = pytest.importorskip("torch")
    if sys.platform != "linux" or not (shutil.which("c++") or shutil.which("g++")):
        pytest.skip("Linux C++ compiler required for CPU ATen contract tests")
    from torch.utils.cpp_extension import load_inline

    extension = load_inline(
        name="ep_gmm_fused_contract_tests",
        cpp_sources="""#include "tensor_validation.hpp"
void overlap(const at::Tensor& out, const at::Tensor& input) {
    deepep::ep_gmm_fused::CheckNoOverlap(out, input, "out", "input");
}
at::Tensor inverse_meta(const at::Tensor& x, const at::Tensor& weight,
                        const at::Tensor& local, const at::Tensor& global,
                        const at::Tensor& out, bool preallocated) {
    if (preallocated) {
        return deepep::ep_gmm_fused::GroupedMatMulAllToAllVUdmaOutMeta(x, weight, local, global, 2, 2, out, {});
    }
    return deepep::ep_gmm_fused::GroupedMatMulAllToAllVUdmaMeta(x, weight, local, global, 2, 2, {});
}
""",
        functions=["overlap", "inverse_meta"],
        extra_include_paths=[str(COMPONENT / "csrc")],
        extra_cflags=["-O0"],
        build_directory=str(tmp_path_factory.mktemp("aten-contracts")),
    )
    return torch, extension


def test_contiguous_view_overlap(torch_contracts):
    torch, extension = torch_contracts
    storage = torch.empty(131072, dtype=torch.bfloat16)
    output = storage[:65536].view(256, 256)
    for other in (storage[256:65792].view(256, 256), output):
        with pytest.raises(RuntimeError, match="must not overlap"):
            extension.overlap(output, other)
        with pytest.raises(RuntimeError, match="must not overlap"):
            extension.overlap(other, output)
    extension.overlap(output, storage[65536:].view(256, 256))
    extension.overlap(output, torch.empty_like(output))
    extension.overlap(storage[:0], storage[:0])
    extension.overlap(output, storage[:0])
    # Route tensors may be reinterpreted views of the same allocation.
    with pytest.raises(RuntimeError, match="must not overlap"):
        extension.overlap(output, storage.view(torch.int64))


@pytest.mark.parametrize("fake", [False, True])
def test_inverse_meta_requires_known_output_rows(torch_contracts, fake):
    torch, extension = torch_contracts
    x = torch.empty((2, 256), device="meta", dtype=torch.bfloat16)
    weight = torch.empty((1, 256, 256), device="meta", dtype=torch.bfloat16)
    local = torch.tensor([1, 3], dtype=torch.int64, device="meta")
    global_counts = torch.tensor([1, 1], dtype=torch.int64, device="meta")
    out = torch.empty((4, 256), device="meta", dtype=torch.bfloat16)
    if fake:
        from torch._subclasses.fake_tensor import FakeTensorMode

        mode = FakeTensorMode()
        x, weight, local, global_counts, out = map(mode.from_tensor, (x, weight, local, global_counts, out))
    with pytest.raises(RuntimeError, match="require out="):
        extension.inverse_meta(x, weight, local, global_counts, out, False)
    result = extension.inverse_meta(x, weight, local, global_counts, out, True)
    assert result.shape == (4, 256)


def test_version_uses_distribution_metadata(monkeypatch):
    from importlib import metadata

    monkeypatch.setattr(metadata, "version", lambda name: "0.1.0.dev99" if name == "ascend-deepep" else None)
    path = COMPONENT / "python/deep_ep_experimental/ep_gmm_fused/_version.py"
    spec = importlib.util.spec_from_file_location("component_version", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.__version__ == "0.1.0.dev99"
