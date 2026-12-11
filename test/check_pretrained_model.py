from pathlib import Path
import sys
import torch

# 当前脚本位于 LiTEN-FF/test，上一层是仓库根目录
repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo))

from model.LiTEN_FF import LiTEN

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

checkpoint = repo / "checkpoints/LiTEN_SPICE.model"

model = torch.load(
    checkpoint,
    map_location=device,
    weights_only=False,
)

if not isinstance(model, torch.nn.Module):
    raise TypeError("权重不是完整模型，需要进一步检查保存格式")

model = model.to(device).eval()
dtype = next(model.parameters()).dtype

print("运行设备：", device)
print("模型类型：", type(model).__name__)
print("参数数量：", sum(p.numel() for p in model.parameters()))

# 用一个水分子检查接口
z = torch.tensor([8, 1, 1], dtype=torch.long, device=device)

pos = torch.tensor(
    [
        [0.000, 0.000, 0.000],
        [0.958, 0.000, 0.000],
        [-0.240, 0.927, 0.000],
    ],
    dtype=dtype,
    device=device,
    requires_grad=True,
)

batch = torch.zeros(3, dtype=torch.long, device=device)

# 双向邻居图，包含自边
indices = torch.arange(3, device=device)
edge_index = torch.cartesian_prod(
    indices, indices
).T.contiguous()

energy = model(
    z=z,
    pos=pos,
    batch=batch,
    edge_index=edge_index,
    n_graph=1,
    shift=None,
)

forces = -torch.autograd.grad(energy.sum(), pos)[0]

assert energy.numel() == 1
assert forces.shape == (3, 3)
assert torch.isfinite(energy).all(), "能量出现 NaN 或 Inf"
assert torch.isfinite(forces).all(), "力出现 NaN 或 Inf"

print("模型原始能量输出：", energy.detach().cpu().numpy())
print("原子力：\n", forces.detach().cpu().numpy())
print("检查通过：模型加载、前向计算和坐标求导成功")
