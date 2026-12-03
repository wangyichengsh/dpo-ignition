"""
tests_stable_head.py —— fp32 logits 融合路径 (stable_head_token_logprob) 的检查
用法: python tests_stable_head.py [项目根目录]   (CPU 即可)

1. gradcheck (fp64)
2. 单次 logprob: 与 fp64 真值对比 (真值 = 同一份 bf16 hidden/weight 的精确 logits)
3. DPO 场景: policy 相对 ref 只有小偏移时, Σ(lp_policy - lp_ref) 的误差
4. 梯度: 与 fp64 真值的余弦 / 相对误差, 及与旧 bf16 路径对比
5. lm_head 被 prepare_model_for_kbit_training 升到 fp32 (值仍在 bf16 网格) 时结果不变
6. 外层 autocast(bf16) 下不被压回 bf16
7. 为反向保存的显存
"""
import sys
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else ".")
import torch
import torch.nn.functional as F
from ignition.stable_ce import (stable_token_logprob, stable_head_token_logprob,
                                weight_is_bf16_exact)

torch.manual_seed(0)
H, V = 256, 8192


def make(n, H=H, V=V, tgt_boost=6.0):
    h = (torch.randn(n, H) * 1.0).bfloat16()
    W = (torch.randn(V, H) * (3.0 / H ** 0.5)).bfloat16()        # logits 标准差 ~3
    t = torch.randint(0, V, (n,))
    W[t] += (h.float() * (tgt_boost / H)).bfloat16()            # 让目标 token 有典型 margin
    return h, W, t


def true_lp(h, W, t):
    z = h.double() @ W.double().t()
    return torch.log_softmax(z, -1)[torch.arange(len(t)), t]


def old_path(h, W, t):            # 旧: autocast 下 head(hj) 出 bf16 logits, 再进 stable
    return stable_token_logprob((h @ W.t()).bfloat16(), t)[0]


def new_path(h, W, t, **kw):
    return stable_head_token_logprob(h, W, t, vocab_chunk=3000, **kw)[0]   # 故意用不整除的块


ok = True
def check(name, cond):
    global ok
    ok &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")


print("== 1. gradcheck (fp64) ==")
h = torch.randn(5, 7, dtype=torch.float64, requires_grad=True)
W = torch.randn(11, 7, dtype=torch.float64); t = torch.randint(0, 11, (5,))
gw = torch.tensor([1., -2., .5, 3., 0.], dtype=torch.float64)
check("gradcheck", torch.autograd.gradcheck(
    lambda x: (stable_head_token_logprob(x, W, t, vocab_chunk=4)[0] * gw).sum(), (h,)))

print("== 2. 单次 logprob 误差 (与 fp64 真值) ==")
h, W, t = make(512)
lt = true_lp(h, W, t)
e_old = (old_path(h, W, t).double() - lt).abs().max().item()
e_new = (new_path(h, W, t).double() - lt).abs().max().item()
print(f"  max |err|: bf16 logits {e_old:.2e}   fp32 logits {e_new:.2e}")
check("fp32 路径误差 < 1e-5", e_new < 1e-5)

print("== 3. DPO: Σ(lp_policy - lp_ref), policy = ref + 小偏移 ==")
h, W, t = make(4000)
for d in [1e-1, 1e-2, 1e-3]:
    hp = (h.float() + d * torch.randn_like(h.float())).bfloat16()    # policy 隐藏态 (bf16)
    truth = (true_lp(hp, W, t) - true_lp(h, W, t)).sum().item()
    old = (old_path(hp, W, t).double() - old_path(h, W, t).double()).sum().item()
    new = (new_path(hp, W, t).double() - new_path(h, W, t).double()).sum().item()
    ro, rn = abs(old - truth) / abs(truth), abs(new - truth) / abs(truth)
    print(f"  shift {d:g}: 真值 {truth:+.4e} | bf16 logits {old:+.4e} (相对误差 {ro:.1%})"
          f" | fp32 logits {new:+.4e} (相对误差 {rn:.1e})")
    check(f"shift {d:g}: fp32 路径相对误差 < 1e-3", rn < 1e-3)
check("起点 policy==ref 时差值恰为 0",
      (new_path(h, W, t) - new_path(h, W, t)).abs().max().item() == 0.0)

print("== 4. 梯度 (对 hidden) ==")
h, W, t = make(256)
hd = h.double().requires_grad_(True)
true_lp(hd, W, t).sum().backward(); g_true = hd.grad.flatten()
res = {}
for name, fn in [("bf16 logits", old_path), ("fp32 logits", new_path)]:
    x = h.clone().requires_grad_(True)
    fn(x, W, t).sum().backward()
    g = x.grad.double().flatten()
    res[name] = ((g - g_true).norm() / g_true.norm()).item()
    cos = (g @ g_true / (g.norm() * g_true.norm())).item()
    print(f"  {name}: grad dtype {x.grad.dtype}, 相对 L2 误差 {res[name]:.2e}, cos {cos:.6f}")
check("fp32 路径梯度误差不劣于旧路径", res["fp32 logits"] <= res["bf16 logits"] * 1.05)

print("== 5. lm_head 升为 fp32 (值在 bf16 网格) ==")
h, W, t = make(128)
W32 = W.float()
check("weight_is_bf16_exact(fp32 copy) == True", weight_is_bf16_exact(W32, rows=1000))
check("weight_is_bf16_exact(真 fp32) == False", not weight_is_bf16_exact(W32 + 1e-4, rows=1000))
a = new_path(h, W, t); b = new_path(h, W32, t, exact_bf16=True); c = new_path(h, W32, t)
check("bf16 weight / fp32 exact / fp32 通用 三者一致",
      (a - b).abs().max().item() < 1e-6 and (a - c).abs().max().item() < 1e-6)
x = h.clone().requires_grad_(True); new_path(x, W32, t, exact_bf16=True).sum().backward()
check("fp32 weight 下反向可用, 梯度 dtype = hidden dtype", x.grad.dtype == torch.bfloat16)

print("== 6. 外层 autocast(bf16) ==")
with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
    lp_ac, a_ac = stable_head_token_logprob(h, W, t)
check(f"autocast 下输出 dtype {lp_ac.dtype}, 数值与无 autocast 一致",
      lp_ac.dtype == torch.float32 and (lp_ac - a).abs().max().item() < 1e-6)

print("== 7. 为反向保存的显存 (N=1024, V=152064, H=5120 的估算按比例缩小) ==")
N, VV, HH = 1024, 32768, 512
hh = torch.randn(N, HH).bfloat16().requires_grad_(True)
WW = (torch.randn(VV, HH) * 0.05).bfloat16(); tt = torch.randint(0, VV, (N,))
for name, fn in [("bf16 logits + stable", lambda: stable_token_logprob(hh @ WW.t(), tt)),
                 ("fused fp32", lambda: stable_head_token_logprob(hh, WW, tt))]:
    seen = {}
    def pack(x):
        seen[(x.data_ptr(), x.dtype)] = x.numel() * x.element_size(); return x
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        fn()
    big = sum(v for (p, d), v in seen.items() if v > 4 * N * 4)   # 不计 target / a 这类小张量
    w_bytes = WW.numel() * WW.element_size()
    print(f"  {name}: 保存 {big / 2**20:.1f} MiB (其中 lm_head 权重本身 {w_bytes / 2**20:.1f} MiB 是参数引用, 不额外占显存)")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
