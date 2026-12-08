"""2단계 모델 단위 확인 (데이터 파일 없이, CPU 몇 초).

    cd <UNI 학습 코드>/RQVAE        # uniqueness-loss-experiment @ 127ae7e
    python <repo>/experiments/c2_fixed_center_v1/tests/test_c2fixed_rqvae.py

확인하는 것
  1. 학습 파라미터 = encoder · decoder · quantizer_3 뿐. Q1 · Q2 없음. C2 중심은 buffer (optimizer 밖)
  2. 기울기: 복원 손실 -> Encoder(STE) · Decoder, Q3 에는 0 / 코드북 손실 -> Q3 만 / commitment -> Encoder 만
  3. optimizer 한 번 돌린 뒤 C2 중심 불변, Encoder · Decoder · Q3 는 바뀜
  4. 복원 손실 ||x - (중심 + r_hat)||² == ||r - r_hat||²
  5. 고유성 손실: 같은 (c1, c2, c3) 쌍만. c2 가 다르면 c3 가 같아도 0. 쌍이 없으면 0 (NaN 아님)
  6. c3 범위 0..511, 학습 모드와 평가 모드의 c3 가 같음, 같은 입력이면 같은 SID
  7. 손실 계산이 기존 RqVae 와 같은 식 (같은 가중치 · 같은 평균)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import c2fixed_rqvae as C  # noqa: E402

torch.manual_seed(0)
D, K2, K3, B = 768, 128, 512, 64
rng = np.random.default_rng(0)
centers = rng.normal(size=(K2, D)).astype(np.float32)
centers /= np.linalg.norm(centers, axis=1, keepdims=True)
kw = dict(input_dim=D, embed_dim=128, hidden_dims=[512], num_categories=25, c2_codebook_size=K2, c3_codebook_size=K3,
          lambda_rec=1.0, lambda_cb=0.25, lambda_com=0.1, lambda_uniq=0.05, uniqueness_margin=0.5)
m = C.C2FixedRqVae(**kw, c2_centers=centers)
c1 = torch.randint(1, 25, (B,))
c2 = torch.randint(0, K2, (B,))
ids = torch.stack([c1, c2], 1)
x = torch.from_numpy(centers[c2.numpy()]) + 0.3 * torch.randn(B, D)
x = x / x.norm(dim=1, keepdim=True)

# 1
names = sorted({n.split(".")[0] for n, _ in m.named_parameters()})
assert names == ["decoder", "encoder", "quantizer_3"], names
assert "c2_centers" in dict(m.named_buffers()) and "c2_centers" not in dict(m.named_parameters())
assert not any(n.startswith(("quantizer_1", "quantizer_2")) for n in m.state_dict())
print("1. 학습 파라미터 = encoder · decoder · quantizer_3, C2 중심은 buffer, Q1 · Q2 없음")


# 2
def grads(loss_name):
    m.zero_grad(set_to_none=True)
    m.train()
    out = m.get_semantic_ids(x, ids)
    r_hat = m.decode(out.q3)
    if loss_name == "rec":
        loss = m.reconstruction_loss_fn(out.center + r_hat, x).mean()
    elif loss_name == "cb":
        loss = out.codebook_loss.mean()
    else:
        loss = out.commitment_loss.mean()
    loss.backward()
    g = lambda mod: sum(float(p.grad.abs().sum()) if p.grad is not None else 0.0 for p in mod.parameters())
    return g(m.encoder), g(m.decoder), g(m.quantizer_3)


e, d, q = grads("rec")
assert e > 0 and d > 0 and q == 0, (e, d, q)
e, d, q = grads("cb")
assert e == 0 and d == 0 and q > 0, (e, d, q)
e, d, q = grads("com")
assert e > 0 and d == 0 and q == 0, (e, d, q)
print("2. 기울기: 복원 -> Encoder(STE) · Decoder (Q3 0) / 코드북 -> Q3 만 / commitment -> Encoder 만")

# 3
opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.0)
before = {k: v.detach().clone() for k, v in m.state_dict().items()}
m.train()
m.zero_grad()
m(x, ids).loss.backward()
opt.step()
after = m.state_dict()
assert torch.equal(before["c2_centers"], after["c2_centers"])
assert torch.equal(after["c2_centers"], torch.from_numpy(centers))
for k in ["encoder.mlp.0.weight", "decoder.mlp.0.weight", "quantizer_3.embedding.weight"]:
    assert not torch.equal(before[k], after[k]), k
assert len([p for g in opt.param_groups for p in g["params"]]) == len(list(m.parameters()))
print("3. 한 번 학습한 뒤: C2 중심 그대로 (입력 배열과 비트까지 같음), Encoder · Decoder · Q3 는 바뀜")

# 4
m.eval()
with torch.no_grad():
    out = m.get_semantic_ids(x, ids)
    r = x - out.center
    r_hat = m.decode(out.q3)
    a = m.reconstruction_loss_fn(out.center + r_hat, x)
    b = ((r - r_hat) ** 2).sum(-1)
assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), (a - b).abs().max()
print(f"4. 복원 손실 두 식이 같음 (최대 차이 {float((a - b).abs().max()):.2e})")

# 5
U = m.uniqueness_loss_fn
z = torch.randn(4, 128)
z[1] = z[0] + 0.01 * torch.randn(128)   # 0, 1 은 거의 같은 방향
z[2] = z[0] + 0.01 * torch.randn(128)
same = torch.tensor([[3, 10, 7], [3, 10, 7], [3, 11, 7], [5, 40, 1]])
v = float(U(z, same))
assert v > 0.4, v                        # (0, 1) 쌍만 벌점
diff_c2 = torch.tensor([[3, 10, 7], [3, 12, 7], [3, 11, 7], [5, 40, 1]])
assert float(U(z, diff_c2)) == 0.0       # c3 가 같아도 c2 가 다르면 벌점 없음
none = U(z, torch.tensor([[1, 1, 1], [1, 1, 2], [1, 2, 1], [2, 3, 1]]))
assert float(none) == 0.0 and not torch.isnan(none)
print(f"5. 고유성: 같은 (c1, c2, c3) 쌍만 벌점 ({v:.3f}), c2 다르면 0, 쌍 없으면 0 (NaN 아님)")

# 6
m.eval()
with torch.no_grad():
    s_eval = m.get_semantic_ids(x, ids).sem_ids
    s_eval2 = m.get_semantic_ids(x, ids).sem_ids
m.train()
with torch.no_grad():
    s_train = m.get_semantic_ids(x, ids).sem_ids
assert torch.equal(s_eval, s_train) and torch.equal(s_eval, s_eval2)
assert int(s_eval[:, 2].min()) >= 0 and int(s_eval[:, 2].max()) < K3
assert torch.equal(s_eval[:, 0], c1) and torch.equal(s_eval[:, 1], c2)
print("6. c3 범위 0..511, 학습 · 평가 모드 c3 같음, 같은 입력 → 같은 SID, c1 · c2 는 입력 그대로")

# 7
m.train()
out = m(x, ids)
o = m.get_semantic_ids(x, ids)
rec = m.reconstruction_loss_fn(o.center + m.decode(o.q3), x)
uq = m.uniqueness_loss_fn(o.z, o.sem_ids)
manual = (1.0 * rec + 0.25 * o.codebook_loss + 0.1 * o.commitment_loss + 0.05 * uq).mean()
assert torch.allclose(out.loss, manual, rtol=1e-5), (out.loss, manual)
print("7. 총 손실 = mean(1.0 rec + 0.25 cb + 0.1 com + 0.05 uniq) (기존 RqVae 와 같은 식)")
print("ALL_C2FIXED_MODEL_TESTS_PASSED")
