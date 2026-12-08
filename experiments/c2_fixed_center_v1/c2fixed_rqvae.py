"""C2 고정 RQ-VAE (2단계): C2 번호 · 중심은 전처리로 고정, C3만 학습.

    x      = e5(기사)                       [B, 768]  고정
    center = C2 중심[c2]                    [B, 768]  고정 (buffer, optimizer 밖)
    r      = x - center                     [B, 768]
    z      = Encoder(r)                     [B, 128]
    c3     = argmin_j ||z - Q3[j]||²        (기존 Quantize, STE 그대로)
    r_hat  = Decoder(STE 출력)              [B, 768]
    x_hat  = center + r_hat
    SID    = (c1, c2, c3) (+ c4 는 학습 후 순번)

UNI 학습 코드(uniqueness-loss-experiment @ 127ae7e, RQVAE/)의 모듈을 고치지 않고 가져다 쓴다.
  - Encoder / Decoder : modules.encoder.MLP (bias 없음, ReLU, dropout 0)
  - Q3                : modules.quantize.Quantize (argmin 은 detach, STE: z + (q - z).detach(), eval 에서는 실제 q)
  - 손실              : modules.loss 의 ReconstructionLoss(차이 제곱 합) · QuantizeLoss · UniquenessLoss · RqVaeLoss
Q1 · Q2 코드북과 그 손실은 없다. 학습되는 것은 Encoder · Decoder · Q3 뿐이다.

학습 루프(train_rqvae.train)는 그대로 쓰고 아래 세 가지만 바꿔 끼운다 (train_c2fixed.py 에서).
  1. RqVae                  -> C2FixedRqVae
  2. NewsArticleDataset     -> C2FixedArticleDataset   (category_id 자리에 (c1, c2) 두 값을 담아 보낸다)
  3. initialize_c2_codebook -> initialize_c3_codebook  (Train 기사 z = Encoder(e5 - 중심) 전체에 KMeans(512))

기울기 (기존 STE 와 같음)
  - 복원 손실 -> Decoder, (STE 로) Encoder. Q3 에는 복원 손실 기울기가 가지 않는다.
  - 코드북 손실 ||sg(z) - q3||² -> Q3,  commitment ||z - sg(q3)||² -> Encoder
  - 고유성 손실 -> Encoder (같은 (c1, c2, c3) 기사 쌍의 z 코사인)
"""
from __future__ import annotations

import hashlib
from typing import List, NamedTuple, Optional

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from data.news import NewsArticleDataset
from modules.encoder import MLP
from modules.loss import ReconstructionLoss, RqVaeLoss, UniquenessLoss
from modules.quantize import Quantize, QuantizeForwardMode
from modules.rqvae import RqVaeComputedLosses

# train_c2fixed.py 가 학습 시작 전에 채운다.
C2_CONFIG: dict = {}


def array_sha256(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


class C2FixedOutput(NamedTuple):
    z: Tensor            # Encoder 출력 (양자화 전)
    q3: Tensor           # 학습 중: STE 출력 / 평가 중: 실제 Q3 벡터
    sem_ids: Tensor      # [B, 3] = (c1, c2, c3)
    center: Tensor       # [B, 768]
    codebook_loss: Tensor
    commitment_loss: Tensor


class C2FixedRqVae(nn.Module):
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        hidden_dims: List[int],
        num_categories: int,
        c2_codebook_size: int = 128,
        c3_codebook_size: int = 512,
        codebook_normalize: bool = False,
        codebook_sim_vq: bool = False,
        codebook_mode: QuantizeForwardMode = QuantizeForwardMode.STE,
        lambda_rec: float = 1.0,
        lambda_cb: float = 1.0,
        lambda_com: float = 0.25,
        lambda_uniq: float = 0.1,
        uniqueness_margin: float = 0.5,
        c2_centers: Optional[np.ndarray] = None,
        c2_info: Optional[dict] = None,
    ) -> None:
        super().__init__()
        if c2_centers is None:
            c2_centers = C2_CONFIG["centers"]
            c2_info = C2_CONFIG.get("info", {})
        c2_centers = np.asarray(c2_centers, dtype=np.float32)
        if c2_centers.shape != (c2_codebook_size, input_dim):
            raise ValueError(f"C2 중심 모양 {c2_centers.shape} != ({c2_codebook_size}, {input_dim})")

        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.hidden_dims = hidden_dims
        self.num_categories = num_categories
        self.c2_codebook_size = c2_codebook_size
        self.c3_codebook_size = c3_codebook_size

        self._config = {
            "model": "c2_fixed_center_v1",
            "input_dim": input_dim,
            "embed_dim": embed_dim,
            "hidden_dims": hidden_dims,
            "num_categories": num_categories,
            "c2_codebook_size": c2_codebook_size,
            "c3_codebook_size": c3_codebook_size,
            "codebook_normalize": codebook_normalize,
            "codebook_sim_vq": codebook_sim_vq,
            "codebook_mode": codebook_mode,
            "lambda_rec": lambda_rec,
            "lambda_cb": lambda_cb,
            "lambda_com": lambda_com,
            "lambda_uniq": lambda_uniq,
            "uniqueness_margin": uniqueness_margin,
            "c2_centers_sha256": array_sha256(c2_centers),
            **(c2_info or {}),
        }

        # C2 중심: 학습하지 않는 buffer (state_dict 에는 들어가서 SID 생성 때 같은 값을 쓴다)
        self.register_buffer("c2_centers", torch.from_numpy(c2_centers.copy()))

        self.encoder = MLP(input_dim=input_dim, hidden_dims=hidden_dims, out_dim=embed_dim,
                           normalize=codebook_normalize)
        self.decoder = MLP(input_dim=embed_dim, hidden_dims=hidden_dims[-1::-1], out_dim=input_dim,
                           normalize=False)
        self.quantizer_3 = Quantize(embed_dim=embed_dim, n_embed=c3_codebook_size,
                                    codebook_normalize=codebook_normalize, sim_vq=codebook_sim_vq,
                                    forward_mode=codebook_mode)

        self.reconstruction_loss_fn = ReconstructionLoss()
        self.uniqueness_loss_fn = UniquenessLoss(margin=uniqueness_margin)
        self.loss_fn = RqVaeLoss(lambda_rec=lambda_rec, lambda_cb=lambda_cb, lambda_com=lambda_com,
                                 lambda_uniq=lambda_uniq)

    # -------------------------------------------------------------- 기본
    @property
    def config(self) -> dict:
        return self._config

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x)

    def decode(self, x: Tensor) -> Tensor:
        return self.decoder(x)

    @torch.no_grad()
    def set_c3_codebook(self, centroids: Tensor) -> None:
        self.quantizer_3.set_codebook(centroids)

    def _split_ids(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        ids = ids.to(device=self.device, dtype=torch.long)
        if ids.ndim != 2 or ids.shape[1] != 2:
            raise ValueError(f"category_ids 자리에는 (c1, c2) [B, 2] 가 와야 합니다. 받은 모양 {tuple(ids.shape)}")
        c1, c2 = ids[:, 0], ids[:, 1]
        if (c1 < 0).any() or (c1 >= self.num_categories).any():
            raise ValueError("c1 범위 밖")
        if (c2 < 0).any() or (c2 >= self.c2_codebook_size).any():
            raise ValueError("c2 범위 밖")
        return c1, c2

    def residual(self, x: Tensor, c2: Tensor) -> tuple[Tensor, Tensor]:
        x = x.to(device=self.device, dtype=self.c2_centers.dtype)
        center = self.c2_centers[c2]
        return x - center, center

    def encode_residual(self, x: Tensor, category_ids: Tensor) -> Tensor:
        """z = Encoder(e5 - C2 중심). C3 KMeans 초기화에 쓴다."""
        _, c2 = self._split_ids(category_ids)
        r, _ = self.residual(x, c2)
        return self.encode(r)

    # -------------------------------------------------------------- SID
    def get_semantic_ids(self, x: Tensor, category_ids: Tensor, gumbel_t: float = 0.001) -> C2FixedOutput:
        c1, c2 = self._split_ids(category_ids)
        r, center = self.residual(x, c2)
        z = self.encode(r)
        q3_out = self.quantizer_3(x=z, temperature=gumbel_t)
        sem_ids = torch.stack([c1, c2, q3_out.ids], dim=-1)
        return C2FixedOutput(z=z, q3=q3_out.embeddings, sem_ids=sem_ids, center=center,
                             codebook_loss=q3_out.codebook_loss, commitment_loss=q3_out.commitment_loss)

    def reconstruct(self, x: Tensor, category_ids: Tensor) -> tuple[Tensor, Tensor]:
        """평가용: (x_hat = 중심 + r_hat, c3)."""
        out = self.get_semantic_ids(x, category_ids)
        return out.center + self.decode(out.q3), out.sem_ids[:, 2]

    # -------------------------------------------------------------- 학습
    def forward(self, x: Tensor, category_ids: Tensor, gumbel_t: float = 0.001) -> RqVaeComputedLosses:
        x = x.to(device=self.device, dtype=self.c2_centers.dtype)
        out = self.get_semantic_ids(x=x, category_ids=category_ids, gumbel_t=gumbel_t)
        r_hat = self.decode(out.q3)
        x_hat = out.center + r_hat
        reconstruction_loss = self.reconstruction_loss_fn(x_hat=x_hat, x=x)
        uniqueness_loss = self.uniqueness_loss_fn(z0=out.z, sem_ids=out.sem_ids)
        total = self.loss_fn(reconstruction_loss=reconstruction_loss, codebook_loss=out.codebook_loss,
                             commitment_loss=out.commitment_loss, uniqueness_loss=uniqueness_loss)
        rqvae_loss = self.loss_fn.lambda_cb * out.codebook_loss + self.loss_fn.lambda_com * out.commitment_loss
        with torch.no_grad():
            embs_norm = out.q3.norm(p=2, dim=1)
            n = out.sem_ids.shape[0]
            p_unique = (torch.unique(out.sem_ids, dim=0).shape[0] / n) if n else 0.0
            p_unique_ids = torch.tensor(p_unique, device=self.device, dtype=torch.float32)
        return RqVaeComputedLosses(
            loss=total.mean(),
            reconstruction_loss=reconstruction_loss.mean(),
            codebook_loss=out.codebook_loss.mean(),
            commitment_loss=out.commitment_loss.mean(),
            uniqueness_loss=uniqueness_loss,
            rqvae_loss=rqvae_loss.mean(),
            embs_norm=embs_norm,
            p_unique_ids=p_unique_ids,
        )


# ------------------------------------------------------------------ 데이터
class C2FixedArticleDataset(NewsArticleDataset):
    """기존 NewsArticleDataset 그대로 + 기사별 C2 를 붙인다.

    category_id 자리에 torch.tensor([c1, c2]) 를 담는다 (배치에서는 [B, 2]).
    train      : <C2 변형>/article_c2.parquet       (1단계, Train 기사)
    validation : <C2 변형>/new_article_c2.parquet   (1b단계, Validation-only 기사)
    """

    def __init__(self, data_dir: str, split: str = "train"):
        super().__init__(data_dir=data_dir, split=split)
        path = C2_CONFIG["train_c2"] if split == "train" else C2_CONFIG["validation_c2"]
        m = pd.read_parquet(path, columns=["article_id", "model_category_id", "c2"])
        if m["article_id"].duplicated().any():
            raise ValueError(f"{path}: article_id 중복")
        am = self.article_master
        merged = am[["article_id", "model_category_id"]].merge(
            m.rename(columns={"model_category_id": "_c1_check"}), on="article_id", how="left", validate="1:1")
        if merged["c2"].isna().any():
            raise ValueError(f"{split}: C2 가 없는 기사 {int(merged['c2'].isna().sum())}개 ({path})")
        if (merged["_c1_check"].astype(int) != merged["model_category_id"].astype(int)).any():
            raise ValueError(f"{split}: C2 파일과 article_master 의 카테고리가 다릅니다")
        if len(m) != len(am):
            raise ValueError(f"{split}: C2 파일 {len(m)}행 != article_master {len(am)}행")
        self.c2 = merged["c2"].astype(np.int64).to_numpy()
        self.c1 = am["model_category_id"].astype(np.int64).to_numpy()
        C2_CONFIG.setdefault("dataset_rows", {})[split] = len(am)

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        item["category_id"] = torch.tensor([self.c1[idx], self.c2[idx]], dtype=torch.long)
        return item


# ------------------------------------------------------------------ C3 초기화
@torch.no_grad()
def initialize_c3_codebook(model, train_dataset, device, c2_codebook_size=None, encode_batch_size=512,
                           kmeans_n_init=10, seed=42):
    """train_rqvae.initialize_c2_codebook 자리에 들어간다 (같은 시점: optimizer 만들기 전, 학습 전 Encoder).

    기존 C2 초기화와 같은 KMeans 설정(k-means++, n_init, random_state=seed)을 쓰고,
    대상만 '사건 평균' 대신 'Train 기사별 z = Encoder(e5 - C2 중심)' 전체로 바꾼다. Validation 은 쓰지 않는다.
    """
    from sklearn.cluster import KMeans

    print("\n" + "=" * 70)
    print("Q3 CODEBOOK INITIALIZATION (C2 fixed center)")
    print("=" * 70)
    loader = DataLoader(train_dataset, batch_size=encode_batch_size, shuffle=False, drop_last=False)
    was_training = model.training
    model.eval()
    zs = []
    for batch in loader:
        zs.append(model.encode_residual(batch["x"].to(device), batch["category_id"].to(device)).float().cpu())
    if was_training:
        model.train()
    z_all = torch.cat(zs, dim=0)
    k = model.c3_codebook_size
    if z_all.shape[0] < k:
        raise ValueError(f"Train 기사 {z_all.shape[0]} < C3 크기 {k}")
    print(f"[C2FIXED] Q3 K-means 입력 = Train 기사 z = Encoder(e5 - C2 중심) · 기사 {z_all.shape[0]:,} · "
          f"차원 {z_all.shape[1]} · k {k} · n_init {kmeans_n_init} · seed {seed}", flush=True)
    km = KMeans(n_clusters=k, init="k-means++", n_init=kmeans_n_init, random_state=seed).fit(z_all.numpy())
    centroids = torch.from_numpy(km.cluster_centers_).float()
    model.set_c3_codebook(centroids.to(device))
    used = int(np.unique(km.labels_).shape[0])
    C2_CONFIG["c3_init"] = {"articles": int(z_all.shape[0]), "k": k, "n_init": kmeans_n_init, "seed": seed,
                            "kmeans_inertia": float(km.inertia_), "used_clusters": used,
                            "encoder_sha256": hashlib.sha256(
                                b"".join(p.detach().cpu().numpy().tobytes() for p in model.encoder.parameters())
                            ).hexdigest()}
    if C2_CONFIG.get("save_dir"):
        # 학습 직전 상태(초기 Encoder · Decoder · Q3)를 남긴다
        torch.save({"model": {k_: v.detach().cpu() for k_, v in model.state_dict().items()},
                    "model_config": model.config, "c3_init": C2_CONFIG["c3_init"]},
                   f"{C2_CONFIG['save_dir']}/init_state.pt")
    print(f"[C2FIXED] Q3 초기화 완료 · 사용된 묶음 {used}/{k} · inertia {km.inertia_:.4f}", flush=True)
    print("=" * 70 + "\n")
    return None, z_all, centroids
