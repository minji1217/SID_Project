"""C2 고정 RQ-VAE + 바꾼 uniq 손실 (탐색 실험). 기존 c2_fixed_center_v1 코드는 고치지 않고 가져다 쓴다.

바꾸는 것 (UNIQ_CONFIG 로 켜고 끈다. train_c2uniq.py 가 학습 전에 채운다)

1. uniq 손실 방식 (mode)
   - "cos"        : 기존 그대로. 배치 안 충돌 쌍(같은 c1, c2, c3)의 cos(z_a, z_b) 가 margin 보다 크면 max(0, cos − margin).
   - "code"       : 코드 기준 + 충돌표 (기본). 배치는 기존과 같은 무작위 배치.
                    약 1 epoch 마다 (Train 기사 수만큼 학습하면) Train 전체를 Encoder 에 한 번 통과시켜 충돌표를 만든다.
                      · 같은 (c1, c2, c3) 를 받은 기사가 2개 이상이면 충돌 묶음
                      · 묶음마다 자기 코드에 가장 가까운 기사 하나는 대표로 남기고, 나머지는 "벌점 대상"
                    학습 중 배치에 벌점 대상 기사 b 가 들어오면 (짝이 같은 배치에 없어도) b 혼자 벌점을 받는다.
                      d_own = ||z_b − 지금 코드||²,  d_2nd = ||z_b − 두 번째로 가까운 코드||²
                      벌점  = max(0, d_2nd − (1 − m) · d_own) / d_2nd     (d_2nd 는 크기 맞춤용, 기울기 없음)
                    → b 가 두 번째 코드 쪽으로 넘어가 다른 코드를 받을 때까지 벌점이 남는다.
                      이미 다른 코드로 옮겨 간 기사는 표를 다시 만들기 전이라도 벌점을 멈춘다.
                    벌점 범위는 0 ~ 1 정도라 가중치(lambda)를 기존과 같은 눈금으로 쓸 수 있다.
                    기본은 코드북에 기울기를 주지 않는다 (cb_grad=False: Encoder 만 움직임, 기존 uniq 와 같은 대상).
                    충돌표가 없는 곳(Validation)에서는 아래 code_batch 식으로 값만 기록한다.
   - "code_batch" : 같은 벌점식을 배치 안 충돌 묶음에만 적용 (비교용).
   - "free"       : 빈 칸으로 보내기 (기본). "code" 를 돌려 보니 벌점 대상들이 같은 '두 번째 코드'로 한꺼번에 몰려
                    C3 사용이 512 → 37 로 무너지고 충돌이 늘었다. 그래서 목적지를 표에서 하나씩 정해 준다.
                      · 충돌표를 만들 때, 벌점 대상마다 같은 (c1, c2) 안에서 아무도 쓰지 않는 C3 코드 가운데
                        가장 가까운 것을 목적지로 정하고, 정한 칸은 "사용 중"으로 표시한다 (자기 코드에서 먼 기사부터).
                      · 벌점 = max(0, d_목적지 − (1 − m) · d_own), 배치 안 벌점 대상만 더해 배치 크기로 나눈다
                        (나눗셈 없는 거리² 차이라 기울기가 폭주하지 않는다).
                      · 천천히 켜기: start_epoch 전에는 0, 그 뒤 ramp_epochs 동안 0 → 1 로 늘린다
                        (기본 1 · 20: 처음부터 약하게 켠다. 늦게 켜면 SID 에 쓰는 best_rec checkpoint 가
                        uniq 를 켜기 전 에폭에서 뽑힐 수 있다. 표는 에폭마다 만들어 기록은 처음부터 남긴다).
2. 배치 뽑기 (groups_per_batch, 기본 0 = 기존 무작위 배치). G > 0 이면 C2 묶음 단위로 모아 뽑는다 (비교용).

모델 파라미터는 기존과 똑같다 (Encoder · Decoder · Q3). 충돌표는 checkpoint 에 저장하지 않는다.
그래서 checkpoint 를 기존 SID 생성 코드(gen_sid_c2fixed.py · run_c2fixed_sid.sh)로 그대로 읽을 수 있다.
model_config 의 "model" 은 "c2_fixed_center_v1" 로 두고, 바꾼 설정은 "uniq_variant" 에 적는다.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Sampler, SequentialSampler

import c2fixed_rqvae as C
from modules.rqvae import RqVaeComputedLosses

UNIQ_CONFIG: dict = {"mode": "cos", "lambda_uniq": None, "margin": None, "cb_grad": False,
                     "groups_per_batch": 0, "seed": 42, "start_epoch": 1, "ramp_epochs": 20}


_TRAIN_DATASET: list = []  # C2UniqArticleDataset(split="train") 이 만들어지면 여기에 등록된다
TABLE_LOG: list = []       # 충돌표를 만들 때마다 한 줄 (c2fixed_check.json 에 남긴다)


def _own_second(z: Tensor, own: Tensor, codebook: Tensor, cb_grad: bool = False) -> tuple[Tensor, Tensor]:
    """z 에서 지금 코드(own)까지, 두 번째로 가까운 코드까지 거리²."""
    cb = codebook if cb_grad else codebook.detach()
    zf, cbf = z.float(), cb.float()
    d = (zf.pow(2).sum(1, keepdim=True) + cbf.pow(2).sum(1)[None, :] - 2 * zf @ cbf.T).clamp_min(0)  # [B, K]
    own = own.long()
    d_own = d.gather(1, own[:, None]).squeeze(1)
    d_mask = d.detach().clone()
    d_mask.scatter_(1, own[:, None], float("inf"))
    second = d_mask.argmin(1)
    d_2nd = d.gather(1, second[:, None]).squeeze(1)
    return d_own, d_2nd


def _penalty(d_own: Tensor, d_2nd: Tensor, pen: Tensor, m: float) -> tuple[Tensor, int]:
    k = int(pen.sum())
    if k == 0:
        return d_own.new_zeros(()), 0
    loss = (d_2nd[pen] - (1.0 - m) * d_own[pen]).clamp_min(0) / d_2nd[pen].detach().clamp_min(1e-8)
    return loss.mean(), k


def keeper_mask(keys: np.ndarray, d_own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """묶음(같은 key)마다 d_own 이 가장 작은 기사(동점이면 앞 번호)를 대표로. 반환: (대표 여부, 묶음 크기)."""
    n = len(keys)
    order = np.lexsort((np.arange(n), d_own, keys))
    k_sorted = keys[order]
    first = np.ones(n, dtype=bool)
    first[1:] = k_sorted[1:] != k_sorted[:-1]
    keeper = np.zeros(n, dtype=bool)
    keeper[order[first]] = True
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    return keeper, cnt[inv]


def code_uniqueness_loss(z: Tensor, sem_ids: Tensor, codebook: Tensor, m: float, cb_grad: bool = False) -> tuple[Tensor, int]:
    """배치 안 충돌 묶음만 보는 코드 기준 uniq 손실 (code_batch). 반환: (손실, 벌점 받은 기사 수)."""
    d_own, d_2nd = _own_second(z, sem_ids[:, 2], codebook, cb_grad)
    key = sem_ids.long()
    _, inv, cnt = torch.unique(key, dim=0, return_inverse=True, return_counts=True)
    # 묶음마다 자기 코드에 가장 가까운 기사 하나는 남긴다 (동점이면 앞 번호)
    score = d_own.detach() + torch.arange(len(z), device=z.device, dtype=d_own.dtype) * 1e-12
    gmin = torch.full((int(inv.max()) + 1,), float("inf"), device=z.device, dtype=score.dtype)
    gmin = gmin.scatter_reduce(0, inv, score, reduce="amin", include_self=True)
    keeper = score == gmin[inv]
    pen = (cnt[inv] > 1) & ~keeper
    return _penalty(d_own, d_2nd, pen, m)


def free_targets(Z: Tensor, codebook: Tensor, group: np.ndarray, c3: np.ndarray, d_own: np.ndarray,
                 pen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """벌점 대상마다 같은 (c1, c2) 묶음에서 비어 있는 가장 가까운 C3 코드를 목적지로 정한다.
    자기 코드에서 먼 기사부터 고르고, 고른 칸은 바로 "사용 중"으로 표시해 두 기사가 같은 목적지를 받지 않게 한다.
    반환: (목적지 [N], -1 = 없음), (목적지 거리² / 지금 거리²) [대상 수]."""
    K = int(codebook.shape[0])
    target = np.full(len(c3), -1, dtype=np.int64)
    idx = np.flatnonzero(pen)
    if len(idx) == 0:
        return target, np.zeros(0)
    zi = Z[idx].float()
    cbf = codebook.float()
    D = (zi.pow(2).sum(1, keepdim=True) + cbf.pow(2).sum(1)[None, :] - 2 * zi @ cbf.T).clamp_min(0).numpy()
    used: dict = {}
    for g, c in zip(group, c3):
        used.setdefault(int(g), np.zeros(K, dtype=bool))[int(c)] = True
    ratio = []
    for j in np.argsort(-d_own[idx], kind="stable"):
        i = idx[j]
        m = used[int(group[i])]
        if m.all():
            continue
        row = np.where(m, np.inf, D[j])
        t = int(row.argmin())
        m[t] = True
        target[i] = t
        ratio.append(row[t] / max(d_own[i], 1e-12))
    return target, np.asarray(ratio)


class C2UniqArticleDataset(C.C2FixedArticleDataset):
    """C2FixedArticleDataset 과 같고, Train 에서만 category_id 에 기사 번호를 하나 더 붙인다 ([c1, c2, 번호]).
    모델의 _split_ids 가 번호를 떼어 내고 (c1, c2) 만 기존 코드로 넘긴다."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if getattr(self, "split", None) == "train":
            _TRAIN_DATASET[:] = [self]

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if getattr(self, "split", None) == "train":
            item["category_id"] = torch.tensor([self.c1[idx], self.c2[idx], idx], dtype=torch.long)
        return item


class C2UniqRqVae(C.C2FixedRqVae):
    """C2FixedRqVae 와 같은 파라미터. forward 의 uniq 손실만 UNIQ_CONFIG 에 따라 바꾼다."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        u = UNIQ_CONFIG
        if u.get("lambda_uniq") is not None:
            self.loss_fn.lambda_uniq = float(u["lambda_uniq"])
        self.uniq_mode = u.get("mode", "cos")
        if self.uniq_mode not in ("cos", "code", "code_batch", "free"):
            raise ValueError(f"uniq mode 는 cos · code · code_batch · free: {self.uniq_mode}")
        self.start_epoch = int(u.get("start_epoch", 1))
        self.ramp_epochs = max(1, int(u.get("ramp_epochs", 20)))
        if u.get("margin") is not None:
            if self.uniq_mode == "cos":
                self.uniqueness_loss_fn.margin = float(u["margin"])
            self.code_margin = float(u["margin"])
        else:
            self.code_margin = 0.1
        self.cb_grad = bool(u.get("cb_grad", False))
        self._config["lambda_uniq"] = float(self.loss_fn.lambda_uniq)
        self._config["uniqueness_margin"] = float(self.uniqueness_loss_fn.margin)
        self._config["uniq_variant"] = {"mode": self.uniq_mode, "lambda_uniq": float(self.loss_fn.lambda_uniq),
                                        "margin": self.code_margin if self.uniq_mode != "cos" else float(self.uniqueness_loss_fn.margin),
                                        "cb_grad": self.cb_grad, "groups_per_batch": int(u.get("groups_per_batch", 0))}
        if self.uniq_mode == "free":
            self._config["uniq_variant"].update({"start_epoch": self.start_epoch, "ramp_epochs": self.ramp_epochs})
        self.last_uniq_penalized = 0
        self._batch_idx = None
        self._tbl_pen = None      # [N] bool: 벌점 대상
        self._tbl_c3 = None       # [N] long: 표를 만들 때의 c3
        self._tbl_target = None   # [N] long: free 모드 목적지 c3 (-1 = 없음)
        self._factor = 0.0        # free 모드 세기 (0 ~ 1)
        self._n_refresh = 0
        self._since_refresh = 0   # 표를 만든 뒤 학습한 기사 수
        self.table_log = TABLE_LOG

    def _strength(self, r: int) -> float:
        """표 #r 이 쓰이는 에폭(= r)의 세기."""
        if r < self.start_epoch:
            return 0.0
        return min(1.0, (r - self.start_epoch + 1) / self.ramp_epochs)

    def _split_ids(self, ids: Tensor):
        if ids.ndim == 2 and ids.shape[1] == 3:
            self._batch_idx = ids[:, 2].to(device=self.device, dtype=torch.long)
            ids = ids[:, :2]
        else:
            self._batch_idx = None
        return super()._split_ids(ids)

    @torch.no_grad()
    def refresh_collision_table(self, batch_size: int = 1024) -> None:
        """Train 전체를 지금 Encoder 로 통과시켜 충돌표를 다시 만든다."""
        if not _TRAIN_DATASET:
            raise RuntimeError("Train 데이터셋이 등록되지 않았습니다 (C2UniqArticleDataset 을 써야 함)")
        ds = _TRAIN_DATASET[0]
        was_training = self.training
        self.eval()
        codebook = self.quantizer_3.out_proj(self.quantizer_3.embedding.weight).float()
        c1s, c2s, c3s, downs, zs = [], [], [], [], []
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
        for b in loader:
            ids = b["category_id"]
            out = self.get_semantic_ids(x=b["x"], category_ids=ids[:, :2])
            c3 = out.sem_ids[:, 2].long()
            d_own = (out.z.float() - codebook[c3]).pow(2).sum(1)
            c1s.append(ids[:, 0].cpu()); c2s.append(ids[:, 1].cpu()); c3s.append(c3.cpu()); downs.append(d_own.cpu())
            if self.uniq_mode == "free":
                zs.append(out.z.float().cpu())
        self._batch_idx = None
        c1 = torch.cat(c1s).numpy().astype(np.int64)
        c2 = torch.cat(c2s).numpy().astype(np.int64)
        c3 = torch.cat(c3s).numpy().astype(np.int64)
        d_own = torch.cat(downs).numpy().astype(np.float64)
        K = int(codebook.shape[0])
        keys = (c1 * int(self.c2_codebook_size) + c2) * K + c3
        keeper, size = keeper_mask(keys, d_own)
        pen = (size > 1) & ~keeper
        self._tbl_pen = torch.from_numpy(pen).to(self.device)
        self._tbl_c3 = torch.from_numpy(c3).to(self.device)
        self._since_refresh = 0
        self._n_refresh += 1
        row = {"refresh": len(self.table_log) + 1, "train": int(len(c3)), "in_collision": int((size > 1).sum()),
               "penalized": int(pen.sum()), "one_minus_unique": float(pen.mean()), "c3_used": int(len(np.unique(c3)))}
        extra = ""
        if self.uniq_mode == "free":
            self._factor = self._strength(self._n_refresh)
            target = np.full(len(c3), -1, dtype=np.int64)
            if self._factor > 0 and pen.any():
                Z = torch.cat(zs)
                group = c1 * int(self.c2_codebook_size) + c2
                target, ratio = free_targets(Z, codebook.cpu(), group, c3, d_own, pen)
                row["target_cost_median"] = float(np.median(ratio)) if len(ratio) else None
                extra = f" · 목적지 {int((target >= 0).sum())} (목적지/지금 거리² 중앙 {row['target_cost_median']:.2f})"
            self._tbl_target = torch.from_numpy(target).to(self.device)
            row["strength"] = self._factor
            extra += f" · 세기 {self._factor:.2f}"
        self.table_log.append(row)
        print(f"[C2UNIQ] 충돌표 #{row['refresh']} · Train {row['train']} · 겹친 기사 {row['in_collision']} · "
              f"벌점 대상 {row['penalized']} (1 − 고유 SID 비율 {row['one_minus_unique']:.4f}) · C3 사용 {row['c3_used']}{extra}",
              flush=True)
        self.train(was_training)

    def forward(self, x: Tensor, category_ids: Tensor, gumbel_t: float = 0.001) -> RqVaeComputedLosses:
        if self.uniq_mode == "cos":
            return super().forward(x, category_ids, gumbel_t)
        x = x.to(device=self.device, dtype=self.c2_centers.dtype)
        if self.uniq_mode in ("code", "free") and category_ids.ndim == 2 and category_ids.shape[1] == 3:
            n_train = len(_TRAIN_DATASET[0]) if _TRAIN_DATASET else 0
            if self._tbl_pen is None or (self.training and self._since_refresh >= n_train):
                self.refresh_collision_table()
        out = self.get_semantic_ids(x=x, category_ids=category_ids, gumbel_t=gumbel_t)
        r_hat = self.decode(out.q3)
        x_hat = out.center + r_hat
        reconstruction_loss = self.reconstruction_loss_fn(x_hat=x_hat, x=x)
        idx = self._batch_idx
        codebook = self.quantizer_3.out_proj(self.quantizer_3.embedding.weight)
        if self.uniq_mode == "free" and idx is not None:
            cb = codebook if self.cb_grad else codebook.detach()
            c3_now = out.sem_ids[:, 2].long()
            t = self._tbl_target[idx]
            pen = self._tbl_pen[idx] & (c3_now == self._tbl_c3[idx]) & (t >= 0)
            k = int(pen.sum())
            if k == 0 or self._factor <= 0:
                uniqueness_loss = out.z.new_zeros(())
            else:
                zf = out.z.float()
                d_own = (zf - cb.float()[c3_now]).pow(2).sum(1)
                d_t = (zf - cb.float()[t.clamp_min(0)]).pow(2).sum(1)
                hinge = (d_t - (1.0 - self.code_margin) * d_own).clamp_min(0)
                uniqueness_loss = self._factor * hinge[pen].sum() / max(1, int(x.shape[0]))
            if self.training:
                self._since_refresh += int(x.shape[0])
        elif self.uniq_mode == "code" and idx is not None:
            d_own, d_2nd = _own_second(out.z, out.sem_ids[:, 2], codebook, self.cb_grad)
            pen = self._tbl_pen[idx] & (out.sem_ids[:, 2].long() == self._tbl_c3[idx])
            uniqueness_loss, k = _penalty(d_own, d_2nd, pen, self.code_margin)
            if self.training:
                self._since_refresh += int(x.shape[0])
        else:
            uniqueness_loss, k = code_uniqueness_loss(out.z, out.sem_ids, codebook, self.code_margin, self.cb_grad)
        self.last_uniq_penalized = k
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


class C2GroupBatchSampler(Sampler):
    """C2 묶음 단위 배치. 한 epoch 에 모든 기사가 정확히 한 번 나온다."""

    def __init__(self, c2: np.ndarray, batch_size: int, groups_per_batch: int, seed: int = 42):
        self.c2 = np.asarray(c2)
        self.batch_size = int(batch_size)
        self.groups_per_batch = int(groups_per_batch)
        self.chunk = max(1, self.batch_size // self.groups_per_batch)
        self.seed = int(seed)
        self.epoch = 0
        self.drop_last = False
        self.sampler = SequentialSampler(range(len(self.c2)))  # accelerate 가 찾는 속성 (쓰지 않음)
        self._groups = [np.flatnonzero(self.c2 == g) for g in np.unique(self.c2)]

    def _batches(self, epoch: int):
        rng = np.random.default_rng(self.seed + epoch)
        chunks = []
        for idx in self._groups:
            idx = rng.permutation(idx)
            chunks += [idx[i:i + self.chunk] for i in range(0, len(idx), self.chunk)]
        order = rng.permutation(len(chunks))
        batches, cur = [], []
        for ci in order:
            cur.extend(chunks[ci].tolist())
            if len(cur) >= self.batch_size:
                batches.append(cur[:self.batch_size])
                cur = cur[self.batch_size:]
        if cur:
            batches.append(cur)
        return batches

    def __iter__(self):
        b = self._batches(self.epoch)
        self.epoch += 1
        return iter(b)

    def __len__(self):
        return len(self._batches(self.epoch))


def make_dataloader_factory(orig_dataloader):
    """train_rqvae 의 DataLoader 자리에 끼운다. Train 학습용(shuffle=True) loader 만 묶음 배치로 바꾼다."""

    def factory(dataset, *args, **kwargs):
        g = int(UNIQ_CONFIG.get("groups_per_batch", 0))
        if g > 0 and kwargs.get("shuffle") and isinstance(dataset, C.C2FixedArticleDataset) and getattr(dataset, "split", "train") == "train":
            bs = kwargs.pop("batch_size")
            kwargs.pop("shuffle", None)
            kwargs.pop("drop_last", None)
            sampler = C2GroupBatchSampler(dataset.c2, bs, g, seed=int(UNIQ_CONFIG.get("seed", 42)))
            UNIQ_CONFIG["batch_sampler_info"] = {"batch_size": bs, "groups_per_batch": g, "chunk": sampler.chunk,
                                                 "batches_per_epoch": len(sampler)}
            print(f"[C2UNIQ] 묶음 배치: batch {bs} · 묶음 {g}개 × {sampler.chunk}개 조각 · epoch 당 배치 {len(sampler)}", flush=True)
            return orig_dataloader(dataset, batch_sampler=sampler, **kwargs)
        return orig_dataloader(dataset, *args, **kwargs)

    return factory
