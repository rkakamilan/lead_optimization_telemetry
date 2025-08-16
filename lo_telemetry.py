
"""
lo_telemetry.py
----------------
Reproduction of "LO telemetry" metrics (Maynard & Roberts, J. Med. Chem. 2016)
- Standard risk transform r_x (Eq.1)
- Total risk R (Eq.2/3)
- Moving average trend
- Lead-compound staircase (best-to-date minima in R)
- Design entropy S_N from fingerprints (Eq.4; implemented with RDKit Morgan bits)
- Efficiency metrics: eta (Eq.5), compound effort w = N/ΔR, tractability z_R = mu_R/sigma_R
- Normal-approx. boundary for sample size to reach threshold RT

Author: ChatGPT (Python/RDKit implementation)
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any
import numpy as np
import pandas as pd
import math

# Optional RDKit
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, DataStructs
    RDKit_AVAILABLE = True
except Exception:
    RDKit_AVAILABLE = False


def mad_sigma(x: np.ndarray, min_sigma: float = 0.3) -> float:
    """
    σ = 1.48 * MAD（log単位の2倍程度の測定ばらつきを最小値として付与）
    Parameters
    ----------
    x : array-like
        連続値（NaN可）
    min_sigma : float
        極端に分散が小さい場合の下限（~0.3 log単位 ≒ 2倍精度）
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return max(min_sigma, 1e-6)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    sigma = 1.48 * mad
    if sigma <= 0 or np.isnan(sigma):
        sigma = min_sigma
    return float(sigma)


@dataclass
class VariableSpec:
    name: str
    threshold: float
    direction: int  # +1: 大きいほど良い, -1: 小さいほど良い
    vtype: str = "continuous"  # 'continuous' | 'binary'
    weight: float = 1.0
    assay_limit: Optional[float] = None  # 片側打切りのカットオフ（例: pEC50 < 4.3）
    log_transform: bool = False  # 必要ならTrue（データにlogが未適用のとき）


@dataclass
class TelemetryResult:
    risks_per_var: pd.DataFrame     # 各変数の r_x
    total_risk: pd.Series           # R
    moving_avg: pd.Series           # 移動平均
    staircase: pd.Series            # 最良到達 R（段）
    staircase_hits: pd.Series       # True/False（段が更新された地点）
    design_entropy: Optional[pd.Series]  # S_N（RDKit必須）
    sigmas: Dict[str, float]        # 各変数の σ
    metrics: Dict[str, float]       # η, w, zR, R_median, R_final
    boundary_fn: Any                # f(RT)->推定サンプルサイズ（正規近似）


class LOTelemetry:
    def __init__(self, specs: List[VariableSpec], window: int = 100, use_weighted: bool = False):
        self.specs = specs
        self.window = int(window)
        self.use_weighted = use_weighted

    @staticmethod
    def _standard_risk(x: float, spec: VariableSpec, sigma: float) -> float:
        """
        Eq.(1): r_x = h(x_T - x) * |x_T - x| / σ  （方向性を考慮）
        - direction=+1: 「x >= x_T」で r=0
        - direction=-1: 「x <= x_T」で r=0
        バイナリ（pass/fail）は r ∈ {0,1} を採用
        """
        if spec.vtype == "binary":
            # 1: pass, 0: fail と解釈
            if x is None or (isinstance(x, float) and math.isnan(x)):
                return 1.0  # 未測定はとりあえず fail 相当
            return 0.0 if bool(x) else 1.0

        # continuous
        if x is None or (isinstance(x, float) and math.isnan(x)):
            # NaNは後で中央値代入が望ましいが、ここでは閾値側にいると仮定して0にしない
            # 過度な楽観を避け、閾値から1σ離れた仮値を与える
            return 1.0

        # 片側打切り: 測定下限/上限のみ分かるとき
        if spec.assay_limit is not None:
            # 例: pEC50 < 4.3 と報告された場合、direction=+1なら「悪化側」に補正
            # ここでは、x を打切り境界に置く（論文では閾値の扱いに注意）
            pass

        # 判定
        if spec.direction == +1:
            if x >= spec.threshold:
                return 0.0
            return abs(spec.threshold - x) / max(sigma, 1e-9)
        elif spec.direction == -1:
            if x <= spec.threshold:
                return 0.0
            return abs(x - spec.threshold) / max(sigma, 1e-9)
        else:
            raise ValueError("direction must be +1 or -1")

    def _prepare_sigmas(self, df: pd.DataFrame) -> Dict[str, float]:
        sigmas = {}
        for sp in self.specs:
            if sp.vtype == "binary":
                sigmas[sp.name] = 1.0
                continue
            x = df[sp.name].astype(float).values if sp.name in df.columns else np.array([np.nan])
            if sp.log_transform:
                # 正値のみ
                mask = np.isfinite(x) & (x > 0)
                x_log = np.full_like(x, np.nan, dtype=float)
                x_log[mask] = np.log10(x[mask])
                sigma = mad_sigma(x_log)
            else:
                sigma = mad_sigma(x)
            sigmas[sp.name] = sigma
        return sigmas

    def fit_transform(self, df: pd.DataFrame, smiles_col: str = "smiles") -> TelemetryResult:
        """
        df: 行=化合物（進行順に並んでいると仮定）
        """
        n = len(df)
        # シグマ計算（MAD基準）
        sigmas = self._prepare_sigmas(df)

        # 欠損値のナイーブ代入（中央値）
        df_filled = df.copy()
        for sp in self.specs:
            if sp.name not in df_filled.columns:
                df_filled[sp.name] = np.nan
            if sp.vtype == "continuous":
                med = np.nanmedian(df_filled[sp.name].values.astype(float))
                df_filled[sp.name] = df_filled[sp.name].astype(float).fillna(med)
            else:
                # binary: 最頻値（なければ0）
                mode_val = None
                ser = df_filled[sp.name]
                try:
                    mode_val = ser.mode(dropna=True).iloc[0]
                except Exception:
                    mode_val = 0
                df_filled[sp.name] = ser.fillna(mode_val).astype(int)

        # 各変数の r_x
        risks = {}
        for sp in self.specs:
            sigma = sigmas[sp.name]
            arr = []
            for x in df_filled[sp.name].values:
                arr.append(self._standard_risk(x, sp, sigma))
            risks[sp.name] = np.array(arr, dtype=float)
        risks_df = pd.DataFrame(risks, index=df_filled.index)

        # 総リスク R
        if self.use_weighted:
            weights = np.array([sp.weight for sp in self.specs], dtype=float)
            weights = weights / (weights.sum() if weights.sum() > 0 else 1.0)
            total_risk = (risks_df.values * weights[None, :]).sum(axis=1)
        else:
            total_risk = risks_df.sum(axis=1)

        total_risk = pd.Series(total_risk, name="R_total", index=df_filled.index)

        # 移動平均（ロバスト性は本簡易実装では単純移動平均）
        w = max(1, self.window)
        moving_avg = total_risk.rolling(window=w, min_periods=1, center=False).median()

        # リード階段（best-to-date の最小 R）
        staircase = total_risk.copy()
        best = float("inf")
        hits = []
        for i, val in enumerate(total_risk.values):
            if val < best:
                best = val
                hits.append(True)
            else:
                hits.append(False)
            staircase.iloc[i] = best
        staircase_hits = pd.Series(hits, index=total_risk.index, name="stair_hit")

        # 設計エントロピー S_N（Morgan 1024bit, 半径2）。RDKit がなければ None
        design_entropy = None
        if RDKit_AVAILABLE and smiles_col in df_filled.columns:
            fps = []
            for smi in df_filled[smiles_col].fillna("").tolist():
                mol = Chem.MolFromSmiles(smi) if smi else None
                if mol is None:
                    fps.append(None)
                else:
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
                    arr = np.zeros((1024,), dtype=int)
                    # bit vector → numpy
                    for idx in range(1024):
                        arr[idx] = int(fp.GetBit(idx))
                    fps.append(arr)
            # 累積でビット頻度を更新し、S_N = -Σ p_i log2 p_i / log2(M) を計算（p_i は「1の出現比率の分布」）
            M = 1024
            cnt = np.zeros((M,), dtype=float)
            S_list = []
            for i in range(n):
                arr = fps[i]
                if arr is not None:
                    cnt += arr
                total_ones = cnt.sum()
                if total_ones <= 0:
                    S = 0.0
                else:
                    p = cnt / total_ones  # ビット出現の分布
                    p = p[p > 0]
                    S = float(-(p * np.log2(p)).sum() / math.log2(M))
                S_list.append(S)
            design_entropy = pd.Series(S_list, index=total_risk.index, name="design_entropy")

        # 効率指標
        R_median = float(np.median(total_risk.values))
        R_final = float(np.min(staircase.values))
        delta_R = max(R_median - R_final, 1e-9)
        N = float(len(total_risk))
        # AUC 定義: eta = 1 - AUC(staircase)/AUC(median)
        auc_stair = float(staircase.sum())
        auc_median = float(R_median * N)
        eta = 1.0 - (auc_stair / auc_median if auc_median > 0 else 0.0)
        w_effort = float(N / delta_R)
        mu_R = float(np.mean(total_risk.values))
        sigma_R = float(np.std(total_risk.values, ddof=0))
        z_R = float(mu_R / max(sigma_R, 1e-9))

        metrics = dict(
            eta=eta, effort_w=w_effort, zR=z_R,
            R_median=R_median, R_final=R_final, delta_R=delta_R,
            mu_R=mu_R, sigma_R=sigma_R, N=N
        )

        # 正規近似による必要サンプルサイズ推定（R <= RT を1回観測するまでの期待試行回数）
        import mpmath as mp

        def boundary_fn(RT: float) -> float:
            if sigma_R <= 0:
                return float("inf")
            z = (RT - mu_R) / sigma_R
            # 累積分布
            p = 0.5 * (1 + math.erf(z / math.sqrt(2)))
            p = max(min(p, 1 - 1e-12), 1e-12)
            return 1.0 / p

        return TelemetryResult(
            risks_per_var=risks_df,
            total_risk=total_risk,
            moving_avg=moving_avg,
            staircase=staircase,
            staircase_hits=staircase_hits,
            design_entropy=design_entropy,
            sigmas=sigmas,
            metrics=metrics,
            boundary_fn=boundary_fn
        )
