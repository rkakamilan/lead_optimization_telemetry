
# Lead Optimization Telemetry

Reimplementation of [Maynard, A. T. and Roberts, C.D. Quantifying, Visualizing, and Monitoring Lead Optimization. J. Med. Chem. 2016, doi: 10.1021/acs.jmedchem.5b00948](https://pubs.acs.org/doi/abs/10.1021/acs.jmedchem.5b00948)


## 主な機能
- **標準リスク変換 r_x**: 閾値からのσ距離（MAD由来）
- **総リスク R**: 変数の合計 or 重み付き平均
- **移動平均トレンド**と**リード階段**（best-to-date の最小 R）
- **設計エントロピー S_N**: RDKit Morgan 1024bit を用いたビット分布の Shannon エントロピー
- **効率指標**: 収束効率 η、合成労力 w、収束難易度 zR
- **境界推定**: 正規近似で R ≤ RT を1回観測するのに必要な試行回数の期待値

## 依存関係
- Python 3.9+
- numpy, pandas, matplotlib
- RDKit（任意。ただし設計エントロピー計算に必要）

## 使い方（最小例）
```python
from lo_telemetry import LOTelemetry, VariableSpec
import pandas as pd

# データフレーム df（進行順にソート）: 列 'smiles' と、以下の変数名を含む
specs = [
    VariableSpec("pEC50", threshold=8.5, direction=+1),
    VariableSpec("Clint",  threshold=20.0, direction=-1),
    VariableSpec("hhep_t12", threshold=60.0, direction=+1),
    VariableSpec("MW", threshold=420.0, direction=-1),
]

lo = LOTelemetry(specs, window=100, use_weighted=False)
res = lo.fit_transform(df, smiles_col="smiles")

# 可視化や指標
res.total_risk.plot()
print(res.metrics)  # {'eta':..., 'effort_w':..., 'zR':..., ...}
```

## Sample Notebook

[lo_telemetry.ipynb](./lo_telemetry.ipynb)

## 注意
- 閾値設定・方向性の符号は現場の意思決定に依存します。
- 本実装は論文の社内実装・PoC を忠実に再現するものではなく、公開ライブラリのみで**再現可能な最小構成**です。
