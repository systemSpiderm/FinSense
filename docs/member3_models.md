# Member 3 — 深度学习模型与核心创新实现

> 负责人：Member 3　｜　代码：`src/dataset.py` `src/models/` `src/train.py` `src/inference.py` `src/metrics.py` `src/run_experiments.py`
> 诊断脚本：`analysis/`　｜　结果文件：`results/`

本文件记录模块设计、训练协议、完整实验结果，以及一个必须让全组知道的结论：
**在这份数据上，次日涨跌方向没有可学信号，波动率才是可预测的目标。**
后面的分工建议（第 7 节）请 Member 4 / Member 5 务必先读。

---

## 1. 交付物清单

| 文件 | 作用 |
| :--- | :--- |
| `src/dataset.py` | 特征契约、滑窗索引、按"标签实现日"切分、标准化统计（仅用训练集拟合） |
| `src/models/baselines.py` | `MLPBaseline` / `LSTMBaseline` / `BiLSTMConcat` 三个对照模型 |
| `src/models/finsense_vol.py` | `BiLSTM + GatedFusionUnit + TemporalAttention` 主模型（支持 `gated/concat/market_only` 三种融合与注意力开关） |
| `src/train.py` | 训练循环、BCE + λ·MSE 双任务损失、早停、checkpoint（含 scaler 与特征契约） |
| `src/inference.py` | 推理接口：返回 `trend_prob / vol_pred / attention / gate`，供 Member 4 回测、Member 5 画图 |
| `src/metrics.py` | 统一的 ML 指标实现，Member 4 的 `evaluate.py` 直接 import 即可保持口径一致 |
| `src/run_experiments.py` | 一键复现 7 组实验并生成 `results/model_comparison.csv` |
| `tests/test_models.py` | 12 个契约测试：切分无泄露、窗口不跨股票、形状、注意力归一、梯度回传、参数规模 |

checkpoints 不入库（`.gitignore` 已忽略），重训代价很小，见第 8 节。

## 2. 模型结构

```
market[B,T,23] ──BiLSTM(64)──> h_t[B,T,128] ─┐
                                              ├─ GatedFusion ─> fused[B,T,128] ─> Attention ─> context[B,128]
sentiment[B,T,7] ──Linear+Tanh──> s_t[B,T,128]┘                                      │
                                                                          ┌───────────┴───────────┐
                                                                     trend_head                vol_head + linear skip
                                                                     (次日涨跌 logit)          (未来5日波动率)
```

三个值得在报告里写清楚的细节：

1. **逐时间步门控**（`GatedFusionUnit`）：`g_t = σ(W[h_t ; s_t])`，`fused_t = g_t·h_t + (1-g_t)·s_t`。
   门控是按**每一天**给的，而不是整段序列一个标量——这样注意力权重和门控值都能落到具体日期上，Member 5 才能画"哪天的新闻主导了预测"。
2. **加性时间注意力**（`TemporalAttention`）：`α_t = softmax(vᵀ tanh(W·fused_t))`，同时返回 `α`（可解释性产物）。
3. **波动率残差直连**（`FinSenseVol.vol_skip`）：最后一日的原始特征线性直连到波动率输出头。
   原因见 5.3：未来 5 日波动率与近期已实现波动率几乎是线性关系，不给这条捷径，网络在早停条件下反而**不如**一个 Ridge 回归。这条直连让主干只学"多模态修正项"。

参数量：主模型约 7.3 万，全部 7 套实验里最重的也不到 10 万，CPU 单核可训。

## 3. 数据与防泄露设计

- **特征（23 维量价 + 7 维情绪）**
  - 量价：`return_1d/5d/10d`、`log_return_1d`、`high_low_pct`、`close_open_pct`、`close_to_ma5/10/20`、`macd_pct/signal_pct/hist_pct`、`rsi_14`、`bb_width/bb_pos`、`volume_ratio_5d`、`realized_vol_5d/10d/20d`、`parkinson_vol_10d`、`news_count_log`、`market_momentum_20d`、`market_vol_20d`
  - 情绪（Member 2 交付 + 派生）：`pos_mean`、`neg_mean`、`neu_mean`、`polarity=pos−neg`、`pos_decay`、`neg_decay`、`decay_net=pos_decay−neg_decay`
  - **不使用**任何绝对价格水平（open/high/low/close/volume、MA、布林上下轨），避免非平稳与跨股票量纲问题
  - MACD 除以 close 转为无量纲；新闻条数取 `log1p`
  - `market_momentum_20d` / `market_vol_20d`：五只股票当日收益的等权均值及其 20 日滚动均值/标准差。**加这两个特征的原因**：模型原本只看单只股票历史，无法区分牛熊，导致 2018–2021 训练的模型在 2022 年完全失效（见 5.2）
- **标签**：`target_trend_1d`（次日收盘涨=1）、`target_vol_5d`（t+1..t+5 对数收益标准差 × √252）
- **切分按"标签实现日"**：一个样本的窗口截止于 t，但它的波动率标签只用到 `t+5` 才完全可知。因此我们按 **`t+5` 所在日期**分到 train/val/test，而不是按 t。否则训练集最后 5 天的标签会偷看验证期。
  - train ≤ 2021-12-31 ｜ val = 2022 ｜ test = 2023（样本数 4820 / 1255 / 1035，seq_len=20）
- **标准化**：`StandardScaler` 与波动率目标的均值/方差都只用**训练集行**拟合，统计量写进 checkpoint，推理时原样复用（`FeatureScaler.from_dict`）

## 4. 训练协议

```bash
# 全量复现（7 组，CPU 约 8 分钟）
python src/run_experiments.py --epochs 50
```

- 优化器 AdamW，`lr=5e-4`、`weight_decay=1e-4`，`ReduceLROnPlateau`，梯度裁剪 5.0
- 损失 `BCEWithLogits(trend) + 5.0 × MSE(vol)`，**λ=5 是扫过 {1,2,5} 后选的**：λ 太小波动头学不动，λ 太大方向头完全放弃
- 早停耐心 12，按验证集总损失选 checkpoint，随机种子 42

## 5. 实验结果

### 5.1 主表（test = 2023 年，1035 个样本）

| 模型 | val AUC | test Acc | test AUC | test RMSE↓ | test R² |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MLP（基线1） | 0.491 | 0.5411 | **0.533** | 0.1893 | 0.228 |
| LSTM-Price（基线2） | 0.460 | 0.5372 | 0.483 | 0.1867 | 0.249 |
| BiLSTM-Concat（基线3） | 0.454 | 0.5488 | 0.490 | 0.1941 | 0.188 |
| FinSense-Vol（门控+注意力） | 0.455 | 0.5411 | 0.504 | 0.1927 | 0.200 |
| 消融：门控、无注意力 | **0.505** | 0.5411 | 0.512 | **0.1862** | **0.253** |
| 消融：拼接融合 + 注意力 | 0.525 | **0.5420** | 0.503 | 0.1918 | 0.208 |
| 消融：纯量价（无情绪） | 0.465 | 0.5314 | 0.498 | 0.1873 | 0.244 |

**配对 Bootstrap（2000 次重采样，95% CI）**——只有一处差异显著：

| 对比 | ΔRMSE | 95% CI | 判定 |
| :--- | ---: | :--- | :--- |
| BiLSTM-Concat vs MLP | +0.0048 | [+0.0009, +0.0083] | 显著更差 |
| 门控+注意力 vs MLP | +0.0034 | [−0.0003, +0.0069] | 不显著 |
| 门控无注意力 vs MLP | −0.0031 | [−0.0066, +0.0002] | 不显著 |
| 纯量价 vs MLP | −0.0020 | [−0.0052, +0.0011] | 不显著 |

→ **在 95% 置信水平下，"门控融合+注意力"与最朴素的 MLP 没有统计差异。**
报告里不能写"我们的模型显著优于基线"，只能写"没有证据表明更复杂的融合带来收益（N=1035，CI 重叠）"。

### 5.2 为什么所有模型都停在第 1–2 轮？

2022 验证集是**熊市**（上涨率 0.47、平均波动 0.477），训练集是牛市（0.54、0.377）。模型一旦学到训练期的漂移，验证损失立刻上升，早停因此落在第 1–2 轮。
这不是训练 bug：把训练窗扩到 2022-06-30（含熊市）再测 2023，结果同样在原地（test AUC 0.49、R² 0.20–0.26）。

### 5.3 信号天花板诊断（`analysis/`）

| 探测 | val AUC | test AUC | 结论 |
| :--- | ---: | ---: | :--- |
| 逻辑回归（30 特征，次日方向） | 0.481 | 0.483 | 无线性信号 |
| 逻辑回归（仅情绪特征） | 0.500 | 0.502 | 情绪单独也不预测方向 |
| 逻辑回归（仅量价） | 0.478 | 0.475 | 量价同样不行 |
| 直方图梯度提升 HGB | 0.476 | 0.533 | 无非线性信号（test 更像噪声） |

| 探测 | val R² | test R² |
| :--- | ---: | ---: |
| Ridge（波动率） | **0.294** | 0.265 |
| HGB（波动率） | 0.266 | 0.261 |

**结论：次日方向的 AUC 天花板约 0.50–0.53（含随机波动），而波动率可以做到 R²≈0.25–0.29。**
任何"把方向 AUC 调到 0.6"的尝试，在这个数据上要么是过拟合，要么是泄露。

顺带一个对报告有用的发现（`results/horizon_probe.csv`）：把方向标签拉长到 5/10/20 日，HGB 在 5 日上 test AUC 0.604、10 日 0.593（但 val 只有 0.51–0.52，且 2023 年本身单边上涨 62%–71%，需谨慎解读）。**方向上的一点弱信号在周级别，不在日级别。**

### 5.4 机制是否按设计工作？（`analysis/mechanism_analysis.py`）

| 诊断 | 数值 | 含义 |
| :--- | ---: | :--- |
| 门控均值 | 0.690 | 整体偏向量价流（0.5 = 完全均衡） |
| 门控 std（跨样本） | 0.051 | 几乎恒定，动态性很弱 |
| `corr(gate, news_count)` | **−0.163** | 新闻越多门控**略微更关**，与设计假设相反 |
| 门控（无新闻日 vs 有新闻日） | 0.701 vs 0.689 | 差异可忽略 |
| 注意力归一化熵 | **0.973** | 20 天权重接近均匀（1.0=完全均匀） |

→ **创新点 2 的"动态门控"没有学出预期行为，注意力也没有聚焦。** 报告里如果要展示注意力热力图，必须同时说明"权重接近均匀分布，解释力有限"，否则会被答辩问到。

按新闻强度分组（test）：

| 新闻条数 | 样本数 | FinSense AUC | 纯量价 AUC | MLP AUC |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 116 | 0.531 | 0.471 | 0.586 |
| 1–2 | 455 | 0.522 | 0.512 | 0.547 |
| 3–5 | 372 | 0.501 | 0.507 | 0.530 |
| 6+ | 92 | 0.439 | 0.463 | 0.427 |

新闻越密集，方向越难预测（所有模型一致），不支持"新闻日情绪更有用"的假设。

## 6. 给报告的可用表述

可以写：
- 我们实现并打通了 BiLSTM + 门控融合 + 时间注意力的完整多模态框架，并给出可复现的训练/推理/评估流水线（含 12 个防泄露与接口契约测试）。
- 在严格的按标签实现日切分下，波动率预测达到 R²≈0.25–0.29，优于"预测均值"的朴素基线。
- 多架构对比经配对 Bootstrap 检验后**无显著差异**，说明在日频、单股票、5 年样本量下，模型容量不是瓶颈。

不能写：
- "门控融合显著提升了预测精度"（不显著）
- "注意力揭示了模型关注的关键日期"（熵 0.97，接近均匀）
- "模型能预测次日涨跌"（AUC≈0.50，且准确率等于"全猜涨"的基准率 0.5411）

## 7. 分工衔接（重要）

**给 Member 4（评估与回测）**
- 直接用 `src/inference.py` 产出的 `results/pred_<tag>_test.csv`，字段：`date, ticker, trend_prob, trend_pred, vol_pred, next_return, trend_true, vol_true`
- `next_return` 是次日对数收益，可直接做多空信号回测：`signal = trend_prob - 0.5`
- 回测结果大概率不理想，**这是真实结论**：方向没预测力时，任何基于方向的策略都接近抛硬币扣手续费。建议把回测做成"波动率择时/风控"（按预测波动率调仓位），比方向策略更站得住
- 消融表请引用第 5.1 节数字，并保留 Bootstrap CI 说明

**给 Member 5（可视化与 Demo）**
- 注意力/门控数组在 `results/pred_<tag>_test_attention.npz`：`attention[N,20]`、`gate[N,20]`、`dates`、`tickers`
- 画热力图时请同时展示注意力熵，并说明"权重接近均匀"的局限
- Streamlit 里展示波动率预测（R²≈0.25）比展示涨跌预测更可信

**给 Member 2**
- 你交付的 7 列已被完整消费，接口无需改动。唯一建议：`sentiment_decay_05` 列名与实际半衰期（代码里是 3）不一致，后续若改半衰期请同步列名

## 8. 复现

```bash
# 环境（Windows）
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install numpy "pandas<3" scikit-learn matplotlib torch pytest

# 训练全部 7 组并生成对比表
python src/run_experiments.py --epochs 50

# 单个模型 + 推理
python src/train.py --model finsense_vol --epochs 50
python src/inference.py --ckpt checkpoints/finsense_vol_gated_attn.pt --split test

# 诊断
python analysis/signal_probe.py        # 信号天花板
python analysis/horizon_probe.py       # 多周期方向
python analysis/mechanism_analysis.py  # 门控/注意力机制
python analysis/compare_models.py --ref mlp   # 配对 Bootstrap
```
