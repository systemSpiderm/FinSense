# Member 4 实验评估、消融研究与回测

> 本文记录初轮 `legacy_v1` 实验，包含原始 `news_count_log` 的历史结果。审查修订后的当前结果见 [English handover](phase5_handover.md) 和 [Review response](review_response.md)。默认复现命令现生成 `results/member4/review_v2/`，其下的 `robustness/` 包含完整跨时期实验。下文历史路径、指标和特征口径作为档案保留，使用新旧结果时请分别配对其 manifest。

本模块基于 `feature/member-3-models` 的 `e5713ba`，包含 Member 2 和 Member 3 的交付。Member 4 分支为 `feature/member-4-evaluation`。所有实验使用仓库中已有的真实历史 CSV，原始数据没有重新下载。

## 复现

在仓库根目录使用 Python 3.12。验证环境为 PyTorch 2.6.0、NumPy 1.26.4、pandas 2.2.2、scikit-learn 1.5.1、matplotlib 3.9.2、pytest 7.4.4。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 numpy==1.26.4 pandas==2.2.2 scikit-learn==1.5.1 matplotlib==3.9.2 pytest==7.4.4
python -m pytest -q
python src/run_member4.py --epochs 50
```

Windows 激活命令为 `.venv\Scripts\activate`。全量命令训练 8 组主要配置及 1 个学习率候选，输出验证集与测试集预测，随后生成评估、Bootstrap 和回测文件。每个子进程使用一个 CPU 计算线程。早停耐心为 12，最多训练 50 轮，种子为 42。

已有本轮 checkpoint 时，可以重建推理与报告文件。

```bash
python src/run_member4.py --skip-training
python src/evaluate.py --results-dir results/member4
python src/backtest.py --results-dir results/member4
```

权重位于 `checkpoints/member4/`，遵循仓库规则被 Git 忽略。已有结果 CSV 可直接供演示使用。换电脑需要按全量命令重训才能重建权重。不同 PyTorch 版本和硬件的结果可能不同。

## 时间切分修正

原实现把样本按五日波动率标签的实现日分组，这能约束训练标签的结束日期，但原验证集与测试集的预测日期仍有部分早于上一阶段截止日。上一阶段使用的标签因此可能覆盖这些预测之后的收益。

新训练同时要求两个条件。样本的完整标签必须属于当前阶段，验证或测试的预测日期还必须晚于上一阶段截止日。跨越边界的样本会被剔除。特征标准化继续只用训练截止日前的数据，目标标准化只用完整训练样本。历史窗口可以包含上一阶段的历史观测。

训练截止日为 2021-12-31，验证截止日为 2022-12-31。各阶段预测日与标签实现日范围记录在 `results/member4/split_audit.csv`。原有七组结果保存在原位置，新结果保存在 `results/member4/`。推理对旧 checkpoint 缺少 `purge_boundaries` 的情形沿用原有切分，以保留旧结果的可复现性。Member 4 报告只接收经过新边界审计的预测。

## 消融与调参

消融沿用 Member 3 的架构和共同训练参数，比较 MLP、Price LSTM、BiLSTM Concat、完整门控加注意力模型、关闭注意力、改用拼接、移除情绪分支，以及新增的关闭衰减配置。

关闭衰减时，正衰减、负衰减及净衰减三个输入通道全部置零，训练与推理采用相同处理，保留当日正、负、中性概率及其差值。输入维度和主模型参数量保持一致，便于单独检查历史情绪记忆的贡献。

原市场特征中含 `news_count_log`，因此继承的“price only”配置仍带有新闻数量。其准确含义是移除 FinBERT 情绪分支，报告采用这一口径。

完整模型的两个预先固定学习率为 0.0005 和 0.001，仅按验证集总损失选择。`validation_selection.json` 记录两者得分及选择结果。各架构的消融比较使用统一的 0.0005 学习率，另列调参候选。每个模型的最佳 epoch 同样按验证集损失选择。测试指标与回测收益均不参与选择。

评估复用 `src/metrics.py`，输出 Accuracy、Precision、Recall、F1、ROC-AUC，以及原始年化波动率单位下的 RMSE、MAE、R²。朴素对照包含训练期上涨先验和平均波动率，以及 always-up 和历史 20 日波动率预测。

Bootstrap 使用按日期聚合的配对循环移动块重采样，块长为 10 个交易日、重复 2000 次。每次保留同一天的全部股票，以考虑跨股票相关性和重叠五日标签的时间依赖。差值定义为候选 RMSE 减去参考 RMSE，负值代表候选误差较低。区间为逐项 95% 区间，未进行多重比较校正，也没有覆盖重复训练种子的方差。

## 回测约定

预测行的 `date=t` 代表输入截止于当日收盘。`next_return` 是从 t 收盘到下一交易日收盘的对数收益，回测先使用 `expm1` 转为简单收益。

使用一个交易日的执行延迟。当日收盘得到的预测，在下一交易日收盘执行，持有到再下一交易日收盘。实现时按股票把信号移动一行，并用完整交易日历映射实际收益日期。所有策略从同一个可执行日期开始，预测面板缺失股票、重复键或跳过交易日都会报错。

输出六种策略。

- 买入持有，在起始日等权买入五只股票，随后持仓随价格漂移。
- 每日等权再平衡。
- 方向多空，以 0.5 为阈值，股票名义权重绝对值为股票数的倒数。
- 方向多头与现金，以 0.5 为阈值决定持有。
- 预测波动率仓位，单股票权重为 `min(1, 0.15 / max(vol_pred, 0.01)) / N`。
- 历史波动率仓位，用已知的历史 20 日已实现波动率采用相同规则。

波动率预算 15%、波动率下限 1%、总名义敞口上限 1 都在回测前固定。该规则逐股票分配风险预算，组合实际波动率取决于相关性。评估保留模型原始波动率输出，只有回测仓位计算应用下限。

分别评估每单位单边换手 0、10、25 个基点的交易成本。首次建仓支付成本，调仓前先计算持仓漂移，交易费从可投资资金中扣除，目标仓位按扣费后的资金计算。期末按市值计价，最后一天没有强制平仓。现金收益和无风险利率都设为零，未单独计入借券费、税、冲击和股息现金流。方向多空属于简化研究回测。

收益率与夏普均按每日组合净收益计算，年化因子为 252。年化收益采用复合年化，最大回撤包含初始净值 1。胜率定义为有持仓日期中净收益为正的比例。空仓日期仍参与收益和夏普计算，完全空仓时夏普与胜率留空。测试期长度不足一年，年化数值是按观察期外推。

## 交付接口

| 文件 | 内容 |
| --- | --- |
| `src/evaluate.py` | 预测校验、边界审计、指标、朴素基线、配对分块 Bootstrap |
| `src/backtest.py` | 执行延迟、持仓漂移、交易费、每日组合净值与指标 |
| `src/run_member4.py` | 全流程复现入口 |
| `results/ablation_table.csv` | 最新 Member 4 测试集消融表副本 |
| `results/equity_curve.png` | 验证集选择的完整模型净值与回撤图副本 |
| `results/backtest_summary.csv` | 所有模型、策略及成本情景的指标副本 |
| `results/member4/evaluation_all_splits.csv` | 验证与测试集详细指标 |
| `results/member4/metrics_by_ticker.csv` | 分股票指标 |
| `results/member4/bootstrap_comparison.csv` | 配对误差差值及置信区间 |
| `results/member4/equity_curves.csv` | 10 bps 情景全部模型和策略的逐日净值 |
| `results/member4/pred_<tag>_test.csv` | 可直接接入演示的测试预测 |
| `results/member4/pred_<tag>_test_attention.npz` | 新切分下行对齐的注意力和门控数组 |
| `results/member4/protocol.json` | 运行协议与策略参数 |
| `results/member4/data_hashes.json` | 输入 CSV 的 SHA-256 |

Member 5 应将同一目录、同一 tag 的预测 CSV 与 attention NPZ 一起使用。CSV 的 `date` 为信号日期，净值文件的 `date` 为实际收益日期，两者存在执行延迟。每日净值文件可以按 `tag` 与 `strategy` 筛选后绘图。用于图示的完整模型学习率来自 `validation_selection.json`。

本实验是基于既有历史研究的回溯性检验。Member 3 已经分析过 2023 年数据，架构设计也已有既定选择，因此这些结果适合作为课程项目证据。单个市场阶段、五只科技股及一个训练种子限制了结论的推广范围。

## 本轮实际结果

2026-12-08 在上述环境完成全量训练和推理。初轮自动化测试为 **34 passed**，扩展后的回归测试为 **39 passed**。训练、验证、测试样本数分别为 4820、1230、1010。验证信号日期从 2022-01-03 开始，测试信号日期从 2023-01-03 开始，测试信号截止于 2023-10-20。

下表全部为修正切分后的测试结果，显示值经过四舍五入，CSV 保存完整精度。

| 模型或消融配置 | Accuracy | AUC | 波动率 RMSE | 波动率 R² |
| --- | --- | --- | --- | --- |
| MLP | 0.5446 | 0.5328 | 0.1874 | 0.1786 |
| Price LSTM | 0.5416 | 0.4794 | 0.1849 | 0.1998 |
| BiLSTM Concat | 0.5535 | 0.4829 | 0.1905 | 0.1507 |
| 完整模型，lr 0.0005 | 0.5446 | 0.5028 | 0.1905 | 0.1511 |
| 门控，关闭注意力 | 0.5446 | 0.5100 | 0.1844 | 0.2039 |
| 拼接加注意力 | 0.5455 | 0.5023 | 0.1902 | 0.1534 |
| 移除情绪分支 | 0.5356 | 0.4993 | 0.1856 | 0.1940 |
| 关闭情绪衰减 | 0.5446 | 0.5125 | 0.1889 | 0.1653 |
| 验证选择的完整模型，lr 0.001 | 0.5446 | 0.5085 | 0.1902 | 0.1538 |
| 训练先验与平均波动率 | 0.5446 | 0.5000 | 0.2098 | -0.0304 |
| Always-up 与历史 20 日波动率 | 0.5446 | 0.5000 | 0.2009 | 0.0556 |
| 训练期分股票均值 | 0.5446 | 0.4984 | 0.1859 | 0.1913 |
| 历史波动率 Ridge | 0.5446 | 0.5000 | 0.1883 | 0.1707 |

完整模型的验证损失分别为 3.0404（lr 0.0005）与 3.0129（lr 0.001），因此选中 `tune_full_lr001`，其最佳 epoch 为 1。所有架构相对于 MLP 的 RMSE 差值分块 Bootstrap 区间都包含零。固定 lr 0.0005 下，移除注意力、移除情绪分支、关闭衰减相对完整模型均有较低 RMSE，逐项区间排除了零，具体区间见 CSV。该发现限定于一个训练种子与未经多重比较校正的区间。本轮数据没有支持门控、注意力或衰减提高泛化精度的证据。

验证选择的完整模型在所有测试样本上的方向概率都超过 0.5，所以方向多空策略在该期间每天持有等权多头，其净值与每日等权策略相同。这解释了方向策略在上涨年份的高收益。报告应同时展示 always-up、每日等权与买入持有对照。

回测实际收益日期为 2023-01-05 至 2023-10-23，共 201 个交易日。以下为验证选择的完整模型、单边成本 10 bps 的情景。

| 策略 | 累计净收益 | 年化收益 | 年化波动率 | 夏普 | 最大回撤 | 活跃日胜率 |
| --- | --- | --- | --- | --- | --- | --- |
| 买入持有 | 83.99% | 114.78% | 30.81% | 2.637 | -14.64% | 55.72% |
| 每日等权 | 81.10% | 110.55% | 28.69% | 2.741 | -13.03% | 55.22% |
| 方向多空 | 81.10% | 110.55% | 28.69% | 2.741 | -13.03% | 55.22% |
| 预测波动率仓位 | 25.25% | 32.62% | 12.12% | 2.392 | -7.56% | 55.72% |
| 历史波动率仓位 | 26.34% | 34.07% | 11.97% | 2.510 | -6.55% | 56.22% |

波动率仓位策略通过降低平均股票敞口减少了风险。预测波动率策略的平均敞口约为 46.78%，历史波动率策略约为 47.96%。历史波动率策略在本轮的收益、夏普和最大回撤上均优于预测波动率策略。高收益集中于 2023 年科技股上涨区间，应结合实际持仓敞口、基准表现与短样本长度解释。

## 补充诊断与结论范围

进一步按股票核对发现，验证选择的完整模型在五只股票上的波动率 R² 均为负。AAPL 为 -0.5846，AMZN 为 -0.3723，MSFT 为 -0.2673，NVDA 为 -0.1512，TSLA 为 -0.1284。这些 R² 的参照是各股票在测试期的真实均值，只用于事后误差诊断，该均值在交易时不可预知。

测试目标总离差中，约 29.49% 来自股票之间的平均波动水平差异。以各股票测试期均值中心化后的总离差为分母，完整模型的 R² 为 -0.2001。去除股票均值后，预测与真实波动率的合并相关系数约为 0.0485。总体 R² 为正与分股票 R² 为负可以同时出现，因此总体分数应与分股票、股票内变化指标一起报告。

额外使用每只股票训练样本的目标均值作为固定预测，其测试 RMSE 为 0.1859，整体 R² 为 0.1913。该基线只使用训练期信息。完整模型 RMSE 为 0.1902，二者的差值为 +0.00426，按相同日期块方法获得的 95% 区间为 [-0.00608, 0.01449]，包含零。当前结果没有显示完整模型超越这一低成本基线，也削弱了仅凭总体 R² 推断单只股票动态预测能力的依据。

额外的固定 50% 股票敞口、每日等权再平衡基线，在同一交易日区间、相同 10 bps 成本下，累计收益为 35.68%，年化波动率为 14.35%，夏普为 2.740，最大回撤为 -6.54%。预测波动率仓位的相应结果为 25.25%、12.12%、2.392、-7.56%。这一补充对照说明应进一步检验降低仓位本身对风险变化的贡献。

上述诊断已纳入正式评估。主消融表现已包含训练期分股票均值和历史波动率 Ridge，回测表包含固定 25%、50%、75% 仓位。扩展实验另对 2021、2022、2023 三个测试期、三个种子及六组配置开展稳健性评估，包含仅波动率目标训练。详细英文交接见 `docs/phase5_handover.md`，扩展结果位于 `results/member4/robustness/`。原有初轮模型结果与扩展实验分别标明选模协议。

## English handover for the team

Member 4 is complete locally on `feature/member-4-evaluation`, based on Member 3 commit `e5713ba`. I added evaluation, paired date-block bootstrap comparisons, a no-decay ablation, validation-only learning-rate selection, and delayed-execution portfolio backtests with transaction costs. All 39 tests pass.

I corrected the split boundary so validation and test forecasts occur after the labels used for training or checkpoint selection. All models were retrained. The new test set contains 1,010 samples. Results are in `results/member4/`, with the main ablation table and equity curve also exported to `results/`.

The selected full model has direction accuracy 0.5446, equal to always-up, AUC 0.5085, and volatility R² 0.1538. Every architecture-versus-MLP RMSE confidence interval includes zero. The selected full model has negative volatility R² for each individual stock. A supplementary training-period per-stock mean baseline achieves lower pooled RMSE (0.1859 versus 0.1902), with the paired difference interval including zero. These checks limit the evidence for forecasting within-stock volatility changes. The full model predicts up throughout the test period, making its direction strategy identical to daily equal weighting. Its volatility-sizing strategy reduces exposure and drawdown, while the historical-volatility sizing baseline achieves a higher Sharpe ratio in this run.

For Member 5, please use matching prediction CSV and attention NPZ files from `results/member4/`. `validation_selection.json` identifies the full-model variant used in the equity figure. `equity_curves.csv` contains realised return dates and can be filtered by model tag and strategy. Run `python src/run_member4.py --epochs 50` to reproduce everything. Checkpoints follow the repository's gitignore policy.
