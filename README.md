# FinSense-Vol: 基于多模态情绪门控融合与注意力机制的股票波动率与走势预测系统
# FinSense-Vol: Stock Volatility & Trend Prediction via Gated Multimodal Sentiment Fusion and Attention Mechanism

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FinBERT](https://img.shields.io/badge/NLP-FinBERT-green.svg)](https://huggingface.co/ProsusAI/finbert)
[![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B.svg)](https://streamlit.io/)

The historical dashboard reads the corrected forecasts directly. The full model’s pooled volatility R² was 0.264, 0.287 and 0.182 across the three test periods. Within-stock R² was negative in two periods, and next-day direction accuracy tracked the always-up baseline. [Dashboard guide](docs/member5_dashboard.md) · [Course report](docs/final_report.pdf) · [Presentation](docs/presentation.pptx) · [Final handover](docs/member5_completion.md)

---

## 1. 项目简介 | Project Overview

### 中文简介
本项目为**金融科技与人工智能（FinTech & AI）**课程小组作业（5人团队）。传统金融时间序列预测模型（如 ARIMA、GARCH 或仅使用历史量价数据的 LSTM）往往难以捕捉突发新闻与市场情绪引起的剧烈波动。

本项目提出 **FinSense-Vol**，结合**经典深度学习架构（BiLSTM + Attention）**与**金融预训练语言模型（FinBERT）**，将结构化的股票量价技术指标与非结构化的金融新闻文本情绪进行多模态融合，预测次日股票涨跌趋势及短期波动率，并通过量化回测验证模型的实际金融价值。本项目工作量适中、数据开源易获取、可在单卡 GPU 或 Google Colab 上快速复现，同时具备清晰的金融学与深度学习创新点。

### English Overview
This project is a 5-member group assignment for the **FinTech and Artificial Intelligence** course. Traditional financial time-series models (such as ARIMA, GARCH, or price-only LSTM) often fail to capture sudden market regime shifts driven by breaking news and investor sentiment.

We propose **FinSense-Vol**, a lightweight multimodal deep learning framework that combines **classic deep learning models (BiLSTM + Attention)** with a **domain-specific pre-trained language model (FinBERT)**. By fusing structured market technical indicators with unstructured financial news sentiment, the model predicts next-day stock direction and short-term volatility, validated through quantitative backtesting. The project is designed with a moderate workload, open-source datasets, easy reproducibility (runnable on a laptop or Google Colab), and clear academic and practical innovations.

---

## 2. 核心创新点 | Key Innovations

1. **情绪时间衰减与非对称冲击建模 (Sentiment Exponential Decay & Asymmetric Shock Modeling)**
   - **中文**：基于金融学中的“杠杆效应”（坏消息对波动率的冲击往往大于好消息）以及信息衰减规律，我们将 FinBERT 提取的正面/负面情绪分离为独立通道，并引入指数衰减因子（Exponential Decay），使历史重大新闻的影响随交易日平滑衰减，而非简单地当日清零。
   - **English**: Grounded in the financial *leverage effect* (negative news impacts volatility more strongly than positive news), we separate positive and negative sentiment into asymmetric channels and apply an exponential time-decay mechanism so major news events carry diminishing influence over subsequent trading days.

2. **动态门控多模态融合机制 (Dynamic Gated Multimodal Fusion)**
   - **中文**：不同于直接拼接（Concatenation）量价特征与情绪特征的传统做法，我们设计了轻量级**门控融合层（Gated Fusion Unit）**。模型能够根据市场状态动态调整权重——在财报发布或政策冲击日提高新闻情绪权重，在平稳交易日更依赖量价动量。
   - **English**: Instead of naive feature concatenation, we introduce a lightweight **Gated Fusion Unit** that dynamically balances market technical representations and news sentiment embeddings—relying more on sentiment during earnings/shock days and on technical momentum during calm periods.

3. **金融回测与注意力可解释性 (Financial Backtesting & Attention Explainability)**
   - **中文**：不仅评估机器学习指标（Accuracy、F1、RMSE），还构建了简易量化回测引擎计算**夏普比率（Sharpe Ratio）、最大回撤（Max Drawdown）与累计收益率**；同时可视化时间注意力权重（Temporal Attention），直观解释哪些交易日与新闻主导了预测结果。
   - **English**: Beyond standard ML metrics (Accuracy, F1, RMSE), we evaluate real financial utility via a quantitative backtesting engine (**Sharpe Ratio, Max Drawdown, Cumulative Return**) and visualize **Temporal Attention weights** to explain which days and news headlines drove each prediction.

---

## 3. 系统架构 | System Architecture

```mermaid
flowchart LR
    A["Market Data (OHLCV)"] --> B["Technical Indicators (MA, RSI, MACD, Vol)"]
    C["Financial News Headlines"] --> D["FinBERT Sentiment Extraction"]
    D --> E["Asymmetric & Decay Sentiment Features"]
    B --> F["BiLSTM Encoder"]
    E --> G["Linear / GRU Projection"]
    F --> H["Dynamic Gated Multimodal Fusion"]
    G --> H
    H --> I["Temporal Attention Layer"]
    I --> J["Prediction Head (Trend / Volatility)"]
    J --> K["Quantitative Backtesting & Streamlit Demo"]
```

---

## 4. 数据集与技术栈 | Dataset & Tech Stack

| 类别 / Category | 选型 / Selection | 说明 / Description |
| :--- | :--- | :--- |
| **行情数据 / Market Data** | Yahoo Finance (`yfinance`) 或 AkShare | 美股核心标的（如 AAPL, TSLA, NVDA, SPY）或 A 股沪深300成分股日线数据（3–5年） |
| **新闻数据 / News Data** | Kaggle Financial News / FNSPID / 东方财富新闻 | 与交易日对齐的金融新闻标题（非交易时段新闻对齐至下一交易日） |
| **深度学习框架 / DL Framework** | PyTorch (`torch`) | 实现 BiLSTM、Gated Fusion、Temporal Attention 及 Baseline 模型 |
| **NLP 模型 / NLP Model** | HuggingFace `ProsusAI/finbert` | 开源金融情感分类模型（无需从头训练，直接推理提取情绪得分） |
| **数据处理 / Data Processing** | `pandas`, `numpy`, `ta` / `ta-lib`, `scikit-learn` | 数据清洗、特征工程、时间序列滚动切分 |
| **可视化与演示 / Demo** | `matplotlib`, `altair`, `streamlit` | 注意力热力图、回测净值曲线与交互式 Web 演示界面 |

---

## 5. 团队分工（5人） | Team Division of Labor (5 Members)

为了保证工作量均衡、模块解耦且易于并行开发，项目划分为以下 5 个独立模块，每人负责 1 个核心部分：

| 成员 / Member | 负责模块 / Role & Module | 核心任务 / Key Responsibilities | 交付物 / Deliverables |
| :--- | :--- | :--- | :--- |
| **成员 1**<br>Member 1 | **数据采集与金融特征工程**<br>Data Acquisition & Financial Feature Engineering | • 使用 `yfinance`/`akshare` 获取目标股票历史量价数据<br>• 清洗并对齐金融新闻时间戳（处理周末/盘后新闻对齐至下一交易日）<br>• 计算经典技术指标（MA、EMA、RSI、MACD、布林带、历史已实现波动率）与预测标签<br>• *Collect OHLCV data, align news timestamps to trading days, and engineer technical indicators & target labels.* | `data/raw/`<br>`src/data_pipeline.py`<br>`data/processed/market_features.csv` |
| **成员 2**<br>Member 2 | **金融文本情绪建模与衰减特征**<br>Financial NLP & Sentiment Decay Features | • 调用预训练模型 `FinBERT` 对每日新闻进行推理，输出正/负/中性情绪概率<br>• **实现创新点 1**：构建正负情绪分离通道与指数时间衰减特征（Sentiment Decay）<br>• 完成新闻情绪与市场波动的探索性数据分析（EDA）图表<br>• *Run FinBERT inference, implement asymmetric sentiment & exponential decay features, and produce sentiment EDA plots.* | `src/sentiment_extractor.py`<br>`data/processed/sentiment_features.csv`<br>`notebooks/sentiment_eda.ipynb` |
| **成员 3**<br>Member 3 | **深度学习模型与核心创新实现**<br>DL Architecture & Core Innovation | • 使用 PyTorch 搭建经典模型（MLP、Price-only LSTM、BiLSTM）<br>• **实现创新点 2**：设计并编码 **Dynamic Gated Multimodal Fusion** 与 **Temporal Attention** 模块<br>• 编写标准化的模型训练循环、损失函数（BCE/MSE）与早停机制<br>• *Implement baselines (MLP, LSTM), build BiLSTM + Gated Fusion + Temporal Attention in PyTorch, and write the training loop.* | `src/models/baselines.py`<br>`src/models/finsense_vol.py`<br>`src/train.py` |
| **成员 4**<br>Member 4 | **实验评估、消融研究与量化回测**<br>Experiments, Ablation Study & Backtesting | • 采用严格时间序列切分（防止未来函数/数据泄露）训练并调优各模型<br>• 设计**消融实验**（纯量价 vs. 简单拼接 vs. 门控融合+情绪衰减）对比指标<br>• 构建简易量化交易回测模块，计算年化收益、夏普比率、最大回撤与胜率<br>• *Run time-series split training, conduct ablation studies, and build a backtesting engine for Sharpe Ratio & Drawdown.* | `src/evaluate.py`<br>`src/backtest.py`<br>`results/ablation_table.csv`<br>`results/equity_curve.png` |
| **成员 5**<br>Member 5 | **可解释性可视化、演示原型与整合**<br>Explainability, Interactive Demo & Integration | • 提取并可视化 **Temporal Attention** 权重，结合典型财经事件进行案例分析<br>• 使用 **Streamlit** 搭建轻量级交互演示界面（支持切换股票、查看预测与回测结果）<br>• 负责 GitHub 仓库整合、最终课程报告撰写与答辩 PPT 制作<br>• *Visualize attention weights for case studies, build the Streamlit interactive demo, and lead repo integration, final report & slides.* | `app/streamlit_app.py`<br>`src/visualize_attention.py`<br>`docs/final_report.pdf`<br>`docs/presentation.pptx` |

### 模块间协作接口 | Module Interfaces
- **成员 1 → 成员 2**：提供按日期对齐的新闻原始文件 `aligned_news.csv`。
- **成员 1 & 2 → 成员 3 & 4**：提供按交易日索引对齐的 `market_features.csv` 与 `sentiment_features.csv`。
- **成员 3 → 成员 4 & 5**：提供训练好的模型权重 `checkpoints/best_model.pt` 及推理接口（返回预测值与注意力权重）。

---

## 6. 项目目录结构 | Project Structure

```text
finsense-vol/
├── data/
│   ├── raw/                     # 原始行情与新闻数据 / Raw market & news data
│   └── processed/               # 清洗后的特征文件 / Processed CSV features
├── notebooks/
│   └── sentiment_eda.ipynb      # 情绪数据探索分析 / Sentiment EDA
├── src/
│   ├── data_pipeline.py         # [Member 1] 数据获取与技术指标工程
│   ├── sentiment_extractor.py   # [Member 2] FinBERT 情绪提取与衰减特征
│   ├── models/
│   │   ├── baselines.py         # [Member 3] MLP / Price-only LSTM
│   │   └── finsense_vol.py      # [Member 3] BiLSTM + Gated Fusion + Attention
│   ├── train.py                 # [Member 3] 模型训练脚本
│   ├── evaluate.py              # [Member 4] 评估与消融实验
│   ├── backtest.py              # [Member 4] 量化回测引擎
│   └── visualize_attention.py   # [Member 5] 注意力机制可视化
├── app/
│   └── streamlit_app.py         # [Member 5] Streamlit 交互式演示应用
├── results/                     # 实验表格与可视化图表 / Metrics & figures
├── requirements.txt             # Python 依赖列表 / Dependencies
└── README.md                    # 项目说明文档 / Documentation
```

---

## 7. 评估指标与消融实验设计 | Evaluation & Ablation Design

### 评估指标 | Metrics
- **机器学习指标 (ML Metrics)**：
  - 涨跌方向预测 (Trend Classification)：Accuracy, Precision, Recall, F1-Score, ROC-AUC
  - 波动率预测 (Volatility Regression)：MSE, RMSE, MAE
- **金融量化指标 (FinTech Metrics)**：
  - 累计收益率 (Cumulative Return)、年化收益率 (Annualized Return)
  - 夏普比率 (Sharpe Ratio)、最大回撤 (Maximum Drawdown)、交易胜率 (Win Rate)

### 消融实验对照组 | Ablation Study Setup
1. **Baseline 1 (MLP)**：仅使用量价技术指标的多层感知机。
2. **Baseline 2 (LSTM-Price)**：仅使用量价技术指标的经典 LSTM 模型。
3. **Baseline 3 (BiLSTM-Concat)**：量价特征 + 当日情绪得分直接拼接。
4. **FinSense-Vol (Ours)**：量价特征 + 非对称衰减情绪特征 + 动态门控融合 + 时间注意力机制。

---

## 8. 建议进度计划（4周） | Suggested 4-Week Timeline

| 周次 / Week | 目标 / Milestone |
| :--- | :--- |
| **Week 1** | 确定目标股票池与时间区间；成员 1 完成数据采集与对齐；成员 2 跑通 FinBERT 推理脚本；成员 3 搭建代码骨架。 |
| **Week 2** | 成员 1 & 2 输出最终特征表；成员 3 完成 Baseline 与 FinSense-Vol 模型编码并跑通训练流程。 |
| **Week 3** | 成员 4 完成全量实验、消融对比与量化回测；成员 5 完成注意力权重可视化与 Streamlit 演示页面初版。 |
| **Week 4** | 全员汇总实验结论，完善 Streamlit Demo，撰写课程报告并排练最终答辩 PPT。 |

---

## 9. 快速开始 | Quick Start

To run the historical demonstration from the repository root, use Python 3.11 and the archived outputs supplied with the project.

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/streamlit_app.py
```

The full upstream workflow below also covers dataset preparation, training and evaluation.

```bash
# 1. 克隆仓库 / Clone repository
git clone <your-repo-url>
cd finsense-vol

# 2. 安装依赖 / Install dependencies
pip install -r requirements.txt

# 3. 数据准备与情绪提取 / Data preparation & sentiment extraction
python src/data_pipeline.py
python src/sentiment_extractor.py

# 4. 训练与评估模型 / Train & evaluate
python src/run_member4.py --epochs 50
# 已有本轮预测时可单独评估和回测
python src/evaluate.py
python src/backtest.py

# 5. 启动可视化演示 / Launch interactive demo
streamlit run app/streamlit_app.py
```

Member 4 的实验协议、时间边界修正、实际结果及 Member 5 对接说明见 [评估与回测交付文档](docs/member4_evaluation.md)。

扩展的多种子、跨时期实验可通过 `python src/run_robustness.py --resume` 复现，Phase 5 的英文接口与结果说明见 [English handover](docs/phase5_handover.md)。

审查修订后的默认协议为 `eligible_news_v2`。多模态模型的新闻数量来自 `sentiment_news_count`，MLP、LSTM 和严格 market-only 模型使用不含新闻特征的 22 维量价输入。默认输出为 `results/member4/review_v2/`，跨时期、多种子结果位于其 `robustness/` 子目录。演示请使用该目录的 `run_manifest.json` 和 `demo_manifest.json` 配对预测、注意力、门控和回测文件。旧实验保留在原目录，属于 `legacy_v1` 历史结果。详细变更见 [Review response and integration notes](docs/review_response.md)。
