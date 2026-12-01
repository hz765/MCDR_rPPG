# rPPG Comparison

本仓库整理 rPPG 比较项目的分析代码与实验协议。当前仅包含代码和协议文件，不包含原始/派生数据、模型、实验结果或图表。

## 目录

- `src/`：特征、信号处理、比较与评估实现
- `baselines/`：基线与方法对照实现
- `run_*.py`：实验运行入口
- `protocol_*.json`：实验设计与判定规则
- `requirements.txt`：主要 Python 依赖

## 运行条件

完整运行依赖本机准备的 `inputs/`、`reference_results/` 等数据文件；这些文件因隐私、授权和体量原因没有纳入仓库，且已由 `.gitignore` 排除。缺少这些文件时，运行入口无法完成实验。创建环境：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

数据源及其各自的署名、许可和派生数据共享条件仍然适用。请在获取并配置本地数据前核对对应数据集的条款；不要将数据或结果提交到本仓库。

## 源码与许可

本项目实现包含工程变体，不应被视为对原论文结果的完整复现。仓库不包含 `rPPG-Toolbox` 第三方源码。本仓库目前未指定代码许可；在公开发布前，应先确认代码权属并选择适用许可。
