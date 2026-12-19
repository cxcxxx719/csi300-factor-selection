# 沪深300五因子主动量化策略

本仓库按项目实际研究阶段整理，包含数据采集与整理、因子构建、回测、归因及绘图源码。环境依赖见 `requirements.txt`。历史财务采集脚本使用 Windows 平台的文件锁。

## 1 数据采集与整理

- `csi300_data/run_pipeline.py` 调用历史成分采集、指数公告核验、价量整理和数据审计模块。`prepare_prices.py` 按已有课程行情与 BaoStock 数据合并复权及交易状态。本阶段需要课程行情和历史成分重建记录等项目输入。
- `csi300_data/collect_financials.py` 采集原财务因子字段，`prepare_financials.py` 整理最初的财务归档。`unified_fundamental_download.py` 在已有任务库基础上补充财务和估值数据，`finish_unified_quality.py` 整理与校验补充数据。
- `output/final_report_delivery/code/query_sources.py` 支持单独查询 BaoStock 行情、复权因子、交易日历和成分信息。运行 `python output/final_report_delivery/code/query_sources.py --help` 可查看范围与字段。全股票查询和公告复核依赖既有成分清单与公告索引。
- `output/benchmark_total_return/fetch_csindex.py` 下载中证指数 000300 和 H00300 行情，随后运行 `align_index.py` 对齐全收益指数的开盘基准。

## 2 因子、组合和回测

下列脚本位于 `new_factor_research/` 的相应阶段目录，按顺序执行。运行前在阶段目录下创建脚本所用的 `data/staging`、`results` 及其子目录。数据约定见 `20261217_15factor_screen` 阶段的 `code/inputs.py`。

| 阶段目录后缀 | 顺序 |
| --- | --- |
| `15factor_screen` | `inputs.py` → `diagnostics.py` → `books.py` → `publish.py` |
| `15factor_fixed_round2` | `run_round2.py` → `publish.py` |
| `dynamic_round3` | `run_round3.py` |
| `final_historical_replay` | `build_formal.py` |
| `all_five_factor_rotation` | `all_five.py` |
| `final_all_five_w1_handoff` | `core.py` → `audit.py` → `risk_analysis.py` → `attribution.py` → `publish.py` |
| `course_report` | `course_evidence.py` → `figures.py` → `supplemental_figures.py` |

## 3 历史数据口径

研究阶段使用 `output/final_report_delivery/data/snapshot/` 的历史生效成分、交易日历、证券主表、价量和旧财务归档，使用 `csi300_data/financial_data/unified_download/results/` 的新增财务字段。沪市 PE TTM 与市值交叉核验使用课程数据 `code/data/`。行业归因还需历史分类核验截面，冻结账本比对需原实验的月收益参考账本。上述项目输入的路径以各脚本为准。

接口下载获取的是供应商当时可提供的数据版本。报告中的精确数值以研究时留存的点时快照及核验记录为准。仅重新下载原始行情和财报，仍需完成历史成分生效、财报披露日及复权异常核验等整理步骤。季度评分回放按 `all_five.py` 中的实际权重扰动实现。
