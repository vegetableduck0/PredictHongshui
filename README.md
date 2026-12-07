# 青河流域洪水预报系统

## 1. 项目简介

本项目面向课程虚拟的青河流域（面积 2000 km²、时段长 6 h），实现基于新安江模型的洪水预报与评定流程。系统由六站降雨和蒸发皿资料驱动，依次完成三层蒸散发、蓄满产流、三水源划分、线性水库汇流与马斯京根河道演算，并提供：

- event1～event3 的分阶段自动率定、率定轨迹和过程线；
- event4 的独立检验、精度评定和三水源图；
- 16 参数单变量 ±10% 敏感性分析；
- 水量平衡、数据校验、模型边界和四场精度回归测试；
- Markdown / Word 实践报告、逐项验收记录及真实 pytest 输出。

项目由 **杨健 2406010222（一人完成）** 完成。

## 2. Python 环境

本次复现环境为 **Python 3.13.2（64 位）**，依赖版本固定于 `requirements.txt`：NumPy 2.4.3、pandas 3.0.1、Matplotlib 3.11.2、SciPy 1.17.1、pytest 9.2.0。

以下命令均可在 Windows PowerShell 中执行。先进入项目根目录，再创建并激活虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

如使用已有且已安装依赖的 Python 环境，可直接执行下一节命令。

## 3. 全流程复现

必须按以下顺序运行。率定会重建既定参数与率定期产物；独立检验只读取已固定的率定参数；敏感性分析是事后诊断，不回写参数。

```powershell
python scripts/run_calibration.py
python scripts/run_validation.py
python scripts/run_sensitivity.py
python -m pytest tests/ -q
```

固定主随机种子为 **2026**。本次完整率定执行 1632 次目标函数评估，对应 4896 场正向模拟。输出采用项目相对路径，无需配置桌面路径。

本次交付复核中，pytest 命令退出码为 0，实际结果为 **40 passed, 1 warning in 5.36s**；警告来自第三方 `anyio` 插件的 pytest 10 弃用提示，不影响本次测试结果。完整标准输出和警告见 [`outputs/report/pytest_output.txt`](outputs/report/pytest_output.txt)。

## 4. 目录说明

```text
qinghe_flood_forecast/
├── config/
│   ├── basin_info.csv             # 流域常量与六站泰森权重
│   ├── params_initial.csv         # 16 参数初值和物理范围
│   └── params_calibrated.csv      # 率定参数及上下限
├── data/
│   ├── events_index.csv           # 四场用途、时间窗和初始状态
│   └── events/                    # event1～event4 输入过程
├── src/
│   ├── data_loader.py             # 数据读取、校验和面雨量复算
│   ├── evapotranspiration.py      # 三层蒸散发
│   ├── runoff.py                  # 蓄满产流
│   ├── source_split.py            # 三水源划分
│   ├── routing.py                 # 线性水库与马斯京根演算
│   ├── model.py                   # 正向模拟编排
│   ├── calibration.py             # 分阶段差分进化率定
│   ├── evaluation.py              # DC、RMSE、洪峰和总量指标
│   ├── sensitivity.py             # 单参数扰动分析
│   └── plotting.py                # 学术风格图件
├── scripts/                       # 率定、检验、敏感性三个入口
├── tests/                         # 单元、集成、守恒与回归测试
└── outputs/
    ├── figures/                   # 过程线、三水源、轨迹和龙卷风图
    ├── metrics/                   # CSV、JSON、NPZ 指标与轨迹
    └── report/                    # 报告、验收记录、pytest 原始输出
```

## 5. 交付产物

- [率定参数](config/params_calibrated.csv)与[率定汇总](outputs/metrics/calibration_summary.json)
- [率定期指标](outputs/metrics/calibration_metrics.csv)、[完整率定轨迹](outputs/metrics/calibration_trace.csv)
- [独立检验指标](outputs/metrics/validation_metrics.csv)与[检验过程数据](outputs/metrics/validation_result.npz)
- [敏感性逐方向结果](outputs/metrics/sensitivity.csv)与[异参同效候选表](outputs/metrics/equifinality_candidates.csv)
- [四场水量平衡复算表](outputs/metrics/water_balance.csv)
- [过程线及分析图](outputs/figures/)
- 青河流域洪水预报实践报告：[Markdown](outputs/report/青河流域洪水预报实践报告.md) / [Word](outputs/report/青河流域洪水预报实践报告.docx)
- [验收记录](outputs/report/验收记录.md)与[pytest 原始输出](outputs/report/pytest_output.txt)

## 6. event4 防泄露纪律

1. **率定隔离**：`run_calibration.py` 只加载 event1、event2、event3，目标函数仅为三场平均 DC；event4 不参与搜索、选参或阈值确认。
2. **先定参、后检验**：`run_validation.py` 先读取 `params_calibrated.csv`，再加载 event4 并做一次正向模拟；该入口不调用率定、不修改参数。
3. **禁止回调**：不得依据 event4 的 DC、洪峰、峰现时间或总量误差调整参数后再次宣称其为独立检验。若参数变化，必须重新划分独立数据。
4. **诊断与检验分离**：敏感性脚本虽计算四场响应，但仅用于率定后诊断，不向参数文件回写；测试中的 event4 仅作验收和回归，不作优化输入。

## 7. 当前核心指标

### 率定期（event1～event3）

| 指标 | event1 | event2 | event3 | 三场平均 |
|---|---:|---:|---:|---:|
| DC | 0.9452026673 | 0.9565766366 | 0.9297425972 | **0.9438406337** |
| RMSE（m³/s） | 17.577269 | 47.531475 | 48.609666 | **37.906137** |
| 总量相对误差 | -21.928630% | -18.077939% | -26.371689% | — |

### 独立检验（event4）

| 指标 | 结果 |
|---|---:|
| DC / 精度等级 | **0.9599663081 / 甲级（按 PRD 的 DC 分级口径）** |
| RMSE | **22.776087 m³/s** |
| 实测峰 / 模拟峰 | 403.0 / 393.940048 m³/s |
| 洪峰相对误差 | -2.248127% |
| 实测 / 模拟峰现时段 | 第 13 / 第 14 时段（滞后 1 时段，即 6 h） |
| 实测 / 模拟径流深 | 30.595320 / 24.785518 mm |
| 总量相对误差 | -18.989184% |

四场按实际输出口径复算的水量平衡残差均小于 `1e-6 × ΣP`。高 DC 并不意味着无系统偏差：率定三场总量也低估约 18%～26%，event4 总量同样偏小；详见实践报告第 5、9、10 章。当前结果保留这一局限，不以总量指标替换或修饰既定率定结果。
