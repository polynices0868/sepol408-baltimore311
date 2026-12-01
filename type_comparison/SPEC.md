# Member 3 — 执行 SPEC（本次实际运行指令）

目标：在成员2的共同口径下，检验"按维修类型分别建模"能否改善预测；如实报告，不强求提升，不调参。任何断言失败即停止，不修改数据凑结果。

| SPEC | 给执行者的指令 | 必须通过的检查 | 输出 |
|---|---|---|---|
| M3-S1 | 原样使用成员2的 `common.py`、`data/model_input.csv`、`data/splits.csv`；不改动、不重新划分 | `load_data` 断言（16,032 条、199 区、三类 7,531/8,191/310、ID 唯一、等待非负）；`make_splits` 与参考划分逐 ID 一致；与 `splits.csv` 完全一致；`evaluate` 手算小例子通过 | — |
| M3-S2 | 统一 RF：8 特征、`common.PARAMS['Pooled RF']`。分类 RF：Pothole、BGE 只用本类训练行拟合，去掉常量"类型"列（7 特征），参数相同；City 逐条沿用统一 RF 预测。不调参 | City 两套预测逐条相同；Pothole/BGE 预测确实不同；预处理在训练折内拟合 | `type_models.py` |
| M3-S3 | 固定 5 折上逐折拟合两种设计，记录整体与分类型验证指标、训练折拟合误差，并做逐折配对差值 | 每条训练请求恰好一个 OOF 预测，折号与 `splits.csv` 一致；整体 RMSE 按请求计算 | `cv_folds_member3.csv`, `cv_by_type_fold.csv`, `cv_paired_*.csv`, `cv_summary_by_type_member3.csv`, `oof_predictions_wide.csv` |
| M3-S4 | 只依据训练 CV log RMSE（各折均值）选择；若更简单的统一 RF 的均值不超过"最低均值 + 1 SE"，则保留统一 RF（SE = 最低均值模型的各折样本 SD ÷ √5） | 规则与成员2 `selection.json` 一致；不看测试集选模型 | `selection_member3.json` |
| M3-S5 | 在全部训练集上拟合，对已查看的测试集出逐条预测与分类型指标，仅作诊断 | 测试 ID 与 `splits.csv` 一致、无重复 | `test_predictions_wide.csv`, `test_metrics_member3.csv` |
| M3-S6 | 独立核对：由逐条预测重算全部汇总；与成员2参考结果（逐折、分类型、测试、逐条预测）比对，容差 1e-9 | `verification_member3.json` 状态 PASS | `verify_member3.py` |
| M3-S7 | 所有图表与幻灯片数字从结果 CSV 读取生成；2 页英文 PPT + 讲稿；中文 README/交接；AI 声明草稿；空目录干净重跑并逐值比对 | PPT 通过结构校验并目视检查无溢出；干净重跑结果一致 | figures/, `Member3_slides.pptx`, `speaker_notes.md`, `Member3.ipynb`, audit/ |

学生决定（本人确认）：完全不调参；不写 Word 报告，只写 README 和中文交接说明。

限制：只比较一种拆分方式；City 不单独建模；随机划分不是前瞻验证；ACS 为回顾性特征；测试集已被查看；按社区分组和去 ACS 的稳健性结果引用自成员2，未重跑。
