# Member 2 — 执行 SPEC（本次实际运行指令）

目标：复核原 Prediction Analysis，向成员3提供统一建模口径，与分类模型公平比较，输出成员2的最终材料。不强求提升，不扩大模型数量。按 S1→S7 运行 Notebook；任何断言失败停止，不修改数据凑结果。

| SPEC | 给执行者的指令 | 必须通过的检查 | 输出 |
|---|---|---|---|
| S1 | 读取已重建请求数据；只保留请求编号、GEOID、目标、提交时特征及3个ACS比例；核对源数据、199区和分类数量 | 16032条；199个区；三类7531/8191/310；ID唯一；等待非负；11位GEOID；各区各类计数、均值与成员4表相符 | data/model_input.csv, data_audit.json |
| S2 | 使用原PPT重建的随机划分（80/20, seed42），保留原始行顺序；在训练集内5折KFold（shuffle=True, seed42）；固定每个请求的编号、集合、折号及顺序 | 12825/3207；测试三类1496/1650/61；测试与训练无交叉；每条训练请求恰好出现在一个验证折；与上次参考实验split逐ID一致 | splits.csv, fold_counts.csv |
| S3 | 固定8个特征、目标log1p(wait_days)；分类独热、数值中位数填补与标准化均在每个训练折拟合；预测截断非负后expm1。提供公共评价函数 | 禁止关闭时间、逾期、全年汇总、GEOID进入特征；通过人工构造小例子检查RMSE/MAE/残差 | common.py |
| S4 | 重跑原3模型（Ridge alpha=100、RF 300棵/深度10/叶子5/max_features=.5、HGB lr=.03/depth6/leaf100/iter300），另加全局log均值、按类型log均值、按类型天数中位数基线；按固定5折算训练及验证指标；不重新穷举旧网格 | 全部同一验证折；每个模型每个训练ID仅有一个OOF预测；原RF/Ridge/HGB结果与原PPT核对，差异如实记录 | cv_folds.csv, cv_summary.csv, oof_predictions.csv |
| S5 | 为成员3提供公共代码和参考分类RF：Pothole/BGE分别拟合，与统一RF使用完全相同300棵树等参数；City复用统一模型预测。按相同折比较；对RF及分类RF补充按GEOID分组5折（只用训练集） | City的两套预测逐条相同；分类模型和统一模型每折ID一致；跨区折GEOID无重叠 | paired_comparison.csv, cv_by_type.csv, group_cv.csv |
| S6 | 只依据训练CV Log RMSE选择；若更简单的候选模型在最低均值+1标准误内，选更简单的模型（基线→Ridge→统一RF→HGB→分类RF，复杂度顺序为本次约定）。在原已查看的测试集仅报告选定模型、预先指定的统一/分类RF和基线作为诊断；不得按test换模型 | 逐条预测ID与测试一致；总体误差按请求计算而非平均类型；保留log与天数指标，注明测试已查看、无独立盲测 | selection.json, test_metrics.csv, test_predictions.csv |
| S7 | 用实际运行输出生成表图、2页英文PPT、中文说明、成员3交接说明与个人AI声明模板；独立重算指标检查 | 所有数值来自CSV；Notebook实际执行有输出；代码、图表、数据一致；个人声明须本人核实补充 | notebook, slides, README, handoff, checks |

限制：原模型Notebook、原split文件未提供；重建参考split与原PPT数量相同，但不能证明原ID完全相同。已知原模型结果与本次复核的对数误差接近。固定原PPT参数，不声称重新完成原始全网格调参。按请求随机划分只检验同年类似请求；按社区分组是补充验证，不代表未来预测。2020–2024 ACS的发布时间对历史部署有影响；这里是事后研究。课程要求个人能够解释代码与结果，实际提交前须亲自复核并如实披露AI使用。

## S8 — ACS availability and final verification (added after leakage audit)
- Treat the main eight-feature model as retrospective. Census Bureau release date for the 2020–2024 ACS five-year estimates: January 29, 2026, after all 2025 filing dates. Source: https://www.census.gov/programs-surveys/acs/news/updates/2026.html
- Refit Ridge, pooled RF, HGB and type-specific RF using only the five filing-time fields, on the identical training folds with fixed parameters; include the type-day-median baseline. Fit encoders only on the current training fold. No further test-set selection. Produce `results/no_acs_cv_folds.csv` and `results/no_acs_cv_summary.csv`.
- Validate fold IDs, all per-type saved prediction metrics, and sensitivity means/SDs with `verify_final.py`. The no-ACS experiment still uses a same-year random split, so it is not prospective validation. Do not label the model as deployment-ready or claim causal effects.
- The final notebook defaults to refitting from the verified bundled model input; the previously verified source reconstruction is optional (`RUN_SOURCE_REBUILD=1` with source archives). Keep the original execution logs and distinguish AI assistance from student review.
