# 报告资产登记

报告资产统一放在本目录。每项资产必须能追溯到数据文件、脚本输出或真实界面截图。

| 文件 | 内容 | 来源 | 生成方式 |
| --- | --- | --- | --- |
| `system_flow.png` | 系统总体流程图 | 执行方案与当前源码任务 | `report/build_report.py` 生成 |
| `ckplus_emotion_counts.png` | CK+ 七类序列数量 | `CK+/data/Emotion_labels.zip`；类别编号依据 CK+ 原始论文 | `report/build_report.py` 从压缩包只读统计后生成 |
| `first_ckplus_pipeline.png` | 首图人脸框、68 点与对齐结果 | `experiments/results/first_ckplus_image/` 中的三张真实输出 | `report/build_report.py` 组合，不改变像素内容 |
| `classifier_confusion_matrix.png` | 第二轮当前模型七类测试混淆矩阵 | `experiments/results/classifier/current_model_metrics.json` | `report/build_report.py` 读取矩阵后绘制 |
| `intensity_spearman_distribution.png` | 35 条测试序列的 Spearman 分布 | `experiments/results/intensity/sequence_metrics.csv` | `report/build_report.py` 排序后绘制 |
| `temporal_ablation.png` | 固定预测、平滑、个人基线和门控对比 | `experiments/results/temporal_ablation/temporal_ablation.json` | `report/build_report.py` 读取四种变体后绘制 |

后续新增图片时，应同时记录原始输入、生成脚本、生成日期和对应报告章节。网页截图必须是真实运行界面，不得用示意图代替结果截图。
