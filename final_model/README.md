# KG-LatentNet 最终版方法代码

锁定配置为 `delayed_duration_mse_1.2__0.4`。模型使用截至评估日的患者记录估计一次随访胸主动脉 TBR。包内包括训练代码、无标签推理接口、冻结图矩阵、三组通道字典和表格特征顺序。研究患者数据、训练患者衍生的锚定模型和原始检查点均保留在受控环境。

## 快速运行

在解压后的目录执行以下命令。建议使用 Python 3.10–3.12。随包示例在 CPU 上以 48 条合成训练记录拟合三个种子，对另外 12 条记录进行批量和单例预测，检查输出一致性及训练分位数边界。示例可用于核对安装和接口。

```sh
python -m pip install -r requirements.txt
python demo.py
```

## 使用已整理的研究数据

```python
import torch
from kg_latentnet import fit_model, predict_tbr

torch.set_num_threads(1)
model = fit_model(ds, raw, names, train_indices=train, fold=0)
prediction = predict_tbr(model, query_ds, query_raw, names)
```

`raw` 是行顺序与 `ds` 一致的未插补表格特征矩阵，`names` 为实际列名。训练与推理都要使用相同的预处理口径和列序。传入新的队列时，核对其实际名称与字典匹配。用 `feature_order()` 可读取冻结字典。以一个患者为一行，每个患者只属于一个外层测试折。`train_indices` 指向当前外层训练集，`fold` 为从 0 开始的原折号。按五折分别调用，留出患者仅用于评估。`model` 包含该折的完整训练状态，可在相同环境用 joblib 保存和读取可信来源的模型。

| 输入 | 形状与含义 |
|---|---|
| `static_features` | N × 47，原始数值，缺失用 NaN。 |
| `baseline_tbr_b` | N 或 N × 1，基线实测 TBR。 |
| `dynamic_features`、`dynamic_mask` | N × T × 31，按真实日期及原同日顺序排列的观测值和 0/1 掩码。无观测时用掩码 0。 |
| `treatment_features` | N × T × 7，原记录的治疗指示量。 |
| `delta_time` | N × T，首条记录为 0，后续为相邻日期之差（天数 / 30.4375），补齐槽位为 0。 |
| `time_to_endpoint` | N 或 N × 1，按照冻结数据口径的末次有效记录至指定评估日间隔，单位为月。 |
| `forecast_allowed` | N × T，0/1。记录日期达到已知基线 PET 与静态化验可用日期后才能作辅助预测起点。任一日期未知时为 0。 |
| `feature_names` | 含 static_features、dynamic_features、treatment_features 三个按列排列的真实名称列表。 |
| `endpoint_tbr_y`、`endpoint_window` | 仅拟合需要。分别为 N 或 N × 1 的连续随访 TBR 和长度 N 的原随访分层标签。 |
| `raw`、`names` | N × 468 的表格特征及列名。输入顺序见 assets/classical_tabular_dictionary.csv，未知量用 NaN。两套森林各在训练支持集拟合自己的中位数插补器。 |

最终输入包含独立的基线 TBR 和 10 项额外基线影像。队列中完全缺失的两项钙化字段 `颈动脉.2` 和 `头臂干、锁骨下动脉、主动脉弓，升主动脉.2` 已从两份输入字典移除。接口也接受按原列序生成的 49 列静态矩阵和 470 列表格矩阵，并忽略这两列的值。模型内部使用固定零位复现原编码器与森林的计算布局。

输入适配器须在构建纵向数组及表格汇总前截断评估日后的记录，并屏蔽明确晚于评估日的静态化验。对于原始研究，输入来自工程的 `current_inputs.load_shared_data` 与 `restrict_auxiliary`，分折来自原始患者 ID 清单。此包的训练入口从已经完成上述日期对齐的数组开始。没有纵向记录的患者至少保留一个掩码全零的时间槽。

## 源码导航

| 文件 | 对应方法 |
|---|---|
| `kg_latentnet/method.py` | 拟合、从三个原始编码器检查点复用权重、无标签推理，及通道顺序检查。 |
| `inputs.py`、`anchors.py`、`kernel.py`、`clinical_calibration.py` | 训练折预处理、临床与两套森林锚定、交叉拟合。 |
| `encoder.py`、`training.py` | 知识先验、短期与延迟状态的解析演化、辅助任务、终点对齐和读出惩罚选择。 |
| `design.py`、`residual_head.py`、`readout.py` | 轨迹与间隔特征、训练残差拟合、三个种子的聚合及最终限幅。 |
| `kg_latentnet/assets/` | 两个部署先验矩阵与输入字典。矩阵的行是来源，列是接受消息的生理节点。 |

实现提取自原工程的 `method_redesign_20261103`、`endpoint_alignment_20261103`、`endpoint_drift_loss_calibration_20261106` 及 `reviewer1_2_final_cost_learning` 等模块。最终部署采用原 CPU 部署实现，固定四个读出及其组合，无需读取历史候选筛选目录。若在原环境复用编码器，可按种子顺序向 `fit_model(..., checkpoints=[ck0, ck1, ck2])` 传入同折可信检查点。此路径仍在训练折上拟合锚定与读出。
