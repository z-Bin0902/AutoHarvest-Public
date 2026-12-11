# 田间语义分割实验结果

四类区域依次为未收割作物、道路、已收区和不可通行区，作业边界从相邻语义区域的类别变化导出。下表给出北区 160 帧的三种子平均成绩，单位为百分数。完整训练使用 2411、7351 和 9817 三个种子，每个种子训练 80 轮。依据南区 370 帧整图四类 mIoU 锁定各自权重后统一评北区。

| 训练图数 | 方法 | 未收割作物 IoU | 道路 IoU | 已收区 IoU | 不可通行区 IoU | 整图 mIoU |
|---:|---|---:|---:|---:|---:|---:|
| 1,333 | 当前 RGB 与独立生成的前帧 RGB 概率 | 72.44 | 47.71 | 59.33 | 80.36 | 64.96 |
| 1,333 | 相同相机输入并加入当前实测雷达 | 73.16 | 49.04 | 59.92 | 78.52 | 65.16 |
| 1,361 | 更新标注后的像素前融合 | 71.97 | 50.70 | 58.48 | 79.57 | 65.18 |
| 1,361 | 中融合，投影后二维编码 | 74.32 | 48.20 | 60.73 | 79.17 | 65.60 |
| 1,361 | 中融合，车辆坐标系内三维邻域编码后投影 | 72.74 | 49.98 | 59.94 | 79.45 | 65.53 |

前两行固定了当前和前帧相机信息，用于估计增加当前实测雷达的影响。后三行沿用正式返标的数据版本。两个中融合方案都使用雷达。它们的道路 IoU 与整图 mIoU 体现了不同类别的变化。北区来自两段录包，独立新田块的泛化效果仍待验证。

## 查阅原表

- [同相机输入下增加雷达的三线表](experiments/R2_field_generalization_20261127/four_class_semantic_v1/camera_history_current_lidar80/%E8%AE%BA%E6%96%87%E4%B8%89%E7%BA%BF%E8%A1%A8.tex)
- [正式返标后的前融合与中融合](experiments/R2_field_generalization_20261127/four_class_semantic_v1/scan_vehicle_relabel80/%E5%8C%97%E5%8C%BA%E4%B8%89%E7%BA%BF%E8%A1%A8.tex)
- [中融合点云编码器三线表](experiments/R2_field_generalization_20261127/four_class_semantic_v1/vehicle_neighborhood_middle80/%E5%8C%97%E5%8C%BA%E4%B8%89%E7%BA%BF%E8%A1%A8.tex)
- [中融合点云编码器同种子逐类变化](experiments/R2_field_generalization_20261127/four_class_semantic_v1/vehicle_neighborhood_middle80/%E5%90%8C%E7%A7%8D%E5%AD%90%E9%80%90%E7%B1%BB%E5%8F%98%E5%8C%96.csv)
- [中融合点云编码器训练曲线](experiments/R2_field_generalization_20261127/four_class_semantic_v1/vehicle_neighborhood_middle80/%E4%B8%89%E7%A7%8D%E5%AD%90%E6%95%B4%E7%BD%91%E8%AE%AD%E7%BB%83%E6%9B%B2%E7%BA%BF.png)

## 训练记录与分项结果

| 实验目录 | CSV 表数 |
|---|---:|
| [boundary_label_ab](experiments/R2_field_generalization_20261127/boundary_label_ab) | 3 |
| [annotation_quality_control](experiments/R2_field_generalization_20261127/four_class_semantic_v1/annotation_quality_control) | 6 |
| [camera_history_current_lidar80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/camera_history_current_lidar80) | 14 |
| [clean_fusion_full80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/clean_fusion_full80) | 13 |
| [encoder_middle_fusion80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/encoder_middle_fusion80) | 14 |
| [history_depth_fusion80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/history_depth_fusion80) | 9 |
| [motion_semantic_prior80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/motion_semantic_prior80) | 22 |
| [pixel_early_fusion80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/pixel_early_fusion80) | 16 |
| [point_sampling_reliability80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/point_sampling_reliability80) | 14 |
| [scan_vehicle_relabel80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/scan_vehicle_relabel80) | 15 |
| [training80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/training80) | 39 |
| [vehicle_neighborhood_middle80](experiments/R2_field_generalization_20261127/four_class_semantic_v1/vehicle_neighborhood_middle80) | 7 |
| [vehicle_surface_probe](experiments/R2_field_generalization_20261127/four_class_semantic_v1/vehicle_surface_probe) | 21 |
| [南区逐录包指标.csv](experiments/R2_field_generalization_20261127/%E5%8D%97%E5%8C%BA%E9%80%90%E5%BD%95%E5%8C%85%E6%8C%87%E6%A0%87.csv) | 1 |
| [指标汇总.csv](experiments/R2_field_generalization_20261127/%E6%8C%87%E6%A0%87%E6%B1%87%E6%80%BB.csv) | 1 |
| [逐次训练指标.csv](experiments/R2_field_generalization_20261127/%E9%80%90%E6%AC%A1%E8%AE%AD%E7%BB%83%E6%8C%87%E6%A0%87.csv) | 1 |

[归档权重的大小、锁定轮次与 SHA-256 索引](%E6%A8%A1%E5%9E%8B%E6%9D%83%E9%87%8D%E7%B4%A2%E5%BC%95.csv)可用于核对本地模型。
