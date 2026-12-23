# 判据诊断汇总修正

原始压缩包保存在上一级 criterion_N500_R5_original.zip，未改动。原始判据曲线和80个高精度任务均复用，无新增拟合。

原网格有不等距位置，但原峰值函数使用等距插值公式。修正采用实际横坐标的三点二次插值，影响4个峰值，逐项记录在 audit.json。高精度复核网格等距，复核数字和预设选中数据集均未改变。

解压原包后可运行：
python recompute_peaks.py /path/to/criterion_N500_R5 /path/to/corrected
python plot_corrected.py /path/to/criterion_N500_R5 /path/to/corrected/audit.json /path/to/fig1_criterion_rays

依赖 numpy、matplotlib。审计脚本核对原包清单哈希、10个数据集记录、80个任务文件、重新计算后的选中数据集及jackknife稳定性检查。本轮没有重新运行数据生成器和积分计算，因此患者级数据哈希是原运行记录，不构成独立重建验证。

原包内报告和汇总表保留原始值供追溯。论文采用本目录的修正结果，不采用原包中的错误峰值汇总。
