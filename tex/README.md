# 大模型训练中的尺度与超参数迁移

在解压后的根目录运行 `latexmk -xelatex main.tex`，或连续运行三次 `xelatex main.tex`。使用完整 TeX Live（含 ctex、Fandol、tcolorbox、pgfplots）。所有图片已打包，无需联网、Python 或其他课程材料。模板文件为原版 preamble_2026.tex，当前讲义的右页眉在 main.tex 内指定。

- sections 目录按正文分部组织，transfer.tex 调入 moments.tex。
- figures 中 tp01 至 tp13 为图解原有的绘图区，tp4 为 Tensor Programs V 的论文图 4。来源与原图号见图注及附录。请保留原论文署名及图号。
- 双击 muP-Lab.html 即可离线改变宽度与输入相似度。
- python scripts/transfer.py 计算算例中的候选学习率、初始化倍率和 WSD 衰减，使用 Python 3.10 或更高版本。
- 安装 numpy 和 matplotlib 后，python scripts/checks.py 运行小型实验和恒等式检查，python scripts/analytic.py 绘制解析曲线。运行会更新对应的 PNG，无需手动移动。两者不重新生成已附带的论文图和图解。
- 正文训练循环为教学伪代码。附带程序不启动真实大模型训练。
- python scripts/verify.py 复核手算、有限差分、三层线性网络的单独与联合更新、读出乘子等价性、WSD 和各参数组的换算。默认配置通过 126 项数值断言，其中包括不同宽度、深度和参数组的重复检验。
- scripts/transfer.py 中 Plan 的 hidden_lr、input_lr、output_lr、norm_lr 是各自在基准 B 上选定的峰值。hidden_wd、input_wd、output_wd 分组传入，免衰减时填 0。归一化组默认免衰减。在支路内部的归一化组使用支路深度倍率，最终归一化不变。
- python scripts/tricks.py 复算新增的区间迭代、谱约束、注意力分数界、特殊参数更新与调度例子，重绘四张图。
- python scripts/extensions.py 复核新增的课堂例子，生成 lengthlab、tyinglab、rareword、batchlaw 四幅插图。所有插图均为随附公式的数值结果或附有出处的图解与论文图。
- python scripts/inner_product.py 复现贯穿注意力、极值、特征更新和绑权读出的同一组四维向量，完整枚举严格反超与并列情况。
- python scripts/world.py 复算第 7、32、36、50、62、90、93 页的七道补充题。作者链接指向思路来源，数值和向量按本讲义设定。
- sections/superposition.tex 是共享词表与低频词之间的特征叠加小节。运行 python scripts/superposition.py 可复现六幅图和全部二值输入的损失枚举，使用 NumPy 和 Matplotlib。这里的几何构造没有训练过程。

## 两个神经元的训练实验（第 128–133 页）
已提供两组训练快照与所有配图。使用 Python 3.11+，本次 NumPy 2.3.5、Matplotlib 3.10.8。解压后在根目录运行以下命令可从已有快照复算统计、验证损失和六幅图。无需 GPU。

    python scripts/analyze_geometry.py
    python scripts/plot_geometry.py

需要从随机起点重跑时，先运行下列两条命令，再运行上面的分析和绘图。训练会覆盖同名快照，建议保留原压缩包。不同 NumPy 和 BLAS 环境可能导致个别轨迹分叉。

    python scripts/train_geometry.py
    python scripts/train_binary.py

- data/geometry.npz 和 data/binary.npz 的 A 数组按种子 0–31、快照、出现率、参数行、特征排列。前两行是 W，第三行是 b。steps 和 P 给出快照步数和出现率。二值脚本消耗相同随机数以对齐两组掩码。
- data/geometry.csv 记录 1024 个终点、有效列数、最大角度偏差及列长变异系数。polygon_or_0 为 0 表示其他。少于两列时角度和变异系数仅为占位值。
- data/loss_p60.csv 每行对应一个种子，每列为一个快照。验证集用独立种子 2026 生成，均匀强度，p=0.6，所有模型共用。绘图程序还对共享权重和偏置的全部 15 个导数做中心差分检查。

## 三维至六维的几何与优化器对照

sections/poly.tex 使用独立的 NumPy 实验。源码包已含全部图和快照，正常编译不需要运行实验。建议将 OPENBLAS_NUM_THREADS 设为 1。训练脚本使用七个进程。由根目录运行以下脚本可从现有权重复核。

    python scripts/analyze_poly.py
    python scripts/poly_summary.py
    python scripts/plot_poly.py

如要重新训练，先运行下面三条，再做上述分析。重新训练会覆盖快照。数值库版本可能影响少数临界结果。

    python scripts/train_poly.py
    python scripts/dense_poly.py
    python scripts/sum_poly.py

- data/pD_N.npz 对应九组独立特征任务，dense3_4.npz 为更稠密的补充实验，sumD_N.npz 为三组总强度归一化实验。D 为隐藏维度，N 为特征数。共 13 组，每组 12 个种子、3 种方法、4 档出现率，合计 1872 条训练轨迹。同一种子内配对，不视为独立重复。
- A 的各轴为种子、步数快照、优化器、出现率、参数行、输入特征。方法顺序为 Adam、Muon、Matched，最后一行为偏置。steps 和 P 存实际步数和出现率。每档运行 3000 步，batch 128。浮点 SVD 截断阈值为最大奇异值的 1e-12 倍。Matched 用当前位置的 Adam 矩阵更新范数除以 sqrt(D) 给极因子定标。偏置始终由 Adam 更新。
- poly.csv 给出主实验验证损失、余弦匹配、列长和参与率（rank 列），未设置目标多面体时 match 留空。poly_extra.csv 给出两组补充设置的几何指标。验证集每组每档使用 16384 个样本，与训练独立。误差按特征平均。二维的五特征实验使用总误差，不能混用。

## 两个独立的 Colab 入口

- 第 71–73 页打开 colab/feature_learning.ipynb，CPU 即可，直接运行全部单元。拖动步数，再换神经元。三组都从同一初始有效核和零预测出发。脚本版用 python scripts/feature_lab.py，输出 data/feature_learning.csv、feature_seed0.npz 与四张图。CSV 中 lazy 为 p=1/2，feature 为 p=1，NTK 没有可测量的隐藏激活。快照下标从 0 开始，课堂神经元编号从 1 开始。
- 第 101–103 页打开 colab/width_course.ipynb，用 GPU。class 对应完整 720 次，demo 只作演示。已有 T4 记录位于 data/gpu_*.csv 和 gpu_config.json。仅复查结果与重绘四幅图，运行 python scripts/lecture_figures.py 即可，无须重新训练。

## 课堂投影与手算
请使用仓库根目录的 Scale-Classroom.html（在仓库根目录运行 `python3 restore.py` 还原）。原版课堂演示和选讲安排保存在原始 TeX 压缩包内。
- 两张卡片的核心页为第 46、61、69、78–79、86 页。运行 python scripts/cards.py 核对三层梯度、初始切线核、两种读出和优化器乘子。
- 运行 python scripts/replay.py 可从随附数据重建网页。第六幕复算种子 0 的 201 个时刻，权重显示精度 0.0001，切片为 x2=0。第八幕按 720 次 T4 实测分组，第十幕使用 32 个种子各自的 12 个时刻。页面模板在 scripts/classroom.src。教师页与学生纸可在 T 菜单下打印。
