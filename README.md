# 大模型训练中的尺度与超参数迁移

从一份 512 维、12 层的 AdamW 配置出发，逐步迁移到 4096 维、48 层的 Muon 模型。贯穿全课的问题是，同一条输入经过一层，训练一步后应该改变多少？

**[下载完整仓库 ZIP](https://github.com/kelvinfkr/mup_lecture/archive/refs/heads/main.zip)** · [按小于 1 MB 的分卷下载](parts/)

## 下载后打开

1. 解压仓库 ZIP。在根目录运行 `python3 restore.py`（Windows 可用 `py restore.py`），即可在同一目录还原四份文件。只用 Python 标准库，离线运行并逐个检查 SHA-256。
2. 也可直接在浏览器打开本地 [parts/Merge.html](parts/Merge.html)，用选择文件按钮选中 `parts` 下的全部分卷，或只选一组。各组独立，文件顺序不限。
3. 双击还原出的 **Scale-Classroom.html** 开始上课。纸质讲义可直接下载 [Optimizers-2026-Scale.pdf](Optimizers-2026-Scale.pdf)，编辑讲义直接进入 [tex](tex/) 目录。

## 课堂材料

| 文件 | 用途 |
| --- | --- |
| [Scale-Classroom.html](parts/#h--html-课件--23-份) | 139 个问题，417 步手动演示，含讲师侧栏、双屏投影和讲义 |
| [Optimizers-2026-Scale.pdf](Optimizers-2026-Scale.pdf) | 149 页完整讲义，含推导、手算、实验与参考文献 |
| [Scale-Classroom-Guide.pdf](parts/#g--逐步投影版--39-份) | 417 页逐步投影版，带章节和问题书签 |
| [Optimizers-2026-Scale-TeX.zip](parts/#t--tex-源码--17-份) | 原始源码包，保留全部附带材料。授课请使用仓库根目录的新版 HTML |
| [tex/main.tex](tex/main.tex) | 可直接编辑的讲义入口，模板与图片在同一目录 |
| [tex/colab](tex/colab/) | 宽度迁移与特征学习实验 |
| [tex/muP-Lab.html](tex/muP-Lab.html) | 宽度与样本相似度互动实验 |

按空格或右方向键推进，左方向键后退，G 打开目录，M 跳到 AdamW 转 Muon 的参数组，H 打开讲义，D 切换扩展页，P 使用画笔，F 全屏。

![课堂画面预览](Scale-Classroom-Preview.jpg)

## 主线导航

| 问题 | 主题 |
| --- | --- |
| 1–23 | AdamW 迁移到 Muon，动量、谱归一化、衰减与代码换算 |
| 24–32 | 从更新到权重谱，谱约束与曲率 |
| 33–46 | 注意力分数、极值与 QK-Clip |
| 47–80 | Tensor Programs、转置复用、特征学习与冻结 NTK |
| 81–101 | μP、分层学习率与宽度迁移实验 |
| 102–114 | 深度、WSD、批量和联合迁移 |
| 115–133 | 特征叠加、正多边形与多面体 |
| 134–139 | 课堂验算 |

## 编译与复现

在完整 TeX Live 环境中运行以下命令。讲义使用 XeLaTeX，配图已随源码提供。

```sh
cd tex
latexmk -xelatex main.tex
python3 scripts/verify.py
```

详见[实验说明](tex/README.md)。论文图来源见讲义图注与附录。
