# 图 1　水平镜像与候选排序

[研究记录](README.md) · [五音节干扰句](controls/) · [两种句尾](MIRROR.md) · [复算脚本](orientation.py) · [图形生成](plot_orientation.py)

![两个片段中，每个处理设置在原方向和水平翻转后的配对 CTC 对数分差。](assets/paired.png)

## 配对方法

在每一对内固定模型、上下文、采样偏移、裁剪和时间边界，只改变输入画面的左右方向。图中使用原定边界。对给定输入 $X$，定义两句的分差

$$
\Delta(X) = \log P_{\mathrm{CTC}}(s_1\mid X) - \log P_{\mathrm{CTC}}(s_2\mid X)
$$

其中 $s_1$、$s_2$ 是下表中两句的无调拼音序列。分差为正代表第一句得分高。每个点的横坐标取自原方向，纵坐标取自镜像。若横纵坐标异号，两种方向下的优胜句不同。虚线代表两种方向下的分差相等。点重叠时保留实际位置，不添加随机抖动。

| 图 | 录屏区间（秒） | 第一句 | 第二句 | 成对设置 |
| --- | --- | --- | --- | ---: |
| A | 66.176–66.738 | 我家五斤半 | 我吓唬你吗 | 24 |
| B | 59.975–61.238 | 我让你别再给我傻乐 | 我让你别再给我嫌小 | 66 |

## 分方向计数

| 图 | 两次均选第一句 | 第一句转第二句 | 第二句转第一句 | 两次均选第二句 |
| --- | ---: | ---: | ---: | ---: |
| A | 12 | 1 | 9 | 2 |
| B | 12 | 51 | 0 | 3 |

A 图中，原方向有 13 组更偏向「我家五斤半」，镜像有 21 组。合并两个方向得到正文里的 **34 / 48**。另一个问题是，有多少组在翻转前后改变了选择。两种方向的转变都要算，所以是 **10 / 24**。两项计数解答的问题不同。

B 图中，原方向有 63 组更偏向「傻乐」，镜像后有 12 组。所有改变排序的配对都从「傻乐」转向「嫌小」。两幅图均无平局。

本图是事后分析。两段录像的取样设置、模型范围和候选文本不同。图中变化只描述这两处片段，不能据此估计其他说话人、其他句子或不同拍摄角度下的表现。

## 导出与重绘

从仓库根目录运行以下命令。第一条命令只需要主环境的 NumPy，打印统计并将逐对分差写入新文件。绘图另需 Pillow 和支持简体中文的本地字体。若使用字体集合，可传入相应的 `--index`。

~~~sh
python orientation.py --csv margins.csv
python -m pip install Pillow
python plot_orientation.py --font /path/to/font.ttf --output orientation.png
~~~

导出文件每行对应一个点。字段 `original` 和 `reflected` 使用自然对数。字段 `setting` 按竖线分隔配对键。A 图为 [stretch、crop、encoder、offset_ms](controls/views.csv)，B 图为 [group、scale、speed、model、offset_ms](data/views.csv)。校验两组配对及排序方向可运行 `python -m unittest discover -s tests -p 'test_orientation.py' -v`。
