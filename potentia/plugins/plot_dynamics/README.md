## 使用说明

### 安装依赖
确保已安装：
- numpy, scipy, matplotlib, pandas, scanpy
- 可选：seaborn（用于更好样式）

### 命令行示例

1. **基础散点图（势能着色）**
```bash
potentia plugin plot_dynamics results.h5ad --output scatter.png --color potential --elements scatter --scatter-size 2 --dpi 300
```

2. **散点 + 箭头（按模长着色）**
```bash
potentia plugin plot_dynamics results.h5ad --output arrows.png --elements scatter arrows --color celltype --arrow-color magnitude --arrow-subsample 1000 --scatter-alpha 0.3
```

3. **流线 + 势能等高线**
```bash
potentia plugin plot_dynamics results.h5ad --output stream_contour.png --elements stream contours --stream-density 2.0 --contour-levels 20 --contour-colormap plasma
```

4. **热图 + 流线（高分辨率）**
```bash
potentia plugin plot_dynamics results.h5ad --output heatmap_stream.png --elements heatmap stream --heatmap-field potential --heatmap-colormap coolwarm --heatmap-grid-res 200 --stream-grid-res 150 --dpi 300 --figsize 10 8
```

5. **大规模数据下采样**
```bash
potentia plugin plot_dynamics large.h5ad --output subsampled.png --subsample 5000 --elements scatter arrows --arrow-subsample 1000 --scatter-size 0.5
```

### 输出质量
- 使用 `--dpi 300` 及以上可满足发表要求。
- 矢量格式（`--save-format pdf` 或 `svg`）可后期编辑。
- 通过调整 `--figsize` 控制画布大小。

## 注意事项
- 嵌入坐标必须为2D，若为3D请先降维。
- 向量场必须与嵌入坐标维度一致（2D）。
- 对于大规模数据，建议开启 `--scatter-rasterized` 和适当下采样。
- 颜色条/图例会基于最后一个元素生成，若需自定义请自行修改代码。
