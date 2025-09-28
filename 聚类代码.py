# 1. 导入必要的库
import pandas as pd              # 用于数据处理和分析的库
import numpy as np               # 用于数值计算的库
import plotly.graph_objects as go # 用于创建交互式图表的库
import matplotlib.pyplot as plt   # 用于绘图的库
import matplotlib.cm as cm        # 用于颜色映射的模块
from tqdm import tqdm            # 用于显示进度条的库

# 2. 读取 CSV 数据
print("正在读取数据文件...")
df = pd.read_csv('kvdataset3.csv')  # 从文件 'kvdataset3.csv' 读取数据，存储到 DataFrame 对象 df 中
print(f"成功读取数据，共 {len(df)} 行")

# 3. 对 "angle" 列进行分类
print("正在进行角度分类...")
angle_min = df['angle_degree'].min()       # 计算 \"angle_degree\" 列的最小值
angle_max = df['angle_degree'].max()       # 计算 \"angle_degree\" 列的最大值
num_bins = 897                      # 定义分类的区间数量为 129
bins = np.linspace(angle_min, angle_max, num_bins + 1)  # 将 angle_min 到 angle_max 均匀划分为 130 个点（129 个区间）
df['category'] = pd.cut(df['angle_degree'], bins=bins, labels=range(num_bins), include_lowest=True)  
print("角度分类完成")

# 4. 为每个类别分配颜色
print("正在生成颜色映射...")
colormap = cm.get_cmap('gist_ncar', num_bins)  # 使用 'gist_ncar' 色图生成 129 种离散高对比度颜色
colors = [colormap(i) for i in range(num_bins)]  # 为每个类别生成颜色值（RGBA 格式）
colors = ['rgb({},{},{})'.format(int(c[0]*255), int(c[1]*255), int(c[2]*255)) for c in colors]  
print("颜色映射完成")

# 5. 创建交互式散点图对象
print("开始创建可视化图表...")
fig = go.Figure()  # 初始化一个空的 Plotly 图表对象

# 6. 为每个类别绘制散点图
print("正在绘制散点图...")
for i in tqdm(range(num_bins), desc="绘制散点图"):  # 遍历 129 个类别，显示进度条
    df_subset = df[df['category'] == i]  # 筛选出属于当前类别 i 的数据子集
    fig.add_trace(go.Scatter(  # 为当前类别添加散点图
        x=df_subset['curvature'],  # X 轴数据：当前类别中的 "curvature" 列
        y=df_subset['velocity'],   # Y 轴数据：当前类别中的 "velocity" 列
        mode='markers',            # 设置绘图模式为散点
        marker=dict(color=colors[i], size=5),  # 设置散点颜色为对应类别的颜色，大小为 5
        name=f'Category {i}',      # 设置图例名称为 "Category i"
        text=df_subset.apply(lambda row: f"Curvature: {row['curvature']}, Velocity: {row['velocity']}, Angle: {row['angle_degree']:.2f}°", axis=1),  
        hoverinfo='text'           # 设置悬停时显示 text 内容
    ))

# 7. 定义射线长度
max_curvature = df['curvature'].max()  # 计算 "curvature" 列的最大值
max_velocity = df['velocity'].max()    # 计算 "velocity" 列的最大值
ray_length = max(max_curvature, max_velocity)  # 定义射线长度为 curvature 和 velocity 最大值中的较大者

# 8. 为每个类别添加射线
print("正在添加射线...")
for i in tqdm(range(num_bins), desc="添加射线"):  # 遍历 129 个类别，显示进度条
    df_subset = df[df['category'] == i]  # 筛选出属于当前类别 i 的数据子集
    if not df_subset.empty:  # 如果当前类别的数据子集不为空
        mean_angle = df_subset['angle_degree'].mean()  # 计算当前类别中 \"angle_degree\" 的平均值
        closest_point = df_subset.loc[(df_subset['angle_degree'] - mean_angle).abs().idxmin()]  
        x_closest = closest_point['curvature']  # 获取最近点的 "curvature" 值
        y_closest = closest_point['velocity']   # 获取最近点的 "velocity" 值
        
        magnitude = np.sqrt(x_closest**2 + y_closest**2)  # 计算最近点到原点的距离（模长）
        
        if magnitude > 0:  # 如果模长大于 0（避免除以零）
            x_end = (x_closest / magnitude) * ray_length  # 计算射线终点的 X 坐标
            y_end = (y_closest / magnitude) * ray_length  # 计算射线终点的 Y 坐标
        else:  # 如果模长为 0（点在原点）
            x_end, y_end = 0, 0  # 射线终点设为原点 (0,0)
        
        # 在射线上创建多个点
        num_points = 100  # 设置点的数量
        x_points = np.linspace(0, x_end, num_points)  # 在X轴上均匀分布的点
        y_points = np.linspace(0, y_end, num_points)  # 在Y轴上均匀分布的点
        
        # 添加射线
        fig.add_trace(go.Scatter(  # 为当前类别添加射线
            x=x_points,           # 射线的 X 坐标点
            y=y_points,           # 射线的 Y 坐标点
            mode='lines+markers', # 设置绘图模式为线条和点
            line=dict(color=colors[i], width=2),  # 设置射线颜色为对应类别的颜色，宽度为 2
            marker=dict(
                size=0,           # 点的大小设为0（不可见）
                color=colors[i],
                opacity=0         # 完全透明
            ),
            name=f'Ray {i}',      # 设置射线名称为 "Ray i"
            showlegend=False,     # 不显示射线的图例
            hoverinfo='text',     # 启用文本悬停信息
            text=[f"角度: {mean_angle:.2f}°"] * num_points,  # 为每个点设置相同的角度信息
            hoverlabel=dict(
                bgcolor=colors[i],  # 悬停标签背景色与射线颜色相同
                font=dict(color='white')  # 文字颜色设为白色
            )
        ))

# 9. 设置图表布局
print("正在设置图表布局...")
fig.update_layout(  # 更新图表的布局设置
    xaxis_title="Curvature",  # 设置 X 轴标题为 "Curvature"
    yaxis_title="Velocity",   # 设置 Y 轴标题为 "Velocity"
    showlegend=False,         # 不显示图例
    xaxis=dict(
        range=[0, 1],        # 设置 X 轴范围为 0 到 1
        scaleanchor="y",     # 设置坐标轴等比例
        scaleratio=1,        # 设置比例为 1:1
        constrain="domain"   # 确保坐标轴范围固定
    ),
    yaxis=dict(
        range=[0, 1]         # 设置 Y 轴范围为 0 到 1
    ),
    width=800,              # 设置图表宽度
    height=800,             # 设置图表高度
    margin=dict(l=50, r=50, t=50, b=50)  # 设置边距，使图表更紧凑
)

# 10. 保存图表为 HTML 文件
print("正在保存图表...")
fig.write_html('scatter_plot_with_rays.html')  # 将图表保存为 HTML 文件

# 11. 打印完成信息
print("可视化已完成！图表已保存为 'scatter_plot_with_rays.html'")