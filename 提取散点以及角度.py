import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 读取CSV文件
df = pd.read_csv('data.csv')

# 按face_index分组，每组只取第一条记录，并过滤掉值为0的记录
filtered_data = []
for face_idx, group in df.groupby('face_index'):
    # 获取第一条记录（curvature_2为x轴，velocity.1为y轴）
    first_row = group.iloc[0][['curvature_2', 'velocity.1']]
    # 检查值是否为0（避免计算角度时出现无意义的0向量）
    if first_row['curvature_2'] != 0 : #and first_row['velocity.1'] != 0:
        # --------------- 新增：计算角度值 ---------------
        # 1. 用arctan2(y, x)计算极角（弧度值）：解决arctan(y/x)的象限歧义问题
        #    注：arctan2(y, x) 接受(y, x)作为参数，自动匹配点所在象限，结果范围[-π, π]
        radian = np.arctan2(first_row['velocity.1'], first_row['curvature_2'])
        # 2. 将弧度转换为角度（1弧度 = 180/π 角度）
        angle_degree = np.degrees(radian)
        # 3. （可选）将角度范围从[-180, 180]转换为[0, 360]（更符合日常角度认知）
        if angle_degree < 0:
            angle_degree += 360
        # 4. 保留8位小数
        angle_degree_8dp = round(angle_degree, 8)
        # ------------------------------------------------
        
        filtered_data.append({
            'curvature': first_row['curvature_2'],       # x轴：曲率
            'velocity': first_row['velocity.1'],      # y轴：速度
            'angle_degree': angle_degree_8dp          # 新增列：与x轴的角度（°，8位小数）
        })

# 将筛选后的数据转换为DataFrame
filtered_df = pd.DataFrame(filtered_data)

# 保存为CSV文件（包含新增的角度列）
filtered_df.to_csv('kvdataset3.csv', index=False)

# 创建散点图（可选项：用颜色映射展示角度分布，更直观）
plt.figure(figsize=(14, 10))

# 绘制散点图：颜色随角度变化（cmap='hsv'为色相环，角度对应颜色更直观）
scatter = plt.scatter(
    filtered_df['curvature'], 
    filtered_df['velocity'], 
    c=filtered_df['angle_degree'],  # 颜色由角度值决定
    cmap='hsv',                     # 色相映射（0°→红色，120°→绿色，240°→蓝色）
    alpha=0.6,                      # 透明度（避免点重叠）
    s=50                            # 点的大小
)

# 添加颜色条：解释角度与颜色的对应关系
cbar = plt.colorbar(scatter)
cbar.set_label('Angle with X-axis (Degree)', fontsize=12)  # 颜色条标题

# 获取数据的最大值和最小值并设置边界（保持原逻辑）
x_min, x_max = filtered_df['curvature'].min(), filtered_df['curvature'].max()
y_min, y_max = filtered_df['velocity'].min(), filtered_df['velocity'].max()

# 设置轴的范围，增加20%的边界（避免点贴边）
x_margin = (x_max - x_min) * 0.2
y_margin = (y_max - y_min) * 0.2
plt.xlim(x_min - x_margin, x_max + x_margin)
plt.ylim(y_min - y_margin, y_max + y_margin)

# 图表标签与标题（补充角度相关说明）
plt.xlabel('Curvature', fontsize=12)
plt.ylabel('Velocity', fontsize=12)
plt.title('Curvature vs Velocity (First Record of Each Face) \nColor = Angle with X-axis', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.7)

# 保存图片（bbox_inches='tight'避免标签被截断）
plt.savefig('kv_plot3.png', dpi=300, bbox_inches='tight')
plt.show()

# 输出结果统计（新增角度列的描述信息）
print(f"筛选后的数据行数: {len(filtered_df)}")
print(f"\n角度值统计：")
print(f"  角度范围：{filtered_df['angle_degree'].min():.8f} ° ~ {filtered_df['angle_degree'].max():.8f} °")
print(f"  角度平均值：{filtered_df['angle_degree'].mean():.8f} °")
print(f"\n已将筛选后的【曲率、速度、角度】数据保存至 kvdataset3.csv")
print("散点图（颜色映射角度）已保存至 kv_plot3.png")