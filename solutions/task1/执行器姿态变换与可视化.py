import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.font_manager import FontProperties
from mpl_toolkits.mplot3d import Axes3D
import os
import platform

# 设置中文字体支持
def setup_chinese_font():
    """配置中文字体，支持Windows系统"""
    system = platform.system()
    
    if system == 'Windows':
        # Windows系统常见中文字体（按优先级排序）
        chinese_fonts = ['Microsoft YaHei', 'SimHei', 'SimSun', 'KaiTi', 'FangSong']
        # 获取系统可用字体
        try:
            available_fonts = [f.name for f in plt.matplotlib.font_manager.fontManager.ttflist]
            
            # 找到第一个可用的中文字体
            font_found = None
            for font in chinese_fonts:
                if font in available_fonts:
                    font_found = font
                    break
            
            if font_found:
                rcParams['font.sans-serif'] = [font_found] + rcParams['font.sans-serif']
                print(f"✓ 使用中文字体: {font_found}")
            else:
                # 如果找不到，尝试直接设置
                rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS', 'DejaVu Sans']
                print("⚠ 警告: 未找到常见中文字体，使用默认设置")
        except Exception as e:
            # 如果检测失败，直接使用默认设置
            rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS', 'DejaVu Sans']
            print(f"⚠ 字体检测失败: {e}，使用默认设置")
    else:
        # Linux/Mac系统
        rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'Arial Unicode MS', 'DejaVu Sans']
    
    rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
    
    # 测试中文字体是否可用并显示诊断信息
    print("\n" + "="*60)
    print("字体配置诊断信息:")
    print(f"  系统类型: {system}")
    print(f"  当前字体设置: {rcParams['font.sans-serif'][:3]}")
    
    try:
        # 测试字体渲染
        fig_test = plt.figure(figsize=(1, 1), dpi=50)
        ax_test = fig_test.add_subplot(111)
        ax_test.text(0.5, 0.5, '测试', fontsize=12)
        plt.close(fig_test)
        print("  ✓ 字体测试通过")
    except Exception as e:
        print(f"  ⚠ 字体测试失败: {e}")
        print("\n提示: 如果中文仍无法显示，请尝试以下方法:")
        print("  1. 清除matplotlib字体缓存:")
        if system == 'Windows':
            cache_dir = os.path.expanduser('~/.matplotlib')
            print(f"     删除文件夹: {cache_dir}")
        else:
            print("     删除文件夹: ~/.matplotlib")
        print("  2. 或者运行以下Python代码清除缓存:")
        print("     import matplotlib")
        print("     matplotlib.font_manager._rebuild()")
    print("="*60 + "\n")

# 设置中文字体
setup_chinese_font()

# 设置matplotlib样式
plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')

def quaternion_multiply(q1, q2):
    """
    四元数乘法: q1 * q2
    四元数格式: [x, y, z, w]
    """
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    
    return np.array([x, y, z, w])

def normalize_quaternion(q):
    """归一化四元数"""
    norm = np.linalg.norm(q)
    return q / norm if norm > 0 else q

def ensure_quaternion_continuity(q, q_prev=None):
    """
    确保四元数连续性:
    1. 归一化四元数
    2. 如果提供了前一个四元数，检查点积以确保时间序列连续性
    3. 确保 qw >= 0（若 qw < 0，将四元数整体取反）
    """
    q_norm = normalize_quaternion(q)
    
    # 如果提供了前一个四元数，检查点积以确保时间序列连续性
    if q_prev is not None:
        q_prev_norm = normalize_quaternion(q_prev)
        # 计算点积（四元数内积）
        dot_product = np.dot(q_norm, q_prev_norm)
        # 如果点积为负，说明两个四元数表示相反的旋转，需要翻转以保持连续性
        if dot_product < 0:
            q_norm = -q_norm
    
    # 确保 qw >= 0（若 qw < 0，将四元数整体取反）
    if q_norm[3] < 0:  # qw < 0
        q_norm = -q_norm
    
    return q_norm

def euler_to_quaternion(roll, pitch, yaw):
    """
    欧拉角转四元数 (ZYX顺序)
    返回格式: [x, y, z, w]
    """
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)
    
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    
    return np.array([x, y, z, w])

def compute_end_effector_quaternion(t, w, a):
    """
    计算执行器相对于机体的四元数
    圆锥运动: 先绕Z轴旋转theta=wt, 再绕新的Y轴倾斜角度a
    
    注意：四元数乘法 q1 * q2 表示先应用 q2，再应用 q1（从右到左）
    因此要实现"先绕Z轴旋转theta，再绕新的Y轴倾斜角度a"，
    应该使用 qy * qz，即先应用qz（绕Z轴旋转），再应用qy（在旋转后的坐标系中绕Y轴旋转）
    """
    theta = w * t  # 方位角
    
    # 先绕Z轴旋转theta
    qz = euler_to_quaternion(0, 0, theta)
    
    # 再绕Y轴倾斜角度a（在旋转后的坐标系中）
    qy = euler_to_quaternion(0, a, 0)
    
    # 组合旋转：qy * qz 表示先绕Z轴旋转theta，再在旋转后的坐标系中绕Y轴倾斜角度a
    q_eff_body = quaternion_multiply(qy, qz)
    
    return normalize_quaternion(q_eff_body)

def main():
    # 获取脚本文件所在目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # 构建CSV文件的绝对路径（从solutions/task1目录向上两级到达documents目录）
    csv_path = os.path.join(script_dir, '..', '..', 'documents', 'tracking.csv')
    csv_path = os.path.normpath(csv_path)  # 规范化路径
    
    # 读取CSV文件
    df = pd.read_csv(csv_path)
    
    # 参数设置
    w = 0.5  # rad/s
    a = np.pi / 12  # rad
    
    # 存储结果
    results = []
    q_prev = None  # 存储前一个四元数，用于确保时间序列连续性
    
    for idx, row in df.iterrows():
        t = row['t']
        
        # 机体相对于世界的四元数 [x, y, z, w]
        q_body_world = np.array([row['qx'], row['qy'], row['qz'], row['qw']])
        
        # 执行器相对于机体的四元数
        q_eff_body = compute_end_effector_quaternion(t, w, a)
        
        # 执行器在世界坐标系下的四元数
        q_eff_world = quaternion_multiply(q_body_world, q_eff_body)
        
        # 归一化并确保连续性（传入前一个四元数以保证时间序列连续性）
        q_eff_world = ensure_quaternion_continuity(q_eff_world, q_prev)
        
        # 更新前一个四元数
        q_prev = q_eff_world.copy()
        
        results.append({
            't': t,
            'qx': q_eff_world[0],
            'qy': q_eff_world[1],
            'qz': q_eff_world[2],
            'qw': q_eff_world[3]
        })
    
    # 转换为DataFrame
    results_df = pd.DataFrame(results)
    
    # 获取脚本所在目录（task1目录）用于保存结果文件
    output_dir = script_dir
    
    # 保存结果到task1目录（使用中文文件名）
    csv_output_path = os.path.join(output_dir, '执行器四元数.csv')
    results_df.to_csv(csv_output_path, index=False, encoding='utf-8-sig')
    print(f"计算完成! 结果已保存至 {csv_output_path}")
    print("\n前5行结果:")
    print(results_df.head())
    
    # 验证归一化
    norms = np.sqrt(results_df['qx']**2 + results_df['qy']**2 + 
                    results_df['qz']**2 + results_df['qw']**2)
    print(f"\n归一化检查: 最小范数={norms.min():.10f}, 最大范数={norms.max():.10f}, 平均范数={norms.mean():.10f}")
    
    # 确保字体正确应用（在绘图前重新设置）
    if platform.system() == 'Windows':
        # 强制使用微软雅黑（Windows系统最可靠的中文字体）
        rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun', 'Arial Unicode MS', 'DejaVu Sans']
        rcParams['axes.unicode_minus'] = False
    
    # 优化的配色方案
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']  # 更现代的配色
    # 使用matplotlib数学模式显示下标，确保兼容性
    component_names = {
        'qx': r'$q_x$',  # 使用数学模式显示下标
        'qy': r'$q_y$',  # 使用数学模式显示下标
        'qz': r'$q_z$',  # 使用数学模式显示下标
        'qw': r'$q_w$'   # 使用数学模式显示下标
    }
    components = ['qx', 'qy', 'qz', 'qw']
    
    # ========== 图1: 四元数分量分图 ==========
    fig1, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig1.suptitle('执行器在世界坐标系下的四元数变化曲线', fontsize=18, fontweight='bold', y=0.995)
    
    for idx, (ax, comp, color) in enumerate(zip(axes.flat, components, colors)):
        comp_label = component_names.get(comp, comp)
        ax.plot(results_df['t'], results_df[comp], 
                linewidth=2.5, color=color, marker='o', markersize=3, 
                markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.5,
                alpha=0.8, label=comp_label)
        ax.set_xlabel('时间 t (s)', fontsize=12, fontweight='bold')
        ax.set_ylabel(comp_label, fontsize=12, fontweight='bold')
        # 在标题中正确混合中文和数学模式
        ax.set_title(f'四元数分量 {comp_label}', fontsize=13, fontweight='bold', pad=10)
        ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
        ax.legend(loc='best', fontsize=11, framealpha=0.9)
        # 优化tick大小和清晰度
        ax.tick_params(axis='both', which='major', 
                      labelsize=11,           # 增大标签字体
                      length=6,               # 增大刻度线长度
                      width=1.5,             # 增大刻度线宽度
                      pad=5,                  # 标签与轴的距离
                      direction='in',         # 刻度线向内
                      colors='black',         # 确保颜色清晰
                      labelcolor='black')    # 标签颜色
        ax.tick_params(axis='both', which='minor', 
                      length=3,               # 次要刻度线长度
                      width=1)                # 次要刻度线宽度
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        # 添加零线
        ax.axhline(y=0, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plot_output_path = os.path.join(output_dir, '四元数分量图.png')
    plt.savefig(plot_output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n图像已保存至 {plot_output_path}")
    plt.show()
    
    # ========== 图2: 四元数综合曲线 ==========
    fig2, ax = plt.subplots(figsize=(12, 7))
    for comp, color in zip(components, colors):
        ax.plot(results_df['t'], results_df[comp], 
                linewidth=2.5, color=color, marker='o', markersize=3,
                markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.5,
                alpha=0.8, label=component_names.get(comp, comp))
    
    ax.set_xlabel('时间 t (s)', fontsize=13, fontweight='bold')
    ax.set_ylabel('四元数值', fontsize=13, fontweight='bold')
    ax.set_title('执行器姿态四元数各分量随时间变化', fontsize=15, fontweight='bold', pad=15)
    ax.legend(loc='best', fontsize=12, framealpha=0.9, ncol=4)
    ax.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    # 优化tick大小和清晰度
    ax.tick_params(axis='both', which='major', 
                  labelsize=12,               # 增大标签字体
                  length=7,                  # 增大刻度线长度
                  width=1.5,                  # 增大刻度线宽度
                  pad=6,                      # 标签与轴的距离
                  direction='in',             # 刻度线向内
                  colors='black',             # 确保颜色清晰
                  labelcolor='black')        # 标签颜色
    ax.tick_params(axis='both', which='minor', 
                  length=4,                   # 次要刻度线长度
                  width=1)                    # 次要刻度线宽度
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.axhline(y=0, color='gray', linestyle=':', linewidth=1, alpha=0.5)
    
    plt.tight_layout()
    combined_output_path = os.path.join(output_dir, '四元数综合图.png')
    plt.savefig(combined_output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"综合图像已保存至 {combined_output_path}")
    plt.show()
    
    # ========== 图3: 归一化验证图 ==========
    fig3, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # 归一化误差
    norm_error = np.abs(norms - 1.0)
    ax1.plot(results_df['t'], norm_error, linewidth=2, color='#C73E1D', marker='o', markersize=3)
    ax1.set_xlabel('时间 t (s)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('归一化误差 | ||q|| - 1 |', fontsize=12, fontweight='bold')
    ax1.set_title('四元数归一化误差随时间变化', fontsize=13, fontweight='bold', pad=10)
    ax1.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    # 优化tick大小和清晰度
    ax1.tick_params(axis='both', which='major', 
                   labelsize=11,               # 增大标签字体
                   length=6,                  # 增大刻度线长度
                   width=1.5,                  # 增大刻度线宽度
                   pad=5,                      # 标签与轴的距离
                   direction='in',             # 刻度线向内
                   colors='black',             # 确保颜色清晰
                   labelcolor='black')       # 标签颜色
    ax1.tick_params(axis='both', which='minor', 
                   length=3,                   # 次要刻度线长度
                   width=1)                    # 次要刻度线宽度
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.axhline(y=1e-10, color='green', linestyle='--', linewidth=1.5, alpha=0.7, label='误差阈值 (1e-10)')
    ax1.legend(fontsize=10)
    ax1.set_yscale('log')
    
    # 四元数范数
    ax2.plot(results_df['t'], norms, linewidth=2.5, color='#2E86AB', marker='o', markersize=3)
    ax2.axhline(y=1.0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='理想值 (1.0)')
    ax2.set_xlabel('时间 t (s)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('四元数范数 ||q||', fontsize=12, fontweight='bold')
    ax2.set_title('四元数范数随时间变化', fontsize=13, fontweight='bold', pad=10)
    ax2.grid(True, alpha=0.4, linestyle='--', linewidth=0.8)
    # 优化tick大小和清晰度
    ax2.tick_params(axis='both', which='major', 
                   labelsize=11,               # 增大标签字体
                   length=6,                  # 增大刻度线长度
                   width=1.5,                  # 增大刻度线宽度
                   pad=5,                      # 标签与轴的距离
                   direction='in',             # 刻度线向内
                   colors='black',             # 确保颜色清晰
                   labelcolor='black')       # 标签颜色
    ax2.tick_params(axis='both', which='minor', 
                   length=3,                   # 次要刻度线长度
                   width=1)                    # 次要刻度线宽度
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(fontsize=11, framealpha=0.9)
    ax2.set_ylim([0.999999, 1.000001])  # 放大显示范围以查看细节
    
    plt.tight_layout()
    norm_check_path = os.path.join(output_dir, '归一化验证图.png')
    plt.savefig(norm_check_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"归一化验证图已保存至 {norm_check_path}")
    plt.show()
    
    # ========== 图4: 四元数在单位球面上的投影（3D可视化）==========
    fig4 = plt.figure(figsize=(10, 10))
    ax = fig4.add_subplot(111, projection='3d')
    
    # 绘制单位球面
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x_sphere, y_sphere, z_sphere, alpha=0.1, color='gray')
    
    # 绘制四元数向量（x, y, z分量）
    ax.scatter(results_df['qx'], results_df['qy'], results_df['qz'], 
              c=results_df['t'], cmap='viridis', s=30, alpha=0.7, 
              edgecolors='black', linewidth=0.5)
    
    # 绘制轨迹线
    ax.plot(results_df['qx'], results_df['qy'], results_df['qz'], 
           'b-', linewidth=1.5, alpha=0.5, label='四元数轨迹')
    
    ax.set_xlabel('qx', fontsize=12, fontweight='bold')
    ax.set_ylabel('qy', fontsize=12, fontweight='bold')
    ax.set_zlabel('qz', fontsize=12, fontweight='bold')
    ax.set_title('四元数在单位球面上的投影 (x, y, z分量)', fontsize=13, fontweight='bold', pad=15)
    ax.legend(fontsize=11)
    
    # 设置相等的坐标轴比例
    max_range = 1.2
    ax.set_xlim([-max_range, max_range])
    ax.set_ylim([-max_range, max_range])
    ax.set_zlim([-max_range, max_range])
    
    plt.tight_layout()
    sphere_path = os.path.join(output_dir, '四元数球面投影图.png')
    plt.savefig(sphere_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"四元数球面投影图已保存至 {sphere_path}")
    plt.show()

if __name__ == "__main__":
    main()