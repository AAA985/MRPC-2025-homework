import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ================== 参数区（请按题目要求修改） ==================

OMEGA = 0.5   # 例如圆周频率 0.5 Hz，可替换为题目给的数值

ALPHA_DEG = 15.0
ALPHA = np.deg2rad(ALPHA_DEG)

# 输入 tracking.csv 文件名
TRACKING_CSV = "../../documents/tracking.csv"

# 输出文件名
OUTPUT_CSV = "end_effector_quat.csv"
OUTPUT_FIG = "quat_plot.png"

# ---- 图像整体风格（关键：tick 大小 & 清晰度） ----
plt.rcParams.update({
    "figure.dpi": 200,          # 提高清晰度
    "savefig.dpi": 300,         # 保存的图更清晰
    "axes.labelsize": 14,       # 轴标签字号
    "axes.titlesize": 16,       # 标题字号
    "xtick.labelsize": 12,      # x 轴刻度字号
    "ytick.labelsize": 12,      # y 轴刻度字号
    "lines.linewidth": 1.6,     # 曲线稍微粗一点
    "grid.alpha": 0.4           # 网格稍微淡一点
})

# ================== 工具函数：四元数/旋转矩阵 ==================

def quat_to_rot(qx, qy, qz, qw):
    """
    将四元数 (qx, qy, qz, qw) 转为旋转矩阵 R（3x3）
    这里假设该四元数表示世界系到机体系 {B} 的旋转 ^W R_B。
    若你的 csv 语义相反（表示 ^B R_W），则在使用时需要转置 R。
    """
    q = np.array([qw, qx, qy, qz], dtype=float)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        raise ValueError("Quaternion norm is zero.")
    q /= q_norm

    w, x, y, z = q

    R = np.array([
        [1 - 2 * (y ** 2 + z ** 2),     2 * (x * y - z * w),         2 * (x * z + y * w)],
        [2 * (x * y + z * w),           1 - 2 * (x ** 2 + z ** 2),   2 * (y * z - x * w)],
        [2 * (x * z - y * w),           2 * (y * z + x * w),         1 - 2 * (x ** 2 + y ** 2)]
    ])

    return R


def rot_to_quat(R):
    """
    将旋转矩阵 R（3x3）转为四元数 (qx, qy, qz, qw)
    返回时保证归一化；若 qw < 0，则整体取反以保证时间序列连续。
    """
    R = np.array(R, dtype=float)
    assert R.shape == (3, 3)

    trace = np.trace(R)

    if trace > 0.0:
        S = np.sqrt(trace + 1.0) * 2.0  # S = 4 * qw
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    else:
        # 根据对角线中最大的元素选择公式
        if (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S

    q = np.array([qx, qy, qz, qw])
    # 归一化
    q /= np.linalg.norm(q)

    # 保证 qw >= 0，时间序列更连续
    if q[3] < 0:
        q = -q

    return q  # (qx, qy, qz, qw)


def get_R_BD(t, omega, alpha):
    """
    根据题目给的公式 (1) 计算 ^B R_D
    其中 omega 为角速度 ω，alpha 为圆锥角 α（弧度）
    """
    cwt = np.cos(omega * t)
    swt = np.sin(omega * t)
    ca = np.cos(alpha)
    sa = np.sin(alpha)

    R_BD = np.array([
        [cwt,        -swt * ca,   swt * sa],
        [swt,         cwt * ca,  -cwt * sa],
        [0.0,         sa,         ca     ]
    ])

    return R_BD

# ================== 主流程 ==================

def main():
    # 1. 读取 tracking.csv
    df = pd.read_csv(TRACKING_CSV)

    # 确认包含 t, qx, qy, qz, qw
    required_cols = {"t", "qx", "qy", "qz", "qw"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"CSV 文件必须包含列: {required_cols}")

    t_list = df["t"].to_numpy()

    qd_x_list = []
    qd_y_list = []
    qd_z_list = []
    qd_w_list = []

    # 2. 对每个时间步计算 ^W q_D
    for idx, row in df.iterrows():
        t = row["t"]
        qx_B = row["qx"]
        qy_B = row["qy"]
        qz_B = row["qz"]
        qw_B = row["qw"]

        # 2.1 机体姿态：^W R_B
        R_WB = quat_to_rot(qx_B, qy_B, qz_B, qw_B)

        # 2.2 执行器相对机体姿态：^B R_D
        R_BD = get_R_BD(t, OMEGA, ALPHA)

        # 2.3 世界系下执行器姿态：^W R_D = ^W R_B * ^B R_D
        R_WD = R_WB @ R_BD

        # 2.4 转为四元数 ^W q_D
        qx_D, qy_D, qz_D, qw_D = rot_to_quat(R_WD)

        qd_x_list.append(qx_D)
        qd_y_list.append(qy_D)
        qd_z_list.append(qz_D)
        qd_w_list.append(qw_D)

    # 3. 结果存入新的 DataFrame
    df_out = pd.DataFrame({
        "t": t_list,
        "qx": qd_x_list,
        "qy": qd_y_list,
        "qz": qd_z_list,
        "qw": qd_w_list
    })

    # 4. 保存到 csv（注意保留小数位等，可按题目要求调整）
    df_out.to_csv(OUTPUT_CSV, index=False, float_format="%.7f")
    print(f"已保存末端执行器世界系四元数到 {OUTPUT_CSV}")

    # 5. 绘制四元数变化曲线

    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2"]  # qx, qy, qz, qw

    fig, axes = plt.subplots(
        4, 1,
        figsize=(10, 9),   # 大图，适合插入 PDF
        sharex=True
    )

    quat_data = [
        (qd_x_list, "qx"),
        (qd_y_list, "qy"),
        (qd_z_list, "qz"),
        (qd_w_list, "qw")
    ]

    for i, (data, label) in enumerate(quat_data):
        ax = axes[i]
        ax.plot(
            t_list, data,
            color=colors[i],
            linewidth=2.2,
            alpha=0.9,
            label=label
        )

        # 美化轴
        ax.set_ylabel(label, labelpad=8)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
        ax.tick_params(
            axis="both", which="both",
            direction="in", length=6, width=1
        )
        ax.legend(
            loc="upper right",
            frameon=False,
            fontsize=12
        )

    axes[-1].set_xlabel("t [s]", labelpad=10)

    # 更智能的 xtick：5~7 个刻度
    t_min, t_max = float(t_list.min()), float(t_list.max())
    axes[-1].set_xticks(np.linspace(t_min, t_max, 7))

    # 大标题美化
    fig.suptitle(
        "End-effector Quaternion in World Frame",
        fontsize=18,
        fontweight="bold",
        y=0.98
    )

    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(OUTPUT_FIG, dpi=350)
    print(f"已保存四元数变化曲线到 {OUTPUT_FIG}")



if __name__ == "__main__":
    main()
