# -*- coding: utf-8 -*-
"""生成《深度学习综合实践》报告用的示意图（不依赖 Graphviz）。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse
from pathlib import Path

OUT = Path(__file__).resolve().parent / "report_assets"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#24323d"
TEAL = "#2f7d6d"
LIGHT = "#e8f2ef"
GOLD = "#c9a227"
PAPER = "#fbfaf7"


def box(ax, x, y, w, h, text, fc=LIGHT, ec=TEAL, fs=10, bold=False, rounded=0.03):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle=f"round,pad=0.008,rounding_size={rounded}",
        linewidth=1.2, edgecolor=ec, facecolor=fc, zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK,
            fontweight="bold" if bold else "normal", zorder=3, linespacing=1.35)
    return patch


def arrow(ax, x1, y1, x2, y2, color=TEAL, style="-|>", lw=1.2, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12,
        color=color, linewidth=lw, linestyle=ls, shrinkA=2, shrinkB=2, zorder=1,
    ))


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path)


# ---------------- 图1-1 功能结构 ----------------
def feature_tree():
    fig, ax = plt.subplots(figsize=(7.5, 3.68))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    box(ax, 5.5, 4.85, 5.2, 0.55, "识矿乐园 · 矿石识别科普系统", fc=TEAL, ec=TEAL, fs=12)
    ax.texts[-1].set_color("white")

    groups = [
        (1.25, "识别服务", ["拍照 / 上传", "模型选择", "Top-3 置信度", "知识卡"]),
        (3.35, "矿石图鉴", ["5 类知识卡", "已点亮状态", "收集进度"]),
        (5.5, "学习记录", ["识别历史", "七日统计", "识别纠错"]),
        (7.65, "答题训练", ["随机 / 每日", "分类 / 挑战", "错题本与提示"]),
        (9.75, "管理后台", ["数据概览", "用户与记录", "纠错 / 题库"]),
    ]
    for x, title, children in groups:
        arrow(ax, 5.5, 4.58, x, 4.05)
        box(ax, x, 3.78, 1.85, 0.5, title, fc="#dcece7", fs=11, bold=True)
        for i, child in enumerate(children):
            cy = 3.12 - i * 0.52
            box(ax, x, cy, 1.72, 0.4, child, fc=PAPER, ec="#9bb8b0", fs=9)
            arrow(ax, x, 3.53 - i * 0.0 if i == 0 else cy + 0.26,
                  x, cy + 0.2, lw=0.9, color="#9bb8b0")
    save(fig, "fig_1_1_features.png")


# ---------------- 图2-1 用例图 ----------------
def use_case():
    fig, ax = plt.subplots(figsize=(7.5, 4.23))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(0.5, 5.75, "游客", ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.text(0.5, 3.55, "登录用户", ha="center", fontsize=12, fontweight="bold", color=INK)
    ax.text(0.5, 1.35, "管理员", ha="center", fontsize=12, fontweight="bold", color=INK)
    for y in (5.45, 3.25, 1.05):
        ax.plot([0.5], [y], marker="o", markersize=10, color=TEAL)
        ax.plot([0.5, 0.5], [y - 0.05, y - 0.3], color=TEAL, lw=2)
        ax.plot([0.32, 0.68], [y - 0.15, y - 0.15], color=TEAL, lw=2)
        ax.plot([0.5, 0.3], [y - 0.3, y - 0.5], color=TEAL, lw=2)
        ax.plot([0.5, 0.7], [y - 0.3, y - 0.5], color=TEAL, lw=2)

    cases = [
        ("浏览首页 / 图鉴", 8.6, 5.55),
        ("拍照或上传识别", 8.6, 4.75),
        ("查看 Top-3 与知识卡", 8.6, 3.95),
        ("注册 / 登录", 8.6, 3.15),
        ("保存记录 / 解锁图鉴", 8.6, 2.35),
        ("提交识别纠错", 8.6, 1.55),
        ("答题与错题本", 8.6, 0.75),
        ("管理用户 / 记录 / 纠错", 5.4, 0.75),
        ("编辑知识卡 / 题库", 5.4, 1.55),
        ("查看数据概览", 5.4, 2.35),
    ]
    for text, x, y in cases:
        ax.add_patch(Ellipse((x, y), 2.75, 0.52, facecolor=LIGHT,
                             edgecolor=TEAL, linewidth=1.2, zorder=2))
        ax.text(x, y, text, ha="center", va="center", fontsize=9, color=INK, zorder=3)

    guest = [0, 1, 2]
    user = [0, 1, 2, 3, 4, 5, 6]
    admin = [0, 2, 9, 7, 8]
    for idx in guest:
        arrow(ax, 0.72, 5.35, cases[idx][1] - 1.4, cases[idx][2], lw=1.0, color="#7aa79c")
    for idx in user:
        if idx in guest:
            continue
        arrow(ax, 0.72, 3.15, cases[idx][1] - 1.4, cases[idx][2], lw=1.0, color="#7aa79c")
    for idx in admin:
        if idx in (0, 2):
            continue
        arrow(ax, 0.72, 0.95, cases[idx][1] - 1.4, cases[idx][2], lw=1.0, color="#7aa79c")
    save(fig, "fig_2_1_usecase.png")


# ---------------- 图2-2 ER 图 ----------------
def er_diagram():
    fig, ax = plt.subplots(figsize=(7.5, 3.95))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    def entity(x, y, title, fields, w=2.25, h=1.35):
        box(ax, x, y, w, h, "", fc="white", ec="#7da7a0", rounded=0.02)
        ax.text(x, y + h / 2 - 0.22, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=TEAL)
        ax.text(x, y - 0.16, fields, ha="center", va="center",
                fontsize=8.0, color=INK, linespacing=1.5)

    entity(1.8, 4.55, "users", "id · username · password_hash\nnickname · is_admin · created_at", w=3.4, h=1.55)
    entity(1.8, 2.25, "user_collection", "id · user_id · ore_key\nunique(user_id, ore_key)", w=3.4, h=1.5)
    entity(5.55, 4.55, "ore_cards", "id · ore_key · name · pinyin\n硬度 · 光泽 · 条痕 · 小知识", w=3.2, h=1.55)
    entity(5.55, 2.25, "recognition_records", "id · user_id(NULL) · image_path\nlabel · confidence · model_id", w=3.4, h=1.6)
    entity(9.0, 2.25, "badcases", "id · user_id · record_id\npred_label · correct_label\nhandled", w=2.9, h=1.65)

    # users 1:n records / collection
    arrow(ax, 3.6, 4.4, 4.1, 2.9, style="-", lw=1.2, color="#94a9a4")
    ax.text(3.98, 3.55, "1 : n", fontsize=8.5, color="#5f746e")
    arrow(ax, 1.8, 3.78, 1.8, 3.0, style="-", lw=1.2, color="#94a9a4")
    ax.text(1.95, 3.35, "1 : n", fontsize=8.5, color="#5f746e")

    # records 1:0..1 badcases
    arrow(ax, 7.3, 2.25, 7.5, 2.25, style="-", lw=1.2, color="#94a9a4")

    # ore_cards 逻辑关联 records
    arrow(ax, 5.55, 3.78, 5.55, 3.05, style="-", lw=1.0, color="#94a9a4", ls="--")
    ax.text(5.75, 3.42, "label = ore_key", fontsize=7.8, color="#5f746e")

    ax.text(0.25, 0.35, "实线：外键与一对多关系；虚线：按类别名称的逻辑关联。答题相关表见表 4-2。",
            fontsize=8.5, color="#6b7c76")
    save(fig, "fig_2_2_er.png")


# ---------------- 图3-2 数据分布 ----------------
def data_distribution():
    classes = ["方解石", "石英", "赤铁矿", "长石", "黄铁矿"]
    raw = [665, 831, 687, 368, 679]
    train = [532, 664, 549, 294, 543]
    test = [133, 167, 138, 74, 136]
    kept = [102, 90, 70, 30, 105]

    x = range(len(classes))
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.5, 3.45))
    ax.bar([i - 1.5 * w for i in x], raw, w, label="原始数据", color="#2f7d6d")
    ax.bar([i - 0.5 * w for i in x], train, w, label="训练集", color="#7fb3a6")
    ax.bar([i + 0.5 * w for i in x], test, w, label="原始测试集", color="#c9a227")
    ax.bar([i + 1.5 * w for i in x], kept, w, label="复核后测试集", color="#d9b978")

    ax.set_xticks(list(x))
    ax.set_xticklabels(classes, fontsize=11)
    ax.set_ylabel("图片数量（张）", fontsize=11)
    ax.set_title("五类矿石数据规模与划分", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center")
    ax.set_ylim(0, 980)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines[["top", "right"]].set_visible(False)
    for rect in ax.patches:
        h = rect.get_height()
        ax.annotate(str(int(h)), (rect.get_x() + rect.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=7.5, color="#44534d")
    fig.tight_layout()
    save(fig, "fig_3_2_distribution.png")


# ---------------- 图4-1 系统架构 ----------------
def architecture():
    fig, ax = plt.subplots(figsize=(7.5, 4.36))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # 前端层
    box(ax, 5.5, 5.55, 9.9, 0.95, "", fc="#eef6f3", ec="#9cc3b8", rounded=0.02)
    ax.text(0.9, 6.18, "表示层", fontsize=10, fontweight="bold", color=TEAL)
    box(ax, 3.0, 5.55, 3.2, 0.55, "Vue 3 SPA（页面 / 路由 / 组件）", fc="white", fs=9)
    box(ax, 6.6, 5.55, 2.9, 0.55, "Axios 请求封装\nToken 拦截器", fc="white", fs=8.5)
    box(ax, 9.35, 5.55, 1.55, 0.55, "Vite 开发服务器\n/api 代理", fc="white", fs=8)

    arrow(ax, 5.5, 5.05, 5.5, 4.45, lw=1.6)
    ax.text(5.62, 4.78, "HTTP / JSON（multipart 上传图片）", fontsize=8.5, color="#5f746e")

    # 后端层
    box(ax, 5.5, 3.9, 9.9, 1.15, "", fc="#eef6f3", ec="#9cc3b8", rounded=0.02)
    ax.text(0.9, 4.63, "服务层", fontsize=10, fontweight="bold", color=TEAL)
    for i, (name, x) in enumerate([("认证 / 权限", 2.55), ("识别路由", 4.85), ("记录 / 图鉴", 7.15), ("答题 / 管理", 9.45)]):
        box(ax, x, 3.9, 1.95, 0.55, name, fc="white", fs=9)

    arrow(ax, 3.6, 3.32, 3.6, 2.72, lw=1.4)
    arrow(ax, 7.4, 3.32, 7.4, 2.72, lw=1.4)
    ax.text(3.72, 3.03, "调用", fontsize=8.5, color="#5f746e")
    ax.text(7.52, 3.03, "ORM 查询", fontsize=8.5, color="#5f746e")

    # 模型与数据层
    box(ax, 3.0, 2.05, 4.6, 1.35, "", fc="#f7f1e3", ec="#d4b978", rounded=0.02)
    ax.text(3.0, 2.24, "模型服务 ModelService\n模型注册表 / 懒加载 / 预处理与 TTA\n线程锁 / Top-3", fontsize=8.8, color=INK, ha="center", va="center")
    box(ax, 7.85, 2.05, 3.3, 1.35, "", fc="#eef1f6", ec="#a9b7cc", rounded=0.02)
    ax.text(7.85, 2.25, "数据层\nSQLite / MySQL\n上传图片目录", fontsize=8.5, color=INK, ha="center", va="center")
    ax.text(0.9, 2.3, "", fontsize=9)

    ax.text(5.5, 0.75, "部署形态：本地开发（5173 → 8000）或 Linux 云服务器（0.0.0.0 监听 + 安全组放行）",
            fontsize=9, color="#5f746e", ha="center")
    ax.text(5.5, 0.35, "可选：Nginx 反向代理、HTTPS、域名，用于正式公网部署",
            fontsize=9, color="#5f746e", ha="center")
    save(fig, "fig_4_1_architecture.png")


if __name__ == "__main__":
    feature_tree()
    use_case()
    er_diagram()
    data_distribution()
    architecture()
