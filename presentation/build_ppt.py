# -*- coding: utf-8 -*-
"""生成《识矿乐园》课程项目验收 PPT（初稿）。

运行：
    D:\\Win11Driver\\anaconda\\python.exe presentation\\build_ppt.py

说明：
- 成员姓名、小组照片、现场截图需要在 PPT 中替换成真实内容；
- 模型指标来自项目内 checkpoint / 训练日志，具体见各页脚注；
- 本脚本只生成 PPT，不做任何模型测试。
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ASSETS = HERE / "assets"
OUT = HERE / "识矿乐园项目验收.pptx"

# ---------- 主题 ----------
NAVY = RGBColor(0x10, 0x2A, 0x43)
TEAL = RGBColor(0x2F, 0x7D, 0x6D)
GOLD = RGBColor(0xC9, 0xA2, 0x27)
RUST = RGBColor(0xB5, 0x65, 0x1D)
CREAM = RGBColor(0xF7, 0xF4, 0xEE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xE8, 0xEE, 0xEC)
PALE = RGBColor(0xF0, 0xF3, 0xF1)
GRAY = RGBColor(0x5B, 0x67, 0x70)
DARK_GRAY = RGBColor(0x33, 0x3D, 0x45)
RED = RGBColor(0xB0, 0x3A, 0x2E)
FONT = "Microsoft YaHei"

W, H = 13.333, 7.5


def style_run(run, size=14, color=NAVY, bold=False, italic=False, font=FONT):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:latin"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", font)


def add_text(slide, text, x, y, w, h, size=14, color=NAVY, bold=False,
             italic=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.0, font=FONT, margins=(0, 0, 0, 0)):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left, tf.margin_right, tf.margin_top, tf.margin_bottom = (
        Inches(margins[0]), Inches(margins[1]), Inches(margins[2]),
        Inches(margins[3]))
    tf.vertical_anchor = anchor
    lines = str(text).split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        style_run(run, size, color, bold, italic, font)
    return tb


def add_bullets(slide, items, x, y, w, h, size=13, color=NAVY,
                bullet_color=TEAL, line_spacing=1.12, space_after=5):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        r1 = p.add_run()
        r1.text = "•  "
        style_run(r1, size, bullet_color, True)
        r2 = p.add_run()
        r2.text = str(item)
        style_run(r2, size, color)
    return tb


def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def rect(slide, x, y, w, h, fill, line=None, radius=None,
         dash=None):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius is not None else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    if radius is not None:
        try:
            shp.adjustments[0] = radius
        except Exception:  # noqa: BLE001
            pass
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.2)
        if dash is not None:
            shp.line.dash_style = dash
    shp.shadow.inherit = False
    return shp


def circle_num(slide, num, x, y, d=0.5, fill=TEAL, color=WHITE, size=15):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y),
                                 Inches(d), Inches(d))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    tf = shp.text_frame
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(num)
    style_run(r, size, color, True)
    return shp


def add_pic_fit(slide, path, x, y, w, h, bg=None):
    if bg is not None:
        rect(slide, x, y, w, h, bg)
    with Image.open(path) as img:
        iw, ih = img.size
    scale = min(w / iw, h / ih)
    nw, nh = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x + (w - nw) / 2),
                                    Inches(y + (h - nh) / 2),
                                    Inches(nw), Inches(nh))


def add_table(slide, data, x, y, w, h, col_widths=None, font_size=11.5,
              header_fill=NAVY, header_color=WHITE, first_col_bold=False):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    tbl = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)
    for r, row in enumerate(data):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            else:
                cell.fill.fore_color.rgb = WHITE if r % 2 == 1 else PALE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(val)
            style_run(run, font_size,
                      header_color if r == 0 else NAVY,
                      bold=(r == 0 or (first_col_bold and c == 0)))
    return tbl


def connector(slide, x1, y1, x2, y2, color=TEAL, width=1.4):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1),
                                      Inches(y1), Inches(x2), Inches(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    return line


def arrow(slide, x, y, w, h, direction="down", color=TEAL):
    shape = (MSO_SHAPE.DOWN_ARROW if direction == "down"
             else MSO_SHAPE.RIGHT_ARROW)
    shp = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def content_slide(prs, section, title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, CREAM)
    rect(slide, 0, 0, 0.13, H, TEAL)
    add_text(slide, section, 0.55, 0.36, 7.5, 0.3, 10.5, TEAL, True)
    add_text(slide, title, 0.55, 0.68, 12.2, 0.65, 25, NAVY, True)
    rect(slide, 0.57, 1.38, 0.85, 0.055, GOLD)
    if subtitle:
        add_text(slide, subtitle, 0.55, 1.48, 12.2, 0.35, 11, GRAY)
    return slide


def footer(slide, page):
    add_text(slide, "识矿乐园 · 矿石图像识别科普系统", 0.55, 7.14, 7.5, 0.22,
             8.2, GRAY)
    add_text(slide, str(page), 12.35, 7.14, 0.4, 0.22, 8.2, GRAY,
             align=PP_ALIGN.RIGHT)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def card(slide, x, y, w, h, num, title, body, accent=TEAL, num_bg=None):
    rect(slide, x, y, w, h, WHITE, line=LIGHT, radius=0.06)
    rect(slide, x, y, 0.07, h, accent, radius=0)
    circle_num(slide, num, x + 0.22, y + 0.2, 0.42, num_bg or accent)
    add_text(slide, title, x + 0.78, y + 0.18, w - 0.95, 0.35, 14, NAVY, True)
    add_text(slide, body, x + 0.25, y + 0.68, w - 0.45, h - 0.8, 9.8, DARK_GRAY,
             line_spacing=1.12)


# ==================== 各页 ====================

def slide_cover(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, NAVY)
    add_pic_fit(slide, ASSETS / "cover_ore.png", 7.35, 0, 5.98, H, bg=NAVY)
    rect(slide, 7.31, 0, 0.045, H, GOLD)
    add_text(slide, "深度学习综合实践 · 课程项目验收", 0.8, 1.05, 6.2, 0.35,
             12, GOLD, True)
    add_text(slide, "识矿乐园", 0.78, 1.55, 6.2, 1.0, 50, WHITE, True)
    add_text(slide, "基于深度学习的矿石图像识别科普系统", 0.82, 2.62, 6.2, 0.5,
             20, RGBColor(0xD9, 0xE6, 0xE2))
    rect(slide, 0.84, 3.3, 1.4, 0.045, GOLD)
    add_text(slide, "从拍一张矿石照片，到一堂可交互的科普课", 0.84, 3.5, 6.0, 0.35,
             13, RGBColor(0xCF, 0xDB, 0xD7), italic=True)
    add_text(slide, "小组：识矿乐园小组", 0.84, 5.35, 6.0, 0.3, 13, WHITE)
    add_text(slide, "成员：______ / ______ / ______ / ______", 0.84, 5.72,
             6.0, 0.3, 11.5, RGBColor(0xC9, 0xD6, 0xD2))
    add_text(slide, "指导教师：______        2026 年 12 月 6 日", 0.84, 6.15,
             6.1, 0.3, 11, RGBColor(0xC9, 0xD6, 0xD2))
    rect(slide, 0.84, 6.62, 1.75, 0.38, GOLD, radius=0.2)
    add_text(slide, "现场演示 · 无录屏", 0.95, 6.69, 1.7, 0.25, 9.5, NAVY, True)
    notes(slide, "开场：各位老师好，我们是识矿乐园小组。我们的项目是一个面向儿童/初学者的矿石识别科普系统："
                 "用户拍照或上传矿石图片，系统返回 Top-3 识别结果、置信度和矿石知识卡；登录后还能收集图鉴、"
                 "查看记录和提交纠错。下面先讲需求与架构，再讲模型对比实验，最后现场演示。\n"
                 "（提醒：把成员姓名、指导教师、日期替换成真实信息。）")


def slide_toc(prs):
    slide = content_slide(prs, "CONTENTS", "目录")
    items = [
        ("01", "项目背景与需求分析", "角色、痛点、目标"),
        ("02", "系统架构与技术选型", "前后端分离 + 模型服务"),
        ("03", "系统功能与数据库", "功能闭环、5 张表"),
        ("04", "模型介绍与对比实验", "教师/学生/蒸馏/ResNet50"),
        ("05", "结果分析与项目亮点", "指标、混淆矩阵、创新点"),
        ("06", "总结展望与团队协作", "优势、不足、分工"),
    ]
    for i, (num, title, sub) in enumerate(items):
        col, row = i % 2, i // 2
        x = 0.7 + col * 6.15
        y = 1.55 + row * 1.72
        rect(slide, x, y, 5.75, 1.4, WHITE, line=LIGHT, radius=0.06)
        add_text(slide, num, x + 0.28, y + 0.25, 0.8, 0.6, 24, GOLD, True)
        add_text(slide, title, x + 1.15, y + 0.22, 4.3, 0.4, 16, NAVY, True)
        add_text(slide, sub, x + 1.15, y + 0.72, 4.3, 0.35, 10.5, GRAY)
    footer(slide, 2)
    notes(slide, "汇报顺序：先讲为什么做（需求）、怎么做（架构与技术）、做了什么（功能与数据库），"
                 "再用主要篇幅讲模型对比实验与结果，最后总结并现场演示。")


def slide_background(prs):
    slide = content_slide(prs, "01 / 项目背景", "从一块石头，到一堂科普课")
    add_text(slide, "为什么做“识矿乐园”", 0.6, 1.62, 5.9, 0.4, 16, TEAL, True)
    add_text(slide,
             "矿石种类多、外观相似，普通人很难仅凭肉眼判断；传统矿石图鉴以文字和静态图片为主，"
             "对儿童和初学者不够友好。我们希望把“识别”做成入口，把“知识”做成可收集的卡片，"
             "再用记录与纠错形成持续学习闭环。",
             0.6, 2.08, 5.85, 1.55, 12.2, DARK_GRAY, line_spacing=1.35)
    add_text(slide, "我们的三个判断", 0.6, 3.95, 5.8, 0.35, 13, NAVY, True)
    add_bullets(slide, [
        "识别是刚需：先告诉用户“这是什么”，再谈科普；",
        "科普要可玩：图鉴收集、知识卡、语音播报降低门槛；",
        "数据要治理：网图噪声大，先清洗再训练，指标才可信。",
    ], 0.6, 4.38, 5.9, 1.55, 10.8, DARK_GRAY, line_spacing=1.25)
    add_pic_fit(slide, ASSETS / "class_strip.png", 0.6, 6.05, 6.0, 0.95, bg=WHITE)

    cards = [
        ("识别门槛高", "方解石、石英、长石肉眼相似；\n颜色、光泽、条痕都容易混淆。", RUST),
        ("科普链路断", "知识散落在网页/书本；\n缺少“识别—解释—收集”的连续体验。", TEAL),
        ("网图噪声大", "训练图里混有首饰、仓库、广告、\n水印与错标，直接训练会学偏。", GOLD),
    ]
    for i, (title, body, color) in enumerate(cards):
        y = 1.62 + i * 1.58
        rect(slide, 6.95, y, 5.55, 1.38, WHITE, line=LIGHT, radius=0.06)
        rect(slide, 6.95, y, 0.08, 1.38, color, radius=0)
        add_text(slide, title, 7.2, y + 0.15, 4.9, 0.35, 13.5, NAVY, True)
        add_text(slide, body, 7.2, y + 0.55, 5.0, 0.7, 9.8, DARK_GRAY,
                 line_spacing=1.15)
    rect(slide, 6.95, 6.48, 5.55, 0.55, NAVY, radius=0.08)
    add_text(slide, "目标：拍照即识  →  知识卡  →  图鉴收集  →  纠错回流",
             7.12, 6.6, 5.2, 0.3, 10.5, WHITE, True)
    footer(slide, 3)
    notes(slide, "背景用一句话讲清：矿石识别难、科普体验弱、网图数据脏。"
                 "我们的目标不是做一个“炫技模型”，而是把识别、知识卡、图鉴、纠错串成闭环。")


def slide_roles(prs):
    slide = content_slide(prs, "01 / 需求分析", "三类角色，一条完整闭环")
    data = [
        ["角色", "核心诉求", "典型场景", "权限"],
        ["游客", "快速知道“这是什么”", "拍一张矿石照片", "识别（不保存）、看图鉴"],
        ["普通用户", "保存记录、收集图鉴、纠错", "登录后持续使用", "记录、图鉴进度、提交纠错"],
        ["管理员", "维护内容与数据质量", "处理纠错、管理知识卡", "用户/记录/纠错/知识卡管理"],
    ]
    add_table(slide, data, 0.6, 1.6, 12.1, 2.5,
              col_widths=[1.6, 3.7, 3.4, 3.4], font_size=11.5)

    stories = [
        ("“拍一张就能知道是什么”", "游客：低门槛、即时反馈", TEAL),
        ("“我想把矿石收集齐”", "用户：图鉴点亮、记录成长", GOLD),
        ("“错误要能被纠正”", "管理员：处理纠错、维护知识卡", RUST),
    ]
    for i, (quote, sub, color) in enumerate(stories):
        x = 0.6 + i * 4.08
        rect(slide, x, 4.45, 3.8, 1.45, WHITE, line=LIGHT, radius=0.08)
        add_text(slide, "“", x + 0.2, 4.5, 0.4, 0.5, 26, color, True)
        add_text(slide, quote, x + 0.55, 4.62, 3.05, 0.4, 12, NAVY, True)
        add_text(slide, sub, x + 0.55, 5.12, 3.05, 0.45, 9.5, GRAY)

    add_text(slide, "非功能要求", 0.6, 6.18, 1.4, 0.3, 10, GRAY, True)
    chips = ["识别响应 ≤ 2s", "PBKDF2 + HMAC Token", "MySQL / SQLite 可切换", "支持扩展到更多矿种"]
    for i, chip in enumerate(chips):
        x = 1.95 + i * 2.75
        rect(slide, x, 6.1, 2.55, 0.38, LIGHT, radius=0.18)
        add_text(slide, chip, x + 0.13, 6.17, 2.35, 0.25, 8.8, NAVY,
                 align=PP_ALIGN.CENTER)
    footer(slide, 4)
    notes(slide, "需求分析按角色讲：游客要低门槛，用户要留存与收集，管理员要治理。"
                 "底部四条是非功能要求，后面架构和数据库会对应落地。")


def slide_functions(prs):
    slide = content_slide(prs, "03 / 系统功能", "识别、科普、收集、治理")
    items = [
        ("拍一拍", "5 个模型可选；\nTop-3 + 置信度；\n低置信度提示重拍。", "01", TEAL),
        ("答题闯关", "随机/分类/每日/挑战；\n即时解析与辨别方法；\n错题自动收集。", "02", GOLD),
        ("知识卡 / 图鉴", "5 类知识卡；\n鉴别要点/易混矿物；\n掌握度点亮。", "03", RUST),
        ("错题本 / 学习数据", "错题回顾、再答一次；\n总正确率、各类掌握度；\n7 天趋势。", "04", TEAL),
        ("纠错闭环", "用户提交正确类别；\n管理员处理；\n错误样本可回流。", "05", GOLD),
        ("管理端", "数据概览；用户/记录；\n纠错/知识卡管理。", "06", RUST),
    ]
    for i, (title, body, num, color) in enumerate(items):
        col, row = i % 3, i // 3
        x = 0.6 + col * 4.12
        y = 1.6 + row * 2.35
        card(slide, x, y, 3.85, 2.1, num, title, body, accent=color)
    add_text(slide, "登录注册 · 多模型选择 · 答题统计 · 语音播报 · 管理端权限",
             0.6, 6.38, 12.0, 0.35, 10, GRAY, align=PP_ALIGN.CENTER)
    footer(slide, 5)
    notes(slide, "功能总览按“识别—答题—收集—治理”讲六个模块。"
                 "重点强调：拍一拍提供 5 个可选模型；答题把识别变成学习；错题和纠错让系统持续变好。")


def slide_arch(prs):
    slide = content_slide(prs, "02 / 系统架构", "前后端分离，模型服务内嵌")
    # 用户层
    rect(slide, 3.95, 1.55, 5.45, 0.55, NAVY, radius=0.1)
    add_text(slide, "用户层：浏览器 / 手机", 4.1, 1.64, 5.1, 0.3, 12, WHITE, True,
             align=PP_ALIGN.CENTER)
    arrow(slide, 6.52, 2.15, 0.28, 0.32, "down", GRAY)
    # 前端 / 后端
    rect(slide, 0.65, 2.55, 5.3, 1.15, WHITE, line=TEAL, radius=0.08)
    add_text(slide, "前端 SPA", 0.9, 2.68, 4.8, 0.3, 14, TEAL, True)
    add_text(slide, "Vue 3 + Vite + Vue Router + Axios\n组件化页面 / 响应式布局 / 拍照上传",
             0.9, 3.02, 4.8, 0.55, 9.5, DARK_GRAY, line_spacing=1.15)
    arrow(slide, 6.02, 2.98, 0.55, 0.28, "right", GRAY)
    add_text(slide, "REST / JSON", 5.52, 3.25, 0.95, 0.22, 7.2, GRAY)
    rect(slide, 6.65, 2.55, 5.95, 1.15, WHITE, line=GOLD, radius=0.08)
    add_text(slide, "后端 API", 6.9, 2.68, 5.4, 0.3, 14, RUST, True)
    add_text(slide, "FastAPI + Uvicorn + Pydantic\n路由：auth · ores · quiz · predict · models · admin",
             6.9, 3.02, 5.4, 0.55, 8.8, DARK_GRAY, line_spacing=1.15)
    # 业务小模块
    for i, name in enumerate(["auth", "ores", "quiz", "predict", "models", "admin"]):
        x = 6.65 + i * 0.96
        rect(slide, x, 3.95, 0.9, 0.38, PALE, line=LIGHT, radius=0.15)
        add_text(slide, name, x, 4.02, 0.9, 0.22, 7.2, NAVY,
                 align=PP_ALIGN.CENTER)
    # AI 服务 / ORM
    rect(slide, 6.65, 4.65, 2.8, 1.05, NAVY, radius=0.08)
    add_text(slide, "AI 服务 · 模型注册表", 6.85, 4.74, 2.5, 0.28, 10.5,
             WHITE, True)
    add_text(slide, "5 个模型可选\nTop-3 + 置信度", 6.85, 5.05, 2.5, 0.5,
             8.8, RGBColor(0xD9, 0xE6, 0xE2), line_spacing=1.1)
    rect(slide, 9.7, 4.65, 2.9, 1.05, WHITE, line=TEAL, radius=0.08)
    add_text(slide, "ORM / 业务", 9.9, 4.74, 2.5, 0.28, 12, TEAL, True)
    add_text(slide, "SQLAlchemy 2.x\n事务 / 权限 / 统计", 9.9, 5.05, 2.5, 0.5,
             8.8, DARK_GRAY, line_spacing=1.1)
    # 数据层
    rect(slide, 0.65, 6.15, 5.5, 0.7, WHITE, line=LIGHT, radius=0.08)
    add_text(slide, "数据层：MySQL 8 / SQLite", 0.9, 6.27, 5.0, 0.3, 11.5,
             NAVY, True)
    add_text(slide, "8 张表 + 本地媒体 media/uploads", 0.9, 6.55, 5.0, 0.2, 8.5,
             GRAY)
    rect(slide, 6.65, 6.15, 5.95, 0.7, WHITE, line=LIGHT, radius=0.08)
    add_text(slide, "媒体与知识卡", 6.9, 6.27, 5.4, 0.3, 11.5, NAVY, True)
    add_text(slide, "上传图片 / 知识卡 seed / 静态资源", 6.9, 6.55, 5.4, 0.2,
             8.5, GRAY)
    # 侧边说明
    add_text(slide, "关键设计", 0.75, 4.55, 5.2, 0.3, 11, RUST, True)
    add_bullets(slide, [
        "模型注册表懒加载 5 个模型，推理加锁；",
        "答题模块与模型解耦，题库来自训练集；",
        "SQLite 零配置演示，MySQL 用于正式部署。",
    ], 0.75, 4.92, 5.35, 1.05, 9.3, DARK_GRAY, line_spacing=1.15, space_after=2)
    footer(slide, 6)
    notes(slide, "架构一句话：浏览器里的 Vue SPA 通过 REST 调 FastAPI；后端既处理业务，也内嵌 "
                 "5 模型注册表（ResNet50 v2 / ResNet18 / 学生 / MobileNetV2 / 集成）；"
                 "SQLAlchemy 统一访问 MySQL/SQLite。模型懒加载，推理加锁。现场演示用 SQLite 版本。")


def slide_stack(prs):
    slide = content_slide(prs, "02 / 技术选型", "够用、可维护、能演示")
    data = [
        ["层", "技术", "选型理由"],
        ["前端", "Vue 3 + Vite + Axios", "组件化、开发快；SPA 交互顺滑"],
        ["后端", "FastAPI + Uvicorn", "异步、自动 OpenAPI 文档、类型校验"],
        ["ORM / DB", "SQLAlchemy + MySQL / SQLite", "一套代码两种部署；SQLite 零配置"],
        ["AI", "PyTorch + 5 模型注册表", "精度/速度/移动端可选；可继续训练"],
        ["安全", "PBKDF2 + HMAC Token", "无额外服务依赖；密码不落明文"],
        ["媒体", "Pillow + 本地 uploads", "轻量、易迁移；适合课程项目"],
    ]
    add_table(slide, data, 0.6, 1.65, 8.5, 4.35,
              col_widths=[1.5, 3.3, 3.7], font_size=10.5)
    rect(slide, 9.35, 1.65, 3.35, 4.35, WHITE, line=LIGHT, radius=0.08)
    add_text(slide, "部署形态", 9.6, 1.82, 2.8, 0.35, 13, TEAL, True)
    add_bullets(slide, [
        "前端：npm run dev / 静态构建",
        "后端：uvicorn app.main:app --port 8000",
        "数据库：MySQL 8 或 SQLite",
        "演示：SQLite + 预置账号",
    ], 9.6, 2.28, 2.85, 1.9, 8.8, DARK_GRAY, line_spacing=1.2, space_after=3)
    rect(slide, 9.55, 4.35, 2.95, 1.2, NAVY, radius=0.08)
    add_text(slide, "零配置演示", 9.75, 4.46, 2.55, 0.28, 10, GOLD, True)
    add_text(slide, "DATABASE_URL=\nsqlite:///./ore_recognition.db", 9.75, 4.78,
             2.55, 0.6, 7.8, WHITE, line_spacing=1.1)
    add_text(slide, "一套代码，两种数据库；不依赖外部服务即可答辩演示。",
             0.6, 6.25, 12.0, 0.35, 9.5, GRAY, align=PP_ALIGN.CENTER)
    footer(slide, 7)
    notes(slide, "技术选型强调“课程项目要能跑、能讲、能扩展”。前端 Vue3，后端 FastAPI，"
                 "数据库 MySQL/SQLite 可切换；安全用 PBKDF2 + HMAC Token，不引入额外服务。")


def slide_flow(prs):
    slide = content_slide(prs, "03 / 业务流程", "一次识别，五次交互")
    steps = [
        ("上传 / 拍照", "用户选择图片\n或调用摄像头"),
        ("图像预处理", "RGB 转换\n缩放 + 归一化"),
        ("模型推理", "ResNet18 / 集成\nTop-3 + 置信度"),
        ("知识卡匹配", "ore_key 对应\n硬度/光泽/条痕"),
        ("记录 / 图鉴", "登录后保存\n点亮收集进度"),
    ]
    for i, (title, body) in enumerate(steps):
        x = 0.55 + i * 2.55
        circle_num(slide, i + 1, x + 0.85, 1.65, 0.5,
                   TEAL if i % 2 == 0 else GOLD)
        rect(slide, x, 2.35, 2.25, 1.35, WHITE, line=LIGHT, radius=0.08)
        add_text(slide, title, x + 0.16, 2.48, 1.95, 0.35, 12.5, NAVY, True,
                 align=PP_ALIGN.CENTER)
        add_text(slide, body, x + 0.16, 2.9, 1.95, 0.65, 8.8, DARK_GRAY,
                 align=PP_ALIGN.CENTER, line_spacing=1.15)
        if i < 4:
            arrow(slide, x + 2.3, 2.85, 0.2, 0.25, "right", GRAY)

    rect(slide, 0.6, 4.35, 5.85, 0.85, PALE, line=LIGHT, radius=0.1)
    add_text(slide, "低置信度分支", 0.85, 4.45, 1.4, 0.28, 9.5, RUST, True)
    add_text(slide, "置信度低于阈值 → 提示“请换角度/光线重拍”，避免误导。",
             2.05, 4.5, 4.15, 0.5, 9.2, DARK_GRAY)
    rect(slide, 6.8, 4.35, 5.95, 0.85, PALE, line=LIGHT, radius=0.1)
    add_text(slide, "纠错分支", 7.05, 4.45, 1.2, 0.28, 9.5, TEAL, True)
    add_text(slide, "用户提交正确类别 → 管理员处理 → 错例可回流训练。",
             8.0, 4.5, 4.5, 0.5, 9.2, DARK_GRAY)
    add_text(slide, "识别不是终点：知识卡承接“是什么”，图鉴承接“还想看”，纠错承接“识别错了怎么办”。",
             0.6, 5.65, 12.1, 0.4, 10.5, NAVY, align=PP_ALIGN.CENTER)
    footer(slide, 8)
    notes(slide, "流程按五步讲，重点讲两个分支：低置信度保护、纠错回流。"
                 "这句话可以直接说：识别不是终点，知识卡、图鉴、纠错才是产品闭环。")


def slide_data(prs):
    slide = content_slide(prs, "04 / 数据", "5 类矿石，3229 张网图：先治理，再训练")
    add_pic_fit(slide, ASSETS / "class_strip.png", 0.55, 1.55, 6.15, 1.6,
                bg=WHITE)
    stats = [("3229", "原始图片"), ("2582", "训练集"), ("397", "过滤测试集"),
             ("2101", "清洗后训练")]
    for i, (num, label) in enumerate(stats):
        x = 0.55 + (i % 2) * 3.08
        y = 3.3 + (i // 2) * 0.9
        rect(slide, x, y, 2.9, 0.75, WHITE, line=LIGHT, radius=0.08)
        add_text(slide, num, x + 0.15, y + 0.08, 1.1, 0.35, 17, TEAL, True)
        add_text(slide, label, x + 1.2, y + 0.2, 1.55, 0.3, 9, GRAY)
    add_bullets(slide, [
        "原始 3229 张，按 8:2 划分：训练 2582 / 测试 647；",
        "测试集人工复核剔除广告、水印、无关图，保留 397 张；",
        "训练集分层切 15% 做验证：2101 / 387（清洗后）；",
        "清洗移除 94 张：教师高置信度反对 + 特征 cos<0.65。",
    ], 0.6, 5.2, 6.05, 1.5, 9.3, DARK_GRAY, line_spacing=1.2, space_after=2)

    add_pic_fit(slide, ASSETS / "noise_examples.png", 7.0, 1.55, 5.75, 1.55,
                bg=WHITE)
    add_text(slide, "网图噪声：文档、首饰、仓库、广告——直接训练会学偏",
             7.0, 3.13, 5.75, 0.28, 8.5, RUST, True)
    pipe = [
        ("教师模型打分", "高置信度反对 → 可疑"),
        ("特征离群检测", "ImageNet 特征 cos<0.65"),
        ("生成复核清单", "teacher_review.csv / HTML"),
        ("清洗后训练", "2101 训练 + 387 验证"),
    ]
    for i, (title, body) in enumerate(pipe):
        y = 3.55 + i * 0.68
        circle_num(slide, i + 1, 7.0, y + 0.05, 0.38, TEAL if i < 3 else GOLD,
                   size=11)
        add_text(slide, title, 7.55, y, 2.3, 0.28, 10, NAVY, True)
        add_text(slide, body, 9.55, y + 0.02, 3.1, 0.3, 8.5, GRAY)
    rect(slide, 7.0, 6.35, 5.75, 0.45, NAVY, radius=0.1)
    add_text(slide, "407 张可疑 → 94 张移除 → 313 张保留待复核",
             7.15, 6.44, 5.45, 0.25, 9, WHITE, True, align=PP_ALIGN.CENTER)
    footer(slide, 9)
    notes(slide, "数据页先讲规模，再讲治理。网图里确实有首饰、仓库、广告、文档，"
                 "所以我们用教师模型 + ImageNet 特征离群做初筛，生成复核清单，再训练。"
                 "清洗后训练集 2101、验证 387、测试 397，这组数字后面模型对比都用它。")


def slide_models_distill(prs):
    slide = content_slide(prs, "04 / 模型体系", "一个教师，一个轻量学生，一个集成")
    boxes = [
        (0.65, "ResNet18 教师", "ImageNet 预训练 / 160px\n11M 参数 / 24 epochs",
         WHITE, TEAL, DARK_GRAY),
        (4.55, "4 层 CNN 学生", "224px / 轻量\n只做 5 类分类",
         WHITE, GOLD, DARK_GRAY),
        (8.45, "集成模型", "教师 + 学生 logits 平均\n测试 69.52%",
         NAVY, GOLD, RGBColor(0xD9, 0xE6, 0xE2)),
    ]
    for x, title, body, fill, accent, body_color in boxes:
        rect(slide, x, 1.85, 3.35, 1.5, fill,
             line=(None if fill == NAVY else LIGHT), radius=0.08)
        add_text(slide, title, x + 0.2, 1.98, 2.95, 0.35, 13, accent, True)
        add_text(slide, body, x + 0.2, 2.38, 2.95, 0.7, 9, body_color,
                 line_spacing=1.2)
    arrow(slide, 4.08, 2.5, 0.32, 0.24, "right", GRAY)
    add_text(slide, "软标签", 3.92, 2.18, 0.8, 0.22, 7.5, GRAY,
             align=PP_ALIGN.CENTER)
    arrow(slide, 7.98, 2.5, 0.32, 0.24, "right", GRAY)
    add_text(slide, "logits", 7.82, 2.18, 0.8, 0.22, 7.5, GRAY,
             align=PP_ALIGN.CENTER)

    rect(slide, 0.65, 3.65, 6.4, 1.15, PALE, line=LIGHT, radius=0.08)
    add_text(slide, "蒸馏损失（T = 2.0，α = 0.7）", 0.85, 3.75, 5.8, 0.28,
             10, NAVY, True)
    add_text(slide, "L = α·CE(y, p_s) + (1-α)·T²·KL(p_t^T || p_s^T)",
             0.85, 4.1, 6.0, 0.5, 9, DARK_GRAY)
    rect(slide, 7.3, 3.65, 5.4, 1.15, WHITE, line=LIGHT, radius=0.08)
    add_text(slide, "为什么蒸馏", 7.5, 3.75, 4.9, 0.28, 10, NAVY, True)
    add_text(slide, "教师软标签包含类间相似度；\n学生参数更少，适合后续部署。",
             7.5, 4.08, 4.9, 0.55, 8.8, DARK_GRAY, line_spacing=1.2)

    metrics = [("教师", "70.28%", TEAL, "过滤测试集 397 张"),
               ("学生", "61.46%", GOLD, "过滤测试集 397 张"),
               ("集成", "69.52%", RUST, "过滤测试集 397 张")]
    for i, (name, value, color, sub) in enumerate(metrics):
        x = 0.65 + i * 4.1
        rect(slide, x, 5.15, 3.75, 1.0, WHITE, line=LIGHT, radius=0.08)
        add_text(slide, name, x + 0.2, 5.27, 1.1, 0.3, 9.5, GRAY)
        add_text(slide, value, x + 1.15, 5.12, 2.4, 0.5, 19, color, True)
        add_text(slide, sub, x + 1.15, 5.62, 2.4, 0.25, 7.8, GRAY)
    add_text(slide, "网站可选 5 个模型：ResNet50 v2 / ResNet18 / 蒸馏学生 / MobileNetV2 / 集成。",
             0.65, 6.45, 11.9, 0.3, 9.3, GRAY)
    footer(slide, 10)
    notes(slide, "模型体系讲三件事：教师 ResNet18 提供强特征；4 层 CNN 学生更轻量；"
                 "蒸馏用软标签把教师知识迁到学生；集成做 logits 平均。数字口径统一为过滤测试集 397 张。")


def slide_resnet50(prs):
    slide = content_slide(prs, "04 / 模型实验", "ResNet50：同一任务，两种训练策略")
    add_text(slide, "Keras 手写 ResNet50", 0.6, 1.6, 5.5, 0.35, 13, TEAL, True)
    add_text(slide, "conv1 + 4 个残差阶段（3/4/6/3）+ GAP + FC\n"
                    "224×224 / 23.6M 参数 / ImageNet 预训练",
             0.6, 2.0, 5.6, 0.6, 9.5, DARK_GRAY, line_spacing=1.15)
    specs = [
        ("v1", "原始数据 / lr 1e-3 / 15 epochs", "52.14%", RUST),
        ("v2", "清洗数据 / lr 3e-4 / 早停 + 标签平滑 + 类别权重", "71.54%", TEAL),
    ]
    for i, (name, body, acc, color) in enumerate(specs):
        y = 2.95 + i * 1.45
        rect(slide, 0.6, y, 5.65, 1.2, WHITE, line=LIGHT, radius=0.08)
        add_text(slide, name, 0.8, y + 0.12, 0.6, 0.35, 15, color, True)
        add_text(slide, body, 1.45, y + 0.14, 3.3, 0.35, 8.8, DARK_GRAY)
        add_text(slide, acc, 4.45, y + 0.2, 1.6, 0.45, 19, color, True,
                 align=PP_ALIGN.RIGHT)
        add_text(slide, "过滤测试集 397 张", 1.45, y + 0.58, 3.4, 0.25,
                 7.8, GRAY)
    add_text(slide, "关键改动：先清洗数据，再把学习率降下来，用早停/平滑/类别权重抑制噪声。",
             0.6, 6.02, 5.8, 0.35, 9.2, NAVY, line_spacing=1.15)
    add_text(slide, "另有 MobileNetV2：冻结-解冻迁移，测试 69.5%，用于移动端。",
             0.6, 6.45, 5.8, 0.3, 8.3, GRAY)
    add_pic_fit(slide, ASSETS / "val_compare.png", 6.55, 1.6, 6.15, 4.6,
                bg=WHITE)
    rect(slide, 6.55, 6.32, 6.15, 0.5, NAVY, radius=0.1)
    add_text(slide, "验证集最佳：49.9% → 68.2%；测试集 52.14% → 71.54%",
             6.7, 6.43, 5.9, 0.28, 9.5, WHITE, True, align=PP_ALIGN.CENTER)
    footer(slide, 11)
    notes(slide, "这页讲 ResNet50 的两次实验：v1 原始数据、学习率 1e-3，测试 52.14%；"
                 "v2 清洗数据、3e-4、早停、标签平滑、类别权重，测试 71.54%。"
                 "注意 v1 的测试数字是原始测试集，v2 是过滤测试集，报告里要说明口径。")


def slide_compare(prs):
    slide = content_slide(prs, "04 / 模型对比", "5 个网站可选模型")
    data = [
        ["#", "模型", "输入", "测试集", "Top-1"],
        ["1", "ResNet50 v2", "224", "过滤 397", "71.54%"],
        ["2", "ResNet18", "224", "过滤 397", "70.28%"],
        ["3", "MobileNetV2", "224", "过滤 397", "69.52%"],
        ["4", "集成（教师+学生）", "160/224", "过滤 397", "69.52%"],
        ["5", "蒸馏学生 CNN", "224", "过滤 397", "61.46%"],
    ]
    add_table(slide, data, 0.55, 1.6, 6.45, 3.45,
              col_widths=[0.4, 2.35, 0.9, 1.25, 1.25], font_size=9.5,
              first_col_bold=True)
    add_text(slide, "教师完整测试集 648 张为 61.88%（见混淆矩阵）；5 个模型统一使用过滤"
                    "测试集 397 张，均为网站可选。",
             0.6, 5.25, 6.35, 0.5, 7.8, GRAY, line_spacing=1.15)
    add_text(slide, "MobileNetV2：深度可分离卷积 + 冻结/解冻微调；集成：教师+学生融合。",
             0.6, 5.75, 6.3, 0.5, 7.5, GRAY, line_spacing=1.15)
    add_pic_fit(slide, ASSETS / "model_compare.png", 7.05, 1.55, 5.7, 4.2,
                bg=WHITE)
    rect(slide, 7.05, 5.95, 5.7, 0.85, NAVY, radius=0.08)
    add_text(slide, "最佳：ResNet50 v2 71.54%", 7.2, 6.05, 3.0, 0.3, 12, GOLD, True)
    add_text(slide, "5 个模型均 ≥61.5%；MobileNetV2 仅约 8.8MB",
             7.2, 6.42, 5.4, 0.28, 8.5, WHITE)
    footer(slide, 12)
    notes(slide, "这是核心对比页。网站可选 5 个模型：ResNet50 v2、ResNet18、MobileNetV2、"
                 "集成、蒸馏学生。所有模型统一在过滤测试集 397 张上评估；教师完整测试集 648 张为 61.88%。"
                 "集成是教师+学生平均，69.52%。")


def slide_analysis(prs):
    slide = content_slide(prs, "05 / 结果分析", "模型学到了什么，还差什么")
    add_pic_fit(slide, ASSETS / "confusion_fit.png", 0.55, 1.55, 5.4, 4.55,
                bg=WHITE)
    add_text(slide, "ResNet18 教师 · 完整测试集 648 张 · 61.88%",
             0.6, 6.15, 5.3, 0.3, 8.5, GRAY)
    add_bullets(slide, [
        "方解石/石英/长石互相混淆：外观接近，长石样本最少（368 张原始 / 250 张训练），最易被误判；",
        "黄铁矿/赤铁矿特征明显，召回更高；",
        "网图噪声（首饰、仓库、广告、文档）会同时拉低训练与评估；",
        "清洗 + 3e-4 + 早停 + 标签平滑 + 类别权重：v1 52.14% → v2 71.54%；",
        "局限：只有 5 类、过滤测试集 397 张，指标存在方差，不能外推到所有矿石。",
    ], 6.25, 1.75, 6.35, 3.45, 9.8, DARK_GRAY, line_spacing=1.25, space_after=6)
    stats = [("v1", "52.14%", RUST, 6.25), ("v2", "71.54%", TEAL, 8.95)]
    for name, value, color, x in stats:
        rect(slide, x, 5.35, 2.45, 0.62, WHITE, line=LIGHT, radius=0.08)
        add_text(slide, name, x + 0.15, 5.43, 0.5, 0.3, 10, GRAY)
        add_text(slide, value, x + 0.68, 5.33, 1.65, 0.45, 18, color, True,
                 align=PP_ALIGN.RIGHT)
    add_text(slide, "+19.4 pts", 11.55, 5.42, 1.0, 0.3, 10, TEAL, True,
             align=PP_ALIGN.CENTER)
    rect(slide, 6.25, 6.15, 6.3, 0.6, PALE, line=LIGHT, radius=0.08)
    add_text(slide, "结论：模型不是“越深越好”，数据质量与训练策略对结果影响更大。",
             6.42, 6.28, 5.95, 0.3, 9.3, NAVY, True)
    footer(slide, 13)
    notes(slide, "分析页用混淆矩阵讲三件事：哪些类易混、数据噪声的影响、v1 到 v2 的关键改动。"
                 "最后一句要讲：模型不是越深越好，数据治理和训练策略同样关键。")


def slide_db(prs):
    slide = content_slide(prs, "03 / 数据库", "8 张表，支撑识别—答题—图鉴—纠错")

    def db_card(x, y, w, h, name, fields, color=TEAL):
        rect(slide, x, y, w, h, WHITE, line=LIGHT, radius=0.06)
        rect(slide, x, y, w, 0.38, color, radius=0.06)
        add_text(slide, name, x + 0.15, y + 0.07, w - 0.3, 0.25, 10, WHITE, True)
        add_text(slide, "\n".join(fields), x + 0.15, y + 0.46, w - 0.3,
                 h - 0.5, 8.2, DARK_GRAY, line_spacing=1.18)

    db_card(0.55, 1.55, 3.1, 2.25, "users", [
        "id  PK", "username  unique", "password_hash", "nickname",
        "is_admin", "created_at"], TEAL)
    db_card(4.0, 1.55, 3.15, 2.25, "recognition_records", [
        "id  PK", "user_id  FK → users", "image_path", "label",
        "confidence", "created_at"], GOLD)
    db_card(7.55, 1.55, 3.15, 2.25, "badcases", [
        "id  PK", "user_id  FK → users", "record_id  FK / unique",
        "pred_label", "correct_label", "handled"], RUST)
    db_card(0.55, 4.15, 3.1, 2.1, "user_collection", [
        "id  PK", "user_id  FK → users", "ore_key", "created_at",
        "unique(user_id, ore_key)"], TEAL)
    db_card(7.55, 4.15, 3.15, 2.1, "ore_cards", [
        "id  PK", "ore_key  unique", "name / pinyin", "hardness / luster",
        "streak / fun_fact"], GOLD)
    rect(slide, 4.0, 4.15, 3.15, 2.1, PALE, line=LIGHT, radius=0.06)
    add_text(slide, "关系与约束", 4.2, 4.3, 2.75, 0.3, 10, NAVY, True)
    add_text(slide, "users 1 : N recognition_records\n"
                    "users 1 : N badcases\n"
                    "recognition_records 1 : 0..1 badcases\n"
                    "users 1 : N user_collection\n"
                    "ore_cards 1 : N user_collection（ore_key）",
             4.2, 4.68, 2.8, 1.4, 8.2, DARK_GRAY, line_spacing=1.25)

    connector(slide, 3.65, 2.3, 4.0, 2.3, GRAY, 1.0)
    add_text(slide, "1 : N", 3.67, 2.02, 0.4, 0.2, 7, GRAY)
    connector(slide, 7.15, 2.3, 7.55, 2.3, GRAY, 1.0)
    add_text(slide, "1 : 0..1", 7.1, 2.02, 0.6, 0.2, 7, GRAY)
    connector(slide, 2.15, 3.8, 2.15, 4.15, GRAY, 1.0)
    add_text(slide, "1 : N", 2.2, 3.86, 0.4, 0.2, 7, GRAY)
    add_text(slide, "答题新增 3 张：quiz_questions（题库）· quiz_sessions（场次）· "
                    "quiz_attempts（每题记录/错题来源）",
             0.6, 6.45, 12.1, 0.28, 8.2, GRAY, align=PP_ALIGN.CENTER)
    add_text(slide, "游客可识别不写记录（user_id 可空）；登录后保存答题与记录，并解锁图鉴。",
             0.6, 6.75, 12.1, 0.28, 8.2, GRAY, align=PP_ALIGN.CENTER)
    footer(slide, 14)
    notes(slide, "数据库讲 5 张表：users 账号与角色，ore_cards 知识卡，recognition_records 识别记录，"
                 "badcases 纠错，user_collection 图鉴收集。重点讲两个唯一约束：badcases.record_id 唯一，"
                 "user_collection(user_id, ore_key) 唯一；游客识别 user_id 可空。")


def slide_demo(prs):
    slide = content_slide(prs, "06 / 现场演示", "从一张照片，到一次学习")
    rect(slide, 10.4, 1.02, 2.35, 0.36, RED, radius=0.2)
    add_text(slide, "现场操作 · 不使用录屏", 10.5, 1.09, 2.15, 0.22, 8.5,
             WHITE, True, align=PP_ALIGN.CENTER)
    steps = [
        ("首页 → 拍一拍", "选 v2，上传方解石图片"),
        ("查看识别结果", "Top-3、置信度、知识卡"),
        ("登录 → 答题", "随机练 2 题，看解析"),
        ("学习数据 / 错题本", "正确率、各类掌握度、错题"),
        ("管理员登录", "数据概览 / 纠错 / 知识卡"),
        ("模型对比", "切换 5 个模型看区别"),
    ]
    for i, (title, body) in enumerate(steps):
        y = 1.55 + i * 0.7
        circle_num(slide, i + 1, 0.65, y + 0.02, 0.36, TEAL if i < 4 else GOLD,
                   size=10)
        add_text(slide, title, 1.15, y, 3.2, 0.28, 10.5, NAVY, True)
        add_text(slide, body, 1.15, y + 0.28, 3.6, 0.26, 8.5, GRAY)
    # 截图占位
    placeholders = [
        (7.15, 1.55, "首页 / 拍一拍", "替换现场截图"),
        (9.85, 1.55, "识别结果 + 知识卡", "替换现场截图"),
        (7.15, 4.05, "答题 / 解析", "替换现场截图"),
        (9.85, 4.05, "学习数据 / 管理端", "替换现场截图"),
    ]
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    for x, y, title, sub in placeholders:
        rect(slide, x, y, 2.45, 2.1, WHITE, line=GRAY, radius=0.06,
             dash=MSO_LINE_DASH_STYLE.DASH)
        add_text(slide, title, x + 0.1, y + 0.85, 2.25, 0.3, 9.5, NAVY, True,
                 align=PP_ALIGN.CENTER)
        add_text(slide, sub, x + 0.1, y + 1.2, 2.25, 0.25, 8, GRAY,
                 align=PP_ALIGN.CENTER)
    rect(slide, 7.15, 6.35, 5.15, 0.45, PALE, line=LIGHT, radius=0.08)
    add_text(slide, "兜底：SQLite 模式 + admin/123456 + 本地测试图",
             7.25, 6.44, 4.95, 0.25, 8.5, RUST, True, align=PP_ALIGN.CENTER)
    footer(slide, 15)
    notes(slide, "这一页是现场演示路线。开场先确认后端/前端已启动，用 SQLite 版本兜底。"
                 "演示顺序：拍一拍选 ResNet50 v2 识别方解石 → Top-3/知识卡 → 登录 → 随机答题 2 题看解析 "
                 "→ 学习数据/错题本 → 管理员数据/纠错 → 模型对比切换 5 个模型。"
                 "严格现场操作，不播视频；截图位置答辩前替换成你们的真实界面。")


def slide_highlights(prs):
    slide = content_slide(prs, "05 / 项目亮点", "模型、数据、产品、工程四条线")
    items = [
        ("模型选择", "5 个可选模型：ResNet50 v2 / ResNet18 / 学生 /\nMobileNetV2 / 集成；一句话讲清区别。", "01", TEAL),
        ("数据治理", "教师复核 + ImageNet 特征离群 + HTML 复核清单；\n清洗移除 94 张，训练集 2101 张。", "02", GOLD),
        ("产品闭环", "识别 → 知识卡 → 答题 → 错题 → 图鉴；\n游客低门槛，登录后留存。", "03", RUST),
        ("工程化", "Vue3 + FastAPI + MySQL/SQLite；\n前后端分离、SQLite 零配置演示、管理端。", "04", TEAL),
    ]
    metrics = [("5 类", "矿石"), ("8 张", "数据库表"),
               ("5 个", "可选模型"), ("71.54%", "最佳 Top-1")]
    for i, (title, body, num, color) in enumerate(items):
        x = 0.7 + (i % 2) * 6.15
        y = 1.65 + (i // 2) * 2.2
        card(slide, x, y, 5.75, 1.95, num, title, body, accent=color)
    for i, (num, label) in enumerate(metrics):
        x = 0.7 + i * 3.08
        rect(slide, x, 6.15, 2.85, 0.6, NAVY, radius=0.1)
        add_text(slide, num, x + 0.15, 6.22, 1.25, 0.35, 15, GOLD, True)
        add_text(slide, label, x + 1.4, 6.27, 1.3, 0.25, 8.5, WHITE)
    footer(slide, 16)
    notes(slide, "亮点四条线：模型选择、数据治理、产品闭环、工程化。"
                 "数字：5 类矿石、8 张表、5 个可选模型、最佳 71.54%。")


def slide_summary(prs):
    slide = content_slide(prs, "06 / 总结展望", "优势、不足与下一步")
    cols = [
        ("优势", [
            "全栈闭环：数据—模型—API—前端—管理端",
            "5 模型可选：ResNet50 v2 / ResNet18 / 学生 / MobileNetV2 / 集成",
            "体验完整：识别、答题、错题、图鉴、纠错",
            "工程可演示：SQLite 零配置、前后端分离",
        ], TEAL),
        ("不足", [
            "数据噪声大，5 类以外无法识别",
            "方解石/石英/长石仍易混，长石样本少",
            "题库 500 道，需持续扩充与人工复核",
            "过滤测试集仅 397 张，指标有方差",
            "模型服务单实例，未做移动端/离线部署",
        ], RUST),
        ("展望", [
            "扩充矿种与高质量样本，持续清洗",
            "尝试 ConvNeXt/ViT、ResNet50 蒸馏与量化",
            "纠错数据回流，做在线增量训练",
            "小程序/离线端，降低使用门槛",
        ], GOLD),
    ]
    for i, (title, bullets, color) in enumerate(cols):
        x = 0.6 + i * 4.1
        rect(slide, x, 1.6, 3.85, 4.55, WHITE, line=LIGHT, radius=0.08)
        rect(slide, x, 1.6, 3.85, 0.5, color, radius=0.08)
        add_text(slide, title, x + 0.2, 1.7, 3.4, 0.3, 13, WHITE, True)
        add_bullets(slide, bullets, x + 0.22, 2.3, 3.4, 3.6, 9.2, DARK_GRAY,
                    bullet_color=color, line_spacing=1.22, space_after=7)
    rect(slide, 0.6, 6.35, 12.1, 0.45, NAVY, radius=0.1)
    add_text(slide, "让每一次识别，都成为一次发现。", 0.8, 6.44, 11.7, 0.28,
             11, GOLD, True, align=PP_ALIGN.CENTER)
    footer(slide, 17)
    notes(slide, "总结按优势、不足、展望三栏讲，不要只讲优点。不足要主动说：数据噪声、类别相似、测试集小。"
                 "展望给 3 个可执行方向：扩数据、模型升级/量化、纠错回流。")


def slide_team(prs):
    slide = content_slide(prs, "06 / 团队协作", "从数据到上线，一起把项目跑通")
    data = [
        ["成员", "分工", "主要产出"],
        ["成员 A", "数据采集/清洗/模型", "数据集、训练脚本、模型对比"],
        ["成员 B", "后端/数据库", "FastAPI、5 张表、接口"],
        ["成员 C", "前端/交互", "Vue 页面、图鉴、管理端"],
        ["成员 D", "测试/文档/答辩", "测试用例、README、PPT"],
    ]
    add_table(slide, data, 0.6, 1.6, 6.05, 2.75,
              col_widths=[1.1, 2.2, 2.75], font_size=9.8)
    add_text(slide, "阶段推进", 0.6, 4.65, 1.2, 0.3, 10, TEAL, True)
    stages = ["需求", "数据", "模型", "前后端", "联调", "验收"]
    for i, stage in enumerate(stages):
        x = 0.65 + i * 1.0
        circle_num(slide, i + 1, x, 5.05, 0.4, TEAL if i < 5 else GOLD, size=9)
        add_text(slide, stage, x - 0.08, 5.5, 0.6, 0.25, 8, GRAY,
                 align=PP_ALIGN.CENTER)
    from pptx.enum.dml import MSO_LINE_DASH_STYLE
    placeholders = [
        (7.0, 1.6, "开发讨论"),
        (9.75, 1.6, "前后端联调"),
        (7.0, 4.0, "测试现场"),
        (9.75, 4.0, "答辩准备"),
    ]
    for x, y, label in placeholders:
        rect(slide, x, y, 2.5, 2.05, WHITE, line=GRAY, radius=0.06,
             dash=MSO_LINE_DASH_STYLE.DASH)
        add_text(slide, "照片占位", x + 0.1, y + 0.75, 2.3, 0.3, 9.5, NAVY,
                 True, align=PP_ALIGN.CENTER)
        add_text(slide, label, x + 0.1, y + 1.15, 2.3, 0.3, 8, GRAY,
                 align=PP_ALIGN.CENTER)
    rect(slide, 7.0, 6.25, 5.25, 0.4, PALE, line=LIGHT, radius=0.08)
    add_text(slide, "答辩要求：请替换为真实小组开发合作照片，不要用网图。",
             7.1, 6.33, 5.05, 0.25, 8.2, RUST, True, align=PP_ALIGN.CENTER)
    footer(slide, 18)
    notes(slide, "团队页按分工和阶段讲，强调每个人都参与了从数据到演示的完整链路。"
                 "答辩前务必把四个照片占位替换成真实的小组开发/联调/测试照片；这是老师的明确要求。")


def slide_end(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, NAVY)
    add_pic_fit(slide, ASSETS / "cover_ore.png", 8.6, 0, 4.73, H, bg=NAVY)
    rect(slide, 8.57, 0, 0.04, H, GOLD)
    add_text(slide, "THANK YOU", 0.9, 2.0, 7.0, 0.4, 12, GOLD, True)
    add_text(slide, "感谢聆听", 0.85, 2.45, 7.0, 0.9, 42, WHITE, True)
    add_text(slide, "欢迎现场体验「识矿乐园」", 0.9, 3.55, 7.0, 0.45, 18,
             RGBColor(0xD9, 0xE6, 0xE2))
    rect(slide, 0.92, 4.25, 1.5, 0.045, GOLD)
    add_text(slide, "Q & A", 0.9, 4.55, 3.0, 0.45, 20, GOLD, True)
    add_text(slide, "小组成员：______ / ______ / ______ / ______", 0.9, 5.55,
             7.0, 0.3, 11, RGBColor(0xC9, 0xD6, 0xD2))
    add_text(slide, "2026 年 12 月 6 日", 0.9, 5.95, 4.0, 0.3, 10,
             RGBColor(0xC9, 0xD6, 0xD2))
    notes(slide, "收尾：感谢老师，欢迎现场体验。答辩结束后如果老师要追问，优先回答数据噪声、"
                 "测试集口径、集成评估三个问题。")


def main():
    prs = Presentation()
    prs.slide_width = Inches(W)
    prs.slide_height = Inches(H)
    slide_cover(prs)
    slide_toc(prs)
    slide_background(prs)
    slide_roles(prs)
    slide_functions(prs)
    slide_arch(prs)
    slide_stack(prs)
    slide_flow(prs)
    slide_data(prs)
    slide_models_distill(prs)
    slide_resnet50(prs)
    slide_compare(prs)
    slide_analysis(prs)
    slide_db(prs)
    slide_demo(prs)
    slide_highlights(prs)
    slide_summary(prs)
    slide_team(prs)
    slide_end(prs)
    prs.save(OUT)
    print("saved:", OUT, "slides:", len(prs.slides))


if __name__ == "__main__":
    main()
