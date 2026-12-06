# -*- coding: utf-8 -*-
"""按《深度学习综合实践》报告书模板生成完整报告。

用法：
    python presentation/build_report.py

输入：
    presentation/report_assets/report_template.docx  （由原 .doc 转换而来）
    presentation/report_content_part1.py ~ part4.py
    presentation/report_assets/、presentation/report_shots/ 下的图片

输出：
    presentation/《深度学习综合实践》报告书-识矿乐园.docx
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import docx
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "presentation" / "report_assets"
TEMPLATE = ASSETS / "report_template.docx"
OUTPUT = ROOT / "presentation" / "《深度学习综合实践》报告书-识矿乐园.docx"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_content_part1 as part1  # noqa: E402
import report_content_part2 as part2  # noqa: E402
import report_content_part3 as part3  # noqa: E402
import report_content_part4 as part4  # noqa: E402

CHAPTERS = part1.CHAPTERS + part2.CHAPTERS + part3.CHAPTERS + part4.CHAPTERS

CONTENT_WIDTH_CM = 14.6
BODY_FONT = "宋体"
LATIN_FONT = "Times New Roman"
HEAD_FONT = "黑体"


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------
def set_run_font(run, ascii_font=LATIN_FONT, eastasia_font=BODY_FONT,
                 size=12, bold=False, color=None):
    run.font.name = ascii_font
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), eastasia_font)


def set_style_font(style, ascii_font=LATIN_FONT, eastasia_font=BODY_FONT,
                   size=12, bold=False):
    style.font.name = ascii_font
    style.font.size = Pt(size)
    style.font.bold = bold
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), eastasia_font)


def _field_char(paragraph, kind, instr=None, placeholder="1"):
    """在段落中按 Word 域结构追加 begin/instr/separate/text/end。"""
    begin_run = paragraph.add_run()
    set_run_font(begin_run, LATIN_FONT, BODY_FONT, 9)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    begin_run._r.append(begin)

    instr_run = paragraph.add_run()
    set_run_font(instr_run, LATIN_FONT, BODY_FONT, 9)
    instr_el = OxmlElement("w:instrText")
    instr_el.set(qn("xml:space"), "preserve")
    instr_el.text = instr or ""
    instr_run._r.append(instr_el)

    sep_run = paragraph.add_run()
    set_run_font(sep_run, LATIN_FONT, BODY_FONT, 9)
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    sep_run._r.append(sep)

    text_run = paragraph.add_run(placeholder)
    set_run_font(text_run, LATIN_FONT, BODY_FONT, 9)

    end_run = paragraph.add_run()
    set_run_font(end_run, LATIN_FONT, BODY_FONT, 9)
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    end_run._r.append(end)


def add_page_field(paragraph, prefix="第 ", suffix=" 页"):
    """在段落中插入 PAGE 域。"""
    p = paragraph
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if prefix:
        r = p.add_run(prefix)
        set_run_font(r, LATIN_FONT, BODY_FONT, 9)
    _field_char(p, "PAGE", " PAGE ", "1")
    if suffix:
        r = p.add_run(suffix)
        set_run_font(r, LATIN_FONT, BODY_FONT, 9)


def set_cell_text(cell, text, bold=False, size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER):
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    # 清理默认段落
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(1)
    pf.space_after = Pt(1)
    pf.line_spacing = 1.0
    pf.first_line_indent = 0
    run = p.add_run(str(text))
    set_run_font(run, LATIN_FONT, BODY_FONT, size, bold=bold)


def shade_cell(cell, fill="F2F2F2"):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(table, top=20, bottom=20, left=70, right=70):
    tbl_pr = table._tbl.tblPr
    tbl_cell_mar = OxmlElement("w:tblCellMar")
    for name, value in (("top", top), ("left", left),
                        ("bottom", bottom), ("right", right)):
        el = OxmlElement(f"w:{name}")
        el.set(qn("w:w"), str(value))
        el.set(qn("w:type"), "dxa")
        tbl_cell_mar.append(el)
    tbl_pr.append(tbl_cell_mar)


# --------------------------------------------------------------------------
# 样式
# --------------------------------------------------------------------------
def prepare_styles(doc):
    styles = doc.styles

    # 正文
    body = styles.add_style("ReportBody", WD_STYLE_TYPE.PARAGRAPH)
    body.base_style = styles["Normal"]
    set_style_font(body, LATIN_FONT, BODY_FONT, 12)
    pf = body.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.first_line_indent = Pt(24)
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)

    # 图表标题
    cap = styles.add_style("ReportCaption", WD_STYLE_TYPE.PARAGRAPH)
    cap.base_style = styles["Normal"]
    set_style_font(cap, LATIN_FONT, BODY_FONT, 10.5)
    pf = cap.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.first_line_indent = 0
    pf.line_spacing = 1.0
    pf.space_before = Pt(4)
    pf.space_after = Pt(4)

    # 代码标题（左对齐、加粗、五号）
    codecap = styles.add_style("ReportCodeCaption", WD_STYLE_TYPE.PARAGRAPH)
    codecap.base_style = styles["Normal"]
    set_style_font(codecap, LATIN_FONT, BODY_FONT, 10.5, bold=True)
    pf = codecap.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.first_line_indent = 0
    pf.line_spacing = 1.0
    pf.space_before = Pt(6)
    pf.space_after = Pt(2)

    # 代码：参考《程序代码的处理》中“0代码”的方框样式；
    # 字号略缩小并减少缩进，避免长代码行大面积回绕。
    code = styles.add_style("ReportCode", WD_STYLE_TYPE.PARAGRAPH)
    code.base_style = styles["Normal"]
    set_style_font(code, "Consolas", BODY_FONT, 8.5)
    pf = code.paragraph_format
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    pf.first_line_indent = 0
    pf.left_indent = Pt(8)
    pf.right_indent = Pt(0)
    pf.line_spacing = Pt(11)
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.keep_together = False

    ppr = code.element.get_or_add_pPr()
    pbdr = OxmlElement("w:pBdr")
    for edge, space in (("top", 1), ("left", 4), ("bottom", 1), ("right", 4)):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "8")
        el.set(qn("w:space"), str(space))
        el.set(qn("w:color"), "auto")
        pbdr.append(el)
    # pBdr 应位于 pPr 中 ind/spacing 之前，这里插入到最前面
    ppr.insert(0, pbdr)

    # 标题样式：黑体，黑色
    for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)):
        st = styles[name]
        set_style_font(st, LATIN_FONT, HEAD_FONT, size, bold=True)
        st.font.color.rgb = RGBColor(0, 0, 0)

    # 目录：按模板说明统一为黑体四号、1.5 倍行距
    for name in ("toc 1", "toc 2", "toc 3"):
        st = styles[name]
        set_style_font(st, LATIN_FONT, HEAD_FONT, 14, bold=False)
        st.font.color.rgb = RGBColor(0, 0, 0)
        pf = st.paragraph_format
        pf.line_spacing = 1.5
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)


# --------------------------------------------------------------------------
# 内容块
# --------------------------------------------------------------------------
def add_body(doc, text):
    p = doc.add_paragraph(style="ReportBody")
    r = p.add_run(text)
    set_run_font(r, LATIN_FONT, BODY_FONT, 12)
    return p


def add_heading(doc, text, level, page_break=False):
    style = f"Heading {level}"
    p = doc.add_paragraph(style=style)
    if level == 1:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(18)
        p.paragraph_format.page_break_before = page_break
    elif level == 2:
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
    else:
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    set_run_font(r, LATIN_FONT, HEAD_FONT, 16 if level == 1 else (14 if level == 2 else 12),
                 bold=True, color=RGBColor(0, 0, 0))
    return p


def add_caption(doc, text):
    p = doc.add_paragraph(style="ReportCaption")
    r = p.add_run(text)
    set_run_font(r, LATIN_FONT, BODY_FONT, 10.5)
    return p


def add_figure(doc, rel_path, caption, width_cm):
    path = ROOT / rel_path
    if not path.exists():
        raise FileNotFoundError(path)
    width_cm = min(width_cm, CONTENT_WIDTH_CM)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.first_line_indent = 0
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption)


def add_table(doc, caption, headers, rows, widths=None):
    cap = add_caption(doc, caption)
    cap.paragraph_format.keep_with_next = True
    ncols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    if widths is None or len(widths) != ncols:
        widths = [1.0] * ncols
    total = sum(widths)
    widths = [w / total * CONTENT_WIDTH_CM for w in widths]

    # 固定布局 + 表格总宽（autofit=False 已写入 tblLayout）
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(int(CONTENT_WIDTH_CM * 567)))
    tbl_w.set(qn("w:type"), "dxa")

    for j, w in enumerate(widths):
        table.columns[j].width = Cm(w)
    for i, row in enumerate(table.rows):
        for j, cell in enumerate(row.cells):
            cell.width = Cm(widths[j])

    set_cell_margins(table)

    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        set_cell_text(cell, h, bold=True, size=10.5)
        shade_cell(cell)
    # 表头跨页重复
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    tr_pr.append(th)

    for i, row in enumerate(rows, start=1):
        for j, value in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if len(str(value)) > 12 else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(table.rows[i].cells[j], value, size=10.5, align=align)

    # 行内不跨页；小表尽量整表放在同一页
    keep_together = len(rows) <= 5
    for i, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.insert(0, cant)
        if keep_together and i < len(table.rows) - 1:
            for cell in row.cells:
                for para in cell.paragraphs:
                    para.paragraph_format.keep_with_next = True

    # 表后留一点空
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 1.0
    return table


def read_lines(rel_path, ranges):
    path = ROOT / rel_path
    lines = path.read_text(encoding="utf-8").splitlines()
    result = []
    for idx, (start, end) in enumerate(ranges):
        if idx:
            result.append("# ...")
        result.extend(lines[start - 1:end])
    # 少数超长代码行在 A4 版面内手动折行，避免 Word 把行尾甩到下一行开头
    formatted = []
    for line in result:
        stripped = line.strip()
        indent = line[:len(line) - len(line.lstrip())]
        if stripped.startswith("transforms.RandomResizedCrop(IMG_SIZE"):
            formatted.append(indent + "transforms.RandomResizedCrop(")
            formatted.append(indent + "    IMG_SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.25)),")
        elif stripped.startswith("transforms.ColorJitter(brightness"):
            formatted.append(indent + "transforms.ColorJitter(")
            formatted.append(indent + "    brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),")
        else:
            formatted.append(line)

    # 去掉空行和纯空白行，保持代码框紧凑
    cleaned = []
    for line in formatted:
        if not line.strip():
            continue
        cleaned.append(line.rstrip())
    return cleaned


def add_code(doc, caption, rel_path, ranges):
    p = doc.add_paragraph(style="ReportCodeCaption")
    p.paragraph_format.keep_with_next = True
    r = p.add_run(caption)
    set_run_font(r, LATIN_FONT, BODY_FONT, 10.5, bold=True)
    lines = read_lines(rel_path, ranges)
    keep_together = len(lines) <= 36
    for i, line in enumerate(lines):
        cp = doc.add_paragraph(style="ReportCode")
        if keep_together and i < len(lines) - 1:
            cp.paragraph_format.keep_with_next = True
        run = cp.add_run(line)
        set_run_font(run, "Consolas", BODY_FONT, 8.5)
        # 保留行首空格
        t = run._r.find(qn("w:t"))
        if t is not None:
            t.set(qn("xml:space"), "preserve")


def add_photo_placeholder(doc, text):
    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(CONTENT_WIDTH_CM)
    cell = table.rows[0].cells[0]
    cell.width = Cm(CONTENT_WIDTH_CM)
    tr = table.rows[0]._tr
    tr_pr = tr.get_or_add_trPr()
    tr_height = OxmlElement("w:trHeight")
    tr_height.set(qn("w:val"), str(int(8.5 * 567)))
    tr_height.set(qn("w:hRule"), "atLeast")
    tr_pr.append(tr_height)
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    for i, line in enumerate(text.split("\n")):
        if i:
            p.add_run().add_break()
        r = p.add_run(line)
        set_run_font(r, LATIN_FONT, BODY_FONT, 12, bold=(i == 0))
    shade_cell(cell, "FAFAFA")


# --------------------------------------------------------------------------
# 模板处理
# --------------------------------------------------------------------------
def fill_cover(doc):
    def find_para(label):
        for p in doc.paragraphs:
            if p.text.replace(" ", "").startswith(label):
                return p
        return None

    def set_underlined(para, value, size=14):
        if para is None:
            return
        runs = list(para.runs)
        target = None
        for r in reversed(runs):
            if r.underline:
                target = r
                break
        if target is None:
            target = para.add_run()
            target.underline = True
        target.text = value
        set_run_font(target, LATIN_FONT, BODY_FONT, size)

    set_underlined(find_para("项目名称"), "：识矿乐园——矿石识别科普系统", 14)
    set_underlined(find_para("项目成员"), "：（请填写成员姓名）", 14)
    set_underlined(find_para("专业班级"), "：智能2402班", 14)

    # 成绩评定表：项目题目已由模板给出，这里只补班级（若为空）
    if doc.tables:
        t = doc.tables[0]
        for row in t.rows:
            if len(row.cells) >= 4 and "专业班级" in row.cells[0].text:
                if not row.cells[2].text.strip():
                    set_cell_text(row.cells[2], "智能2402班", size=10.5, align=WD_ALIGN_PARAGRAPH.LEFT)


def rebuild_toc_and_body(doc):
    body = doc.element.body
    children = list(body)

    # 找到“目 录”标题
    toc_title_p = None
    for p in doc.paragraphs:
        if p.text.replace(" ", "") == "目录":
            toc_title_p = p
            break
    if toc_title_p is None:
        raise RuntimeError("未找到目录标题")

    # 找到目录后的分节符段落（包含 sectPr 的段落）
    sect_p = None
    for child in children:
        if child.tag == qn("w:p") and child.find(".//" + qn("w:sectPr")) is not None:
            sect_p = child
            break
    if sect_p is None:
        raise RuntimeError("未找到分节符")

    ti = children.index(toc_title_p._p)
    si = children.index(sect_p)
    # 删除旧目录域、书写说明等内容（保留分节符）
    for child in children[ti + 1:si]:
        body.remove(child)
    # 删除分节符之后的旧章节内容（保留文末 sectPr）
    children2 = list(body)
    si2 = children2.index(sect_p)
    for child in children2[si2 + 1:]:
        if child.tag != qn("w:sectPr"):
            body.remove(child)

    # 清空分节符段落中的文字，保留 sectPr
    for r in list(sect_p.findall(qn("w:r"))):
        sect_p.remove(r)
    for node in list(sect_p):
        if node.tag not in (qn("w:pPr"), qn("w:sectPr")):
            sect_p.remove(node)

    # 在目录标题后插入新的 TOC 域
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _field_char(p, "TOC", ' TOC \\o "1-3" \\h \\z \\u ', "打开文档后如未显示目录，请右键“更新域”。")
    toc_title_p._p.addnext(p._p)

    # 正文分节页脚页码（含首页，因为本节设置了 titlePg）
    section = doc.sections[-1]
    for footer in (section.footer, section.first_page_footer):
        footer.is_linked_to_previous = False
        fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        for r in list(fp.runs):
            r._element.getparent().remove(r._element)
        add_page_field(fp)

    # 正文页码从 1 开始
    sect_pr = section._sectPr
    pg_num = sect_pr.find(qn("w:pgNumType"))
    if pg_num is None:
        pg_num = OxmlElement("w:pgNumType")
        cols = sect_pr.find(qn("w:cols"))
        if cols is not None:
            cols.addprevious(pg_num)
        else:
            sect_pr.append(pg_num)
    pg_num.set(qn("w:start"), "1")

    return sect_p


def build_content(doc):
    first_chapter = True
    for chapter in CHAPTERS:
        add_heading(doc, chapter["title"], 1, page_break=not first_chapter)
        first_chapter = False
        for section in chapter["sections"]:
            add_heading(doc, section["title"], 2)
            for block in section["blocks"]:
                kind = block[0]
                if kind == "p":
                    add_body(doc, block[1])
                elif kind == "h3":
                    add_heading(doc, block[1], 3)
                elif kind == "figure":
                    add_figure(doc, block[1], block[2], block[3])
                elif kind == "table":
                    add_table(doc, block[1], block[2], block[3],
                              block[4] if len(block) > 4 else None)
                elif kind == "code":
                    add_code(doc, block[1], block[2], block[3])
                elif kind == "photo_placeholder":
                    add_photo_placeholder(doc, block[1])
                else:
                    raise ValueError(f"未知内容块：{kind}")


# --------------------------------------------------------------------------
# Word 更新域/统计页数
# --------------------------------------------------------------------------
def update_fields_and_count(path):
    import win32com.client
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(path), ReadOnly=False, AddToRecentFiles=False)
        # 先重排一次，再更新两轮：目录本身可能跨页，单轮更新会留下
        # 页码偏 1 的缓存，第二轮可校正。
        doc.Repaginate()
        for _ in range(2):
            try:
                doc.Fields.Update()
            except Exception as exc:
                print("Fields.Update 警告:", exc)
            try:
                if doc.TablesOfContents.Count > 0:
                    doc.TablesOfContents(1).Update()
            except Exception as exc:
                print("TOC.Update 警告:", exc)
            doc.Repaginate()
        pages = doc.ComputeStatistics(2)  # wdStatisticPages
        doc.Save()
        doc.Close(False)
        return pages
    finally:
        word.Quit()


def main():
    if not TEMPLATE.exists():
        raise SystemExit(f"缺少模板：{TEMPLATE}")
    doc = docx.Document(str(TEMPLATE))
    prepare_styles(doc)
    fill_cover(doc)
    rebuild_toc_and_body(doc)
    build_content(doc)
    doc.save(str(OUTPUT))
    print("已生成：", OUTPUT)

    try:
        pages = update_fields_and_count(OUTPUT)
        print(f"Word 统计页数：{pages}")
        if pages < 40:
            print(f"[提示] 当前 {pages} 页，少于模板要求的 40 页，需要补充内容。")
    except Exception as exc:
        print("自动更新目录失败（可在 Word 中右键更新域）：", exc)


if __name__ == "__main__":
    main()
