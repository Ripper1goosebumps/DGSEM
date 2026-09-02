#!/usr/bin/env python3
"""Create a concise four-part Word summary of the project's highlight work."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


OUTPUT = Path("output/midterm/亮点工作精简版.docx")


def set_run_font(run, name: str, size: float, *, bold: bool = False, color: str = "000000") -> None:
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = RGBColor.from_string(color)


def set_style_font(style, name: str, size: float, *, bold: bool = False, color: str = "000000") -> None:
    style.font.name = name
    style._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    style._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    style._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), name)
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)


def add_page_number(paragraph) -> None:
    run = paragraph.add_run()
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = " PAGE "
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_end)


def configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(1.7)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)
    section.header_distance = Cm(0.8)
    section.footer_distance = Cm(0.8)

    normal = doc.styles["Normal"]
    set_style_font(normal, "Hiragino Sans GB", 10.5)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    heading = doc.styles["Heading 1"]
    set_style_font(heading, "Hiragino Sans GB", 13.0, bold=True, color="1F4E79")
    heading.paragraph_format.space_before = Pt(7)
    heading.paragraph_format.space_after = Pt(3)
    heading.paragraph_format.line_spacing = 1.05
    heading.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.paragraph_format.space_after = Pt(0)
    header_run = header.add_run("挑战专题非线性领域××项目　|　阶段性进展材料")
    set_run_font(header_run, "Hiragino Sans GB", 9.0, color="666666")

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.space_before = Pt(0)
    footer_run = footer.add_run("亮点工作精简版　·　第 ")
    set_run_font(footer_run, "Hiragino Sans GB", 9.0, color="777777")
    add_page_number(footer)
    tail_run = footer.add_run("页")
    set_run_font(tail_run, "Hiragino Sans GB", 9.0, color="777777")


def add_title_block(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("亮点工作（精简版）")
    set_run_font(r, "Hiragino Sans GB", 16.0, bold=True, color="000000")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("高阶 DGSEM 算法实现与复杂可压缩流动数值验证")
    set_run_font(r, "Hiragino Sans GB", 10.5, color="666666")


def add_section(doc: Document, title: str, text: str) -> None:
    heading = doc.add_paragraph(style="Heading 1")
    heading.paragraph_format.first_line_indent = Pt(0)
    run = heading.add_run(title)
    set_run_font(run, "Hiragino Sans GB", 13.0, bold=True, color="1F4E79")

    body = doc.add_paragraph(style="Normal")
    body.paragraph_format.first_line_indent = Cm(0.74)
    body.paragraph_format.keep_together = True
    run = body.add_run(text)
    set_run_font(run, "Hiragino Sans GB", 10.5)


def main() -> None:
    doc = Document()
    configure_document(doc)
    add_title_block(doc)

    add_section(
        doc,
        "一、背景",
        "面向高阶数值方法在可压缩 Euler、Navier–Stokes 和理想 MHD 方程中的应用需求，本阶段工作聚焦两个关键问题：一是在光滑流动中保持高阶精度，同时在激波、接触间断和边界层附近保持稳定；二是在复杂多物理问题中保持磁场无散约束，并有效分辨界面演化和多尺度结构。围绕上述目标，开展 DGSEM 求解器建设和 LDF-OEDG 方法研究，为后续多相流与三维扩展奠定基础。",
    )
    add_section(
        doc,
        "二、方法",
        "构建以 GLL 节点高阶插值、体积分与面数值通量、显式 Runge–Kutta 时间推进为核心的 DGSEM 框架，统一支持 Euler 与 Navier–Stokes 方程，并配合 HLLC、Rusanov 等数值通量、黏性项离散、壁面及远场边界条件、MPI 并行和 AMR。针对理想 MHD，形成 LDF-OEDG 方法：在每个 RK 阶段按“局部无散投影—OE 模态阻尼—局部无散投影”的顺序处理，在保持磁场局部无散的同时抑制间断附近的高阶模态振荡。",
    )
    add_section(
        doc,
        "三、结果",
        "程序已完成从一维到二维、从 Euler 到 Navier–Stokes 的基本求解模块，并通过等熵涡、双马赫反射、黏性激波管、Rayleigh–Taylor 不稳定性、激波–氦气泡和 NACA0012 等算例开展验证。等熵涡在共同网格上的结果与论文最大相对偏差仅为 0.304%，进一步加密至 K=512 和 K=1024 后误差仍持续下降，Flux Differencing 在 K=1024 时的 L² 误差达到 6.75×10⁻¹¹；其余算例均能清晰捕捉激波、边界层、界面卷曲、涡结构和尾迹等主要流动物理特征。LDF-OEDG 在光滑问题中保持预期三阶精度，在强间断问题中具备良好的激波捕捉能力和鲁棒性。",
    )
    add_section(
        doc,
        "四、创新点",
        "一是提出并验证“标准多项式空间 + 局部无散投影 + OE 模态阻尼”的非侵入式组合方式，理论上建立其与 LDF 基 OEDG 方法的等价关系，避免重构已有 DG 主求解器；二是形成覆盖 Euler、Navier–Stokes 及复杂多介质算例的统一 DGSEM 程序框架，将高阶离散、黏性处理、MPI 并行和 AMR 组织为可复用模块；三是建立“精度复现—密网格扩展—强激波与多物理验证”的分层测试体系，同时考察算法的精度、稳定性、复杂结构分辨能力和工程适用性。",
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
