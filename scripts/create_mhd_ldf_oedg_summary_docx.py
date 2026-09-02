#!/usr/bin/env python3
"""Create a concise four-part Word summary for the local divergence-free OEDG method."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path
import tempfile
from zipfile import ZipFile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont


OUTPUT = Path("output/midterm/mhd_ldf_oedg_highlight_summary.docx")
FONT = "Hiragino Sans GB"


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
    set_style_font(normal, FONT, 10.5)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(3)
    normal.paragraph_format.line_spacing = 1.18
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    heading = doc.styles["Heading 1"]
    set_style_font(heading, FONT, 13.0, bold=True, color="1F4E79")
    heading.paragraph_format.space_before = Pt(7)
    heading.paragraph_format.space_after = Pt(3)
    heading.paragraph_format.line_spacing = 1.05
    heading.paragraph_format.keep_with_next = True

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.paragraph_format.space_after = Pt(0)
    header_run = header.add_run("挑战专题非线性领域××项目　|　局部无散 OEDG 方法")
    set_run_font(header_run, FONT, 9.0, color="666666")

    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.paragraph_format.space_before = Pt(0)
    footer_run = footer.add_run("MHD 局部无散 OEDG　·　第 ")
    set_run_font(footer_run, FONT, 9.0, color="777777")
    add_page_number(footer)
    tail_run = footer.add_run("页")
    set_run_font(tail_run, FONT, 9.0, color="777777")


def add_title_block(doc: Document) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run("求解理想可压缩 MHD 方程的局部无散 OEDG 方法")
    set_run_font(r, FONT, 15.5, bold=True, color="000000")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run("亮点工作精简版")
    set_run_font(r, FONT, 10.5, color="666666")


def add_section(doc: Document, title: str, text: str) -> None:
    heading = doc.add_paragraph(style="Heading 1")
    heading.paragraph_format.first_line_indent = Pt(0)
    run = heading.add_run(title)
    set_run_font(run, FONT, 13.0, bold=True, color="1F4E79")

    body = doc.add_paragraph(style="Normal")
    body.paragraph_format.first_line_indent = Cm(0.74)
    body.paragraph_format.keep_together = True
    run = body.add_run(text)
    set_run_font(run, FONT, 10.5)


def make_case_montage(source_docx: Path, montage: Path) -> Path:
    """Extract four representative MHD figures from the reference report and compose them."""
    labels = [(6, "Orszag–Tang"), (7, "Rotor"), (10, "MHD blast"), (12, "Cloud–shock interaction")]
    canvas_w, canvas_h = 1840, 1510
    cell_w, cell_h = 880, 725
    gap = 20
    title_h = 55
    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)
    font_path = "/System/Library/Fonts/Hiragino Sans GB.ttc"
    try:
        title_font = ImageFont.truetype(font_path, 34, index=0)
    except OSError:
        title_font = ImageFont.load_default()

    with ZipFile(source_docx) as archive:
        for pos, (idx, label) in enumerate(labels):
            row, col = divmod(pos, 2)
            x0 = col * (cell_w + gap)
            y0 = row * (cell_h + gap)
            draw.rectangle((x0, y0, x0 + cell_w, y0 + cell_h), fill="white", outline="#B7C9D6", width=2)
            draw.rectangle((x0 + 1, y0 + 1, x0 + cell_w - 1, y0 + title_h), fill="#EAF1F6")
            bbox = draw.textbbox((0, 0), label, font=title_font)
            tw = bbox[2] - bbox[0]
            draw.text((x0 + (cell_w - tw) / 2, y0 + 8), label, fill="#1F4E79", font=title_font)

            source = Image.open(BytesIO(archive.read(f"word/media/image{idx}.png"))).convert("RGB")
            source.thumbnail((cell_w - 24, cell_h - title_h - 18), Image.Resampling.LANCZOS)
            px = x0 + (cell_w - source.width) // 2
            py = y0 + title_h + 10 + (cell_h - title_h - 18 - source.height) // 2
            canvas.paste(source, (px, py))

    montage.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(montage, format="PNG", optimize=True)
    return montage


def add_results_figure(doc: Document, source_docx: Path, montage: Path) -> None:
    doc.add_page_break()
    heading = doc.add_paragraph()
    heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
    heading.paragraph_format.space_before = Pt(0)
    heading.paragraph_format.space_after = Pt(4)
    r = heading.add_run("代表性数值算例")
    set_run_font(r, FONT, 12.0, bold=True, color="1F4E79")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3)
    p.add_run().add_picture(
        str(make_case_montage(source_docx, montage)), width=Cm(15.5)
    )

    caption = doc.add_paragraph()
    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.space_before = Pt(0)
    caption.paragraph_format.space_after = Pt(8)
    r = caption.add_run("图 1  LDF-OEDG 在 Orszag–Tang、Rotor、MHD blast 和云–激波相互作用算例中的代表性结果")
    set_run_font(r, FONT, 9.5, color="666666")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source_docx",
        type=Path,
        help="reference DOCX containing the representative MHD figures",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT,
        help=f"output DOCX path (default: {OUTPUT})",
    )
    parser.add_argument(
        "--montage",
        type=Path,
        default=Path(tempfile.gettempdir())
        / "mhd_ldf_oedg_representative_cases.png",
        help="temporary montage image path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.source_docx.is_file():
        raise FileNotFoundError(f"reference DOCX not found: {args.source_docx}")

    doc = Document()
    configure_document(doc)
    add_title_block(doc)

    add_section(
        doc,
        "一、背景",
        "理想可压缩 MHD 方程同时描述密度、速度、压力和磁场的非线性耦合，广泛用于天体物理、空间物理和工程流动。数值求解中，一方面磁场必须满足无散约束 ∇·B=0，否则会产生非物理力和压力异常；另一方面高阶 DG 在激波和接触间断附近容易出现 Gibbs 型振荡。因此，需要一种兼顾局部无散保持、高阶精度和强间断稳定性的数值方法。",
    )
    add_section(
        doc,
        "二、方法",
        "提出局部无散 OEDG（LDF-OEDG）方法，在标准多项式 RKDG 框架中以局部无散投影（LDF）处理磁场约束，以 OE 模态阻尼抑制间断附近的高阶振荡。每个 SSPRK3 阶段按“标准 DG 更新—第一次 LDF 投影—计算阻尼系数—OE 精确模态阻尼—第二次 LDF 投影”的顺序执行；OE 不改变单元平均值，磁场各分量采用统一阻尼系数，以保持投影等价性和局部守恒。",
    )
    add_section(
        doc,
        "三、结果",
        "光滑正弦波和光滑涡算例达到预期三阶精度；Orszag–Tang、Rotor、MHD blast、磁场环平流和云–激波相互作用等非光滑算例中，能够清晰捕捉激波、多尺度涡结构和磁场演化，未出现明显非物理振荡。图1给出了 Orszag–Tang、Rotor、MHD blast 和云–激波相互作用的代表性结果。LDF-OEDG 与直接 LDF 基 OEDG 的守恒变量最大差异达到约 10⁻¹³ 量级，验证了理论等价性；尺度缩放测试结果基本一致，说明方法具有较好的尺度不变性和鲁棒性。",
    )
    add_results_figure(doc, args.source_docx, args.montage)
    add_section(
        doc,
        "四、创新点",
        "一是构造“标准多项式空间 + 局部无散投影 + OE 模态阻尼”的非侵入式组合，理论证明其与 LDF 基 OEDG 等价，无需重写主 RKDG 求解器或显式构造非标准基函数；二是采用每个 RK 阶段前后双 LDF 投影和统一磁场阻尼，使无散约束、振荡控制与高阶精度兼容；三是将投影和阻尼实现为局部、可复用的后处理模块，便于接入已有 DG 程序并扩展到复杂二维 MHD 问题。",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
