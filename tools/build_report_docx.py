"""Build the shareable Word report from PROJECT_REPORT.md using only stdlib."""
from __future__ import annotations

from pathlib import Path
import re
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "PROJECT_REPORT.md"
TARGET = ROOT / "PROJECT_REPORT.docx"
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def text_run(text: str, bold: bool = False, italic: bool = False, code: bool = False) -> str:
    """Convert basic Markdown emphasis into a WordprocessingML run."""
    pieces = re.split(r"(`[^`]*`|\*\*.*?\*\*|\*.*?\*)", text)
    out = []
    for piece in pieces:
        if not piece:
            continue
        is_code = piece.startswith("`") and piece.endswith("`")
        is_bold = piece.startswith("**") and piece.endswith("**")
        is_italic = piece.startswith("*") and piece.endswith("*") and not is_bold
        value = piece[1:-1] if is_code or is_italic else piece[2:-2] if is_bold else piece
        props = ("<w:rPr>" + ("<w:b/>" if bold or is_bold else "") +
                 ("<w:i/>" if italic or is_italic else "") +
                 ('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:color w:val="315B48"/>' if code or is_code else "") +
                 "</w:rPr>")
        out.append(f"<w:r>{props}<w:t xml:space=\"preserve\">{escape(value)}</w:t></w:r>")
    return "".join(out)


def paragraph(text: str = "", style: str = "Normal", prefix: str = "") -> str:
    return f"<w:p><w:pPr><w:pStyle w:val=\"{style}\"/></w:pPr>{text_run(prefix)}{text_run(text)}</w:p>"


def word_table(rows: list[list[str]]) -> str:
    """Render Markdown table rows as a styled two-column Word table."""
    if not rows:
        return ""
    count = max(map(len, rows))
    grid = "".join('<w:gridCol w:w="4500"/>' for _ in range(count))
    body = []
    for row_index, row in enumerate(rows):
        cells = []
        for value in row + [""] * (count - len(row)):
            shade = '<w:shd w:fill="EAF1EB"/>' if row_index == 0 else ""
            cells.append(f"<w:tc><w:tcPr><w:tcW w:w=\"4500\" w:type=\"dxa\"/>{shade}</w:tcPr>"
                         f"<w:p><w:pPr><w:pStyle w:val=\"Normal\"/></w:pPr>{text_run(value, bold=row_index == 0)}</w:p></w:tc>")
        body.append("<w:tr>" + "".join(cells) + "</w:tr>")
    return ("<w:tbl><w:tblPr><w:tblStyle w:val=\"TableGrid\"/><w:tblW w:w=\"0\" w:type=\"auto\"/>"
            "<w:tblBorders><w:top w:val=\"single\" w:sz=\"4\" w:color=\"D9E2DA\"/>"
            "<w:left w:val=\"single\" w:sz=\"4\" w:color=\"D9E2DA\"/>"
            "<w:bottom w:val=\"single\" w:sz=\"4\" w:color=\"D9E2DA\"/>"
            "<w:right w:val=\"single\" w:sz=\"4\" w:color=\"D9E2DA\"/>"
            "<w:insideH w:val=\"single\" w:sz=\"4\" w:color=\"D9E2DA\"/>"
            "<w:insideV w:val=\"single\" w:sz=\"4\" w:color=\"D9E2DA\"/></w:tblBorders></w:tblPr>"
            f"<w:tblGrid>{grid}</w:tblGrid>{''.join(body)}</w:tbl>")


def render_markdown(markdown: str) -> str:
    """Render the report's headings, paragraphs, lists, code, and tables."""
    lines = markdown.splitlines()
    result: list[str] = []
    i = 0
    in_code = False
    code_lines: list[str] = []
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            if in_code:
                code = "<w:p><w:pPr><w:pStyle w:val=\"Code\"/></w:pPr>" + "<w:br/>".join(text_run(x, code=True) for x in code_lines) + "</w:p>"
                result.append(code); code_lines = []; in_code = False
            else:
                in_code = True
            i += 1; continue
        if in_code:
            code_lines.append(line); i += 1; continue
        if line.startswith("|"):
            table_rows = []
            while i < len(lines) and lines[i].startswith("|"):
                row = [part.strip() for part in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{3,}:?", cell) for cell in row):
                    table_rows.append(row)
                i += 1
            result.append(word_table(table_rows)); continue
        if not line.strip():
            i += 1; continue
        heading = re.match(r"^(#{1,3})\s+(.*)$", line)
        if heading:
            level = len(heading.group(1))
            result.append(paragraph(heading.group(2), f"Heading{level}")); i += 1; continue
        if line.startswith("> "):
            result.append(paragraph(line[2:], "Quote")); i += 1; continue
        bullet = re.match(r"^\s*-\s+(.*)$", line)
        if bullet:
            result.append(paragraph(bullet.group(1), prefix="•  ")); i += 1; continue
        result.append(paragraph(line)); i += 1
    return "".join(result)


def build() -> Path:
    """Write a valid DOCX package from the report source."""
    document = ("<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>"
                f"<w:document xmlns:w=\"{W}\" xmlns:r=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships\"><w:body>"
                f"{render_markdown(SOURCE.read_text(encoding='utf-8'))}"
                "<w:sectPr><w:pgSz w:w=\"12240\" w:h=\"15840\"/><w:pgMar w:top=\"1080\" w:right=\"1080\" w:bottom=\"1080\" w:left=\"1080\" w:header=\"540\" w:footer=\"540\" w:gutter=\"0\"/></w:sectPr>"
                "</w:body></w:document>")
    styles = f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{W}">
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Aptos" w:hAnsi="Aptos"/><w:sz w:val="20"/><w:color w:val="26332B"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="300" w:after="120"/></w:pPr><w:rPr><w:b/><w:color w:val="244F3D"/><w:sz w:val="30"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="220" w:after="80"/></w:pPr><w:rPr><w:b/><w:color w:val="315B48"/><w:sz w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/><w:rPr><w:b/><w:color w:val="315B48"/><w:sz w:val="21"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/><w:basedOn w:val="Normal"/><w:pPr><w:ind w:left="360"/><w:shd w:fill="F0F4EF"/></w:pPr><w:rPr><w:i/><w:color w:val="526657"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/><w:basedOn w:val="Normal"/><w:pPr><w:shd w:fill="F3F5F2"/><w:ind w:left="180"/><w:spacing w:before="80" w:after="120"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/><w:sz w:val="18"/></w:rPr></w:style>
</w:styles>'''
    content_types = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>'''
    rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>'''
    document_rels = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>'''
    core = '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"><dc:title>Sleep Pattern Analysis and Abnormality Detection — Project Report</dc:title><dc:subject>Project report</dc:subject><dc:creator>Project Team</dc:creator></cp:coreProperties>'''
    with ZipFile(TARGET, "w", ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", content_types)
        docx.writestr("_rels/.rels", rels)
        docx.writestr("word/document.xml", document)
        docx.writestr("word/styles.xml", styles)
        docx.writestr("word/_rels/document.xml.rels", document_rels)
        docx.writestr("docProps/core.xml", core)
    return TARGET


if __name__ == "__main__":
    print(build())
