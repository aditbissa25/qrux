"""Minimal OOXML helpers used to fill the college report template (report/build_report.py)."""
import re
from xml.sax.saxutils import escape

FONT = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'


def esc(t):
    return escape(str(t))


def run(text, bold=False, italic=False, size=22, color=None, mono=False, sup=False):
    font = ('<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:cs="Consolas"/>' if mono else FONT)
    rpr = font + ('<w:b/><w:bCs/>' if bold else '') + ('<w:i/><w:iCs/>' if italic else '')
    if color:
        rpr += f'<w:color w:val="{color}"/>'
    if sup:
        rpr += '<w:vertAlign w:val="superscript"/>'
    rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(text)}</w:t></w:r>'


def rich(text, size=22, base_bold=False, italic=False, mono_ticks=True):
    """**bold** and `code` inline markup -> runs."""
    out = []
    for part in re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', text):
        if not part:
            continue
        if part.startswith('**'):
            out.append(run(part[2:-2], bold=True, size=size, italic=italic))
        elif part.startswith('`') and mono_ticks:
            out.append(run(part[1:-1], size=size - 2, mono=True))
        else:
            out.append(run(part, bold=base_bold, size=size, italic=italic))
    return ''.join(out)


def para(text='', align='both', size=22, bold=False, italic=False, line=360, before=0, after=120,
         keep_next=False, ind_left=0, ind_hanging=0, first_line=0, page_break_before=False, raw_runs=None,
         num=None, outline=None):
    ppr = ''
    if keep_next:
        ppr += '<w:keepNext/>'
    if page_break_before:
        ppr += '<w:pageBreakBefore/>'
    if num:
        ppr += f'<w:numPr><w:ilvl w:val="{num[1]}"/><w:numId w:val="{num[0]}"/></w:numPr>'
    ppr += f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>'
    if ind_left or ind_hanging or first_line:
        ppr += (f'<w:ind w:left="{ind_left}"' + (f' w:hanging="{ind_hanging}"' if ind_hanging else '') +
                (f' w:firstLine="{first_line}"' if first_line else '') + '/>')
    ppr += f'<w:jc w:val="{align}"/>'
    if outline is not None:  # CT_PPr order: ... spacing, ind, jc, ..., outlineLvl
        ppr += f'<w:outlineLvl w:val="{outline}"/>'
    body = raw_runs if raw_runs is not None else rich(text, size=size, base_bold=bold, italic=italic)
    return f'<w:p><w:pPr>{ppr}</w:pPr>{body}</w:p>'


def heading(text, level=1, new_page=False):
    size = {1: 28, 2: 26, 3: 24}[level]
    before = {1: 360, 2: 240, 3: 180}[level]
    return para(text, align='left', size=size, bold=True, before=0 if new_page else before, after=120, keep_next=True,
                line=300, outline=level - 1, page_break_before=new_page)


def bullet(text, level=0, size=22):
    return para(text, size=size, num=(9001, level), after=60, line=320)


def numbered(text, num_id=9002, size=22):
    return para(text, size=size, num=(num_id, 0), after=60, line=320)


def page_break():
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def caption(text):
    return para(text, align='center', size=20, italic=True, before=60, after=200, line=276)


def table(rows, widths, header=True, size=19, align=None, shade='D9E2F3', bold_first_col=False):
    """rows: list of lists of str (supports **bold** markup). widths in dxa."""
    total = sum(widths)
    grid = ''.join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    b = '<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/><w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
    out = [f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/><w:tblBorders>{b}</w:tblBorders>'
           f'<w:tblLayout w:type="fixed"/><w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="80" w:type="dxa"/>'
           f'<w:bottom w:w="40" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblGrid>{grid}</w:tblGrid>']
    for ri, r in enumerate(rows):
        is_h = header and ri == 0
        trpr = '<w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if is_h else '') + '</w:trPr>'
        cells = []
        for ci, (txt, w) in enumerate(zip(r, widths)):
            sh = f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>' if is_h else ''
            al = 'center' if is_h else (align[ci] if align else 'left')
            paras = ''.join(
                para(line_, align=al, size=size, bold=is_h or (bold_first_col and ci == 0), line=240, after=0)
                for line_ in str(txt).split('\n'))
            cells.append(f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{sh}<w:vAlign w:val="center"/></w:tcPr>{paras}</w:tc>')
        out.append(f'<w:tr>{trpr}{"".join(cells)}</w:tr>')
    out.append('</w:tbl>')
    return ''.join(out) + para('', after=60, line=240)


_img_id = [1000]


def image(rid, width_emu, height_emu, name='img'):
    _img_id[0] += 1
    i = _img_id[0]
    return (f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="40" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
            f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{width_emu}" cy="{height_emu}"/>'
            f'<wp:docPr id="{i}" name="{name}{i}"/><wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            f'<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:nvPicPr><pic:cNvPr id="{i}" name="{name}{i}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{width_emu}" cy="{height_emu}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
            f'<a:ln w="6350"><a:solidFill><a:srgbClr val="BFBFBF"/></a:solidFill></a:ln></pic:spPr></pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')


def code_block(lines, size=17):
    out = []
    for ln in lines:
        out.append(f'<w:p><w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:ind w:left="284" w:right="284"/></w:pPr>{run(ln, size=size, mono=True)}</w:p>')
    return ''.join(out) + para('', after=60, line=240)


def set_cell_text(tc, text):
    """Fill the first paragraph of a template table cell, keeping its paragraph-mark formatting."""
    m = re.search(r'<w:p\b[^>]*>.*?</w:p>', tc, re.S)
    p = m.group(0)
    rpr_m = re.search(r'<w:pPr>.*?<w:rPr>(.*?)</w:rPr>.*?</w:pPr>', p, re.S)
    rpr = rpr_m.group(1) if rpr_m else ''
    if 'rFonts' not in rpr:
        rpr = FONT + rpr
    p2 = re.sub(r'<w:r\b[^>]*>.*?</w:r>', '', p, flags=re.S)
    p2 = p2.replace('</w:p>', f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>')
    return tc[:m.start()] + p2 + tc[m.end():]


def fill_row(tr, values):
    cells = list(re.finditer(r'<w:tc>.*?</w:tc>', tr, re.S))
    out, last = [], 0
    for c, v in zip(cells, values + [None] * (len(cells) - len(values))):
        out.append(tr[last:c.start()])
        out.append(set_cell_text(c.group(0), v) if v is not None else c.group(0))
        last = c.end()
    out.append(tr[last:])
    return ''.join(out)


def clean_cell(tc, text, size=24, align="center", bold=False):
    """Replace a template cell's paragraphs with one clean paragraph (keeps the cell properties)."""
    m = re.search(r'<w:tcPr>.*?</w:tcPr>', tc, re.S)
    tcpr = m.group(0) if m else ''
    if '<w:vAlign' not in tcpr and tcpr:
        tcpr = tcpr.replace('</w:tcPr>', '<w:vAlign w:val="center"/></w:tcPr>')
    rpr = FONT + ('<w:b/>' if bold else '') + f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    p = (f'<w:p><w:pPr><w:spacing w:before="40" w:after="40" w:line="240" w:lineRule="auto"/><w:ind w:left="60" w:right="60"/>'
         f'<w:jc w:val="{align}"/></w:pPr><w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>')
    return f'<w:tc>{tcpr}{p}</w:tc>'


def clean_row(tr, values, sizes, aligns):
    cells = list(re.finditer(r'<w:tc>.*?</w:tc>', tr, re.S))
    out, last = [], 0
    for k, c in enumerate(cells):
        out.append(tr[last:c.start()])
        if k < len(values) and values[k] is not None:
            out.append(clean_cell(c.group(0), values[k], sizes[k], aligns[k]))
        else:
            out.append(c.group(0))
        last = c.end()
    out.append(tr[last:])
    return ''.join(out)
