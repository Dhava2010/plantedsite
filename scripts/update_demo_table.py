"""Rewrite the composite table inside docs/DEMO.html from
results/composite_table.md — zero hand-typed numbers in the demo.

  /usr/bin/python3 scripts/update_demo_table.py
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
md = (ROOT / "results/composite_table.md").read_text().strip()
demo_path = ROOT / "docs/DEMO.html"
html = demo_path.read_text()

# convert the markdown table rows to HTML table rows
rows = []
header_done = False
for line in md.splitlines():
    line = line.strip()
    if not line.startswith("|"):
        continue
    cells = [c.strip() for c in line.strip("|").split("|")]
    if set("".join(cells)) <= set("-: "):  # separator row
        continue
    tag = "th" if not header_done else "td"
    out = []
    for i, c in enumerate(cells):
        cls = ""
        if header_done and i > 0:
            cls = ' class="num"'
        elif not header_done and i > 0:
            cls = ' class="num"'
        out.append("<" + tag + cls + ">" + c + "</" + tag + ">")
    rows.append("<tr>" + "".join(out) + "</tr>")
    header_done = True
table = "\n<table>\n" + "\n".join(rows) + "\n</table>\n"

start = "<!-- COMPOSITE-TABLE:BEGIN -->"
end = "<!-- COMPOSITE-TABLE:END -->"
if start not in html:
    # insert markers around the existing composite <table> (the one after
    # the "Composite Causal-Recovery F1" heading)
    m = re.search(r"(<h3>Composite Causal-Recovery F1.*?</h3>\s*)(<div class=\"card\">)(\s*<table>.*?</table>)",
                  html, re.S)
    if not m:
        raise SystemExit("composite table anchor not found in DEMO.html")
    html = html[:m.start(3)] + start + m.group(3) + end + html[m.end(3):]
html = re.sub(re.escape(start) + r".*?" + re.escape(end),
              start + table + end, html, flags=re.S)
if demo_path.read_text() != html:
    demo_path.write_text(html)
    print(f"updated docs/DEMO.html composite table "
          f"({len(rows) - 1} method rows) from results/composite_table.md")
else:
    print("docs/DEMO.html composite table already current")

# PAPER's §4.1 table: same source, raw markdown inside PAPER-TABLE markers
paper_path = ROOT / "docs/PAPER.md"
paper = paper_path.read_text()
pstart, pend = "<!-- PAPER-TABLE:BEGIN -->", "<!-- PAPER-TABLE:END -->"
if pstart in paper:
    # keep only the markdown table lines from the source md
    md_table = "\n".join(l for l in md.splitlines()
                         if l.strip().startswith("|")) + "\n"
    paper = re.sub(re.escape(pstart) + r".*?" + re.escape(pend),
                   pstart + "\n" + md_table + pend, paper, flags=re.S)
    if paper_path.read_text() != paper:
        paper_path.write_text(paper)
        print(f"updated docs/PAPER.md composite table "
              f"({md_table.count(chr(10)) - 2} rows)")
    else:
        print("docs/PAPER.md composite table already current")
