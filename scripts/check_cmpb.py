"""Check the CMPB journal version against the submission limits.

Limits checked (Computer Methods and Programs in Biomedicine, Elsevier):
structured abstract of at most 350 words with the four required headings,
1-7 keywords, 3-5 highlights of at most 85 characters each, at most 50
references, and an approximate main-text word count (Introduction to
Conclusion, without tables, figures, equations and declarations) against the
3,500-word guideline for original research articles.

Usage: python scripts/check_cmpb.py
"""
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1] / "paper"
CMPB = PAPER / "cmpb"
HEADINGS = ["Background and Objective", "Methods", "Results", "Conclusions"]


def load_macros():
    macros = {}
    for line in (PAPER / "tables" / "numbers.tex").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", line)
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def plain(tex, macros):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\(\w+)(\{\})?", lambda m: macros.get(m.group(1), " " if m.group(1) not in ("textit", "noindent", "emph", "textbf") else ""), tex)
    return re.sub(r"[{}~$\\]", " ", tex)


def words(text):
    return [w for w in text.split() if re.search(r"[A-Za-z0-9]", w)]


def strip_floats(tex):
    for env in ("figure", "table", "equation", "align", "tikzpicture"):
        tex = re.sub(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}" % (env, env), " ", tex, flags=re.S)
    return re.sub(r"\$[^$]*\$", " x ", tex)


def main():
    tex = (CMPB / "main.tex").read_text(encoding="utf-8")
    macros = load_macros()
    problems = []

    abstract = tex[tex.index(r"\begin{abstract}") + 16:tex.index(r"\end{abstract}")]
    n_abs = len(words(plain(abstract, macros)))
    missing = [h for h in HEADINGS if r"\textit{%s:}" % h not in abstract]
    print(f"abstract: {n_abs} words (limit 350); headings missing: {missing or 'none'}")
    if n_abs > 350 or missing:
        problems.append("abstract")

    kw = tex[tex.index(r"\begin{keyword}") + 15:tex.index(r"\end{keyword}")]
    n_kw = len(kw.split(r"\sep"))
    print(f"keywords: {n_kw} (allowed 1-7)")
    if not 1 <= n_kw <= 7:
        problems.append("keywords")

    hl = [l[2:].strip() for l in (CMPB / "highlights.txt").read_text(encoding="utf-8").splitlines() if l.startswith("- ")]
    long_hl = [(len(h), h) for h in hl if len(h) > 85]
    print(f"highlights: {len(hl)} (allowed 3-5); longest {max(map(len, hl))} chars (limit 85)")
    if not 3 <= len(hl) <= 5 or long_hl:
        problems.append("highlights")

    keys = set()
    for group in re.findall(r"\\cite[tp]?\{([^}]*)\}", tex):
        keys.update(k.strip() for k in group.split(","))
    print(f"references cited: {len(keys)} (limit 50)")
    if len(keys) > 50:
        problems.append("references")

    body = tex[tex.index(r"\section{Introduction}"):tex.index(r"\section*{Data and code availability}")]
    n_body = len(words(plain(strip_floats(body), macros)))
    print(f"main text: about {n_body} words (Introduction to Conclusion; limit 3500)")
    if n_body > 3500:
        problems.append("main-text length")

    if problems:
        print("FAILED:", ", ".join(problems))
        return 1
    print("all checked limits met")
    return 0


if __name__ == "__main__":
    sys.exit(main())
