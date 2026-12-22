"""Build the arXiv upload package for the paper.

Usage:  python scripts/make_arxiv.py            (run after make_paper_assets.py)

1. Compiles paper/main.tex with Tectonic, keeping intermediates, to get main.bbl.
   (arXiv does not run BibTeX; it needs the compiled .bbl next to main.tex.)
2. Copies main.tex (with \\pdfoutput=1 added, so arXiv uses pdfLaTeX), main.bbl,
   figures/*.pdf and tables/*.tex into paper/arxiv/.
3. Zips that folder to paper/arxiv_submission.zip and writes the plain-text abstract for the
   arXiv metadata form to paper/arxiv/abstract.txt (checked against arXiv's 1,920-char limit).
"""
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
OUT = PAPER / "arxiv"
TECTONIC = ROOT / "tools" / "tectonic" / "tectonic.exe"


def build_bbl() -> Path:
    tmp = Path(tempfile.mkdtemp())
    exe = str(TECTONIC) if TECTONIC.exists() else "tectonic"
    subprocess.run([exe, "-X", "compile", "main.tex", "--keep-intermediates", "--outdir", str(tmp)],
                   cwd=PAPER, check=True, capture_output=True)
    bbl = tmp / "main.bbl"
    if not bbl.exists():
        raise SystemExit("Tectonic did not produce main.bbl")
    return bbl


def plain_abstract(tex: str) -> str:
    a = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1)
    # expand the generated number macros (\NStays{} -> 8,000) so the text is plain
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$",
                             (PAPER / "tables" / "numbers.tex").read_text(encoding="utf-8"), re.M))
    a = re.sub(r"\\(\w+)(\{\})?", lambda m: macros[m.group(1)] if m.group(1) in macros else m.group(0), a)
    a = a.replace("\\textminus{}", "-").replace("\\textminus", "-")
    for k, v in [(r"\noindent", ""), (r"$\pm$", "+/-"), (r"$\times$", "x"), (r"\%", "%"),
                 ("{,}", ","), ("--", "-")]:
        a = a.replace(k, v)
    a = re.sub(r"\\emph\{([^}]*)\}", r"\1", a)
    a = " ".join(a.split())
    if "\\" in a:
        raise SystemExit(f"unexpanded LaTeX left in the abstract: {a[a.index(chr(92)):][:40]}")
    return a


def main():
    tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    bbl = build_bbl()
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "figures").mkdir(parents=True)
    (OUT / "tables").mkdir()
    (OUT / "main.tex").write_text("\\pdfoutput=1\n" + tex, encoding="utf-8")
    shutil.copy(bbl, OUT / "main.bbl")
    used = set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", tex))
    used |= {f + ("" if f.endswith(".tex") else ".tex") for f in re.findall(r"\\input\{([^}]*)\}", tex)}
    for rel in sorted(used):
        shutil.copy(PAPER / rel, OUT / rel)
    abstract = plain_abstract(tex)
    (OUT / "abstract.txt").write_text(abstract + "\n", encoding="utf-8")

    zpath = PAPER / "arxiv_submission.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file() and f.name != "abstract.txt":
                z.write(f, f.relative_to(OUT).as_posix())
    print(f"package: {OUT}  ({len(used) + 2} files)")
    print(f"zip:     {zpath}")
    print(f"abstract: {len(abstract)} chars (arXiv limit 1920)")


if __name__ == "__main__":
    main()
