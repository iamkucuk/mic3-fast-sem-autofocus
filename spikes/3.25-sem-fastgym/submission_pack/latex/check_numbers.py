#!/usr/bin/env python3
"""Verify that every number in summary.tex matches SUMMARY_2PAGE.md with 0 differences,
and verify that every figure and table is numbered, captioned, and referenced."""

import collections
import re
import sys
from pathlib import Path

# Signed or unsigned number token (preserves commas and exact decimal precision).
# Sign (+/-) is attached only when not immediately preceded by a letter or digit
# (so "SHA-256" yields "256" rather than "-256", while "(-2, +4, -4)" yields "-2", "+4", "-4").
NUM_RE = re.compile(r"(?<![A-Za-z0-9])([+-]?\d+(?:,\d{3})*(?:\.\d+)?)|(\d+(?:,\d{3})*(?:\.\d+)?)")


def extract_numbers(text: str) -> list[str]:
    out = []
    for m in NUM_RE.finditer(text):
        out.append(m.group(1) if m.group(1) is not None else m.group(2))
    return out


def extract_md_numbers(md_text: str) -> list[str]:
    # Exclude image paths ![](figures/fig1_system_diagram.png) which are file paths, not content numbers.
    clean = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md_text)
    return extract_numbers(clean)


def extract_tex_content(tex_text: str) -> tuple[str, list[str], list[str], list[str]]:
    # Slice strictly inside \begin{document} ... \end{document}
    m_start = re.search(r"\\begin\{document\}", tex_text)
    m_end = re.search(r"\\end\{document\}", tex_text)
    if not m_start or not m_end:
        raise RuntimeError("Could not locate \\begin{document} ... \\end{document} in summary.tex")
    body = tex_text[m_start.end():m_end.start()]

    # Remove LaTeX comments (unescaped %)
    body = re.sub(r"(?<!\\)%[^\n]*", "", body)

    # Remove appended bibliography block (citations stay in body; bib metadata lives in references.bib)
    body = re.sub(r"\\begin\{multicols\}\{2\}\s*\\bibliographystyle\{[^}]*\}.*?\\end\{multicols\}", "", body, flags=re.S)
    body = re.sub(r"\\bibliographystyle\{[^}]*\}.*?\\bibliography\{[^}]*\}", "", body, flags=re.S)

    # Collect defined figure/table labels and references
    fig_labels = re.findall(r"\\label\{(fig:[^}]+)\}", body)
    tab_labels = re.findall(r"\\label\{(tab:[^}]+)\}", body)
    all_refs = re.findall(r"\\ref\{([^}]+)\}", body)

    # Map label -> sequential number matching LaTeX counters
    label_to_num: dict[str, str] = {}
    for idx, lbl in enumerate(fig_labels, 1):
        label_to_num[lbl] = str(idx)
    for idx, lbl in enumerate(tab_labels, 1):
        label_to_num[lbl] = str(idx)

    # Resolve \captionof{figure|table}{...} and \caption{...} inside summaryfigure/summarytable
    fig_counter = [0]
    tab_counter = [0]

    def repl_captionof(match: re.Match) -> str:
        kind = match.group(1)
        if kind == "figure":
            fig_counter[0] += 1
            return f"Figure {fig_counter[0]}. "
        if kind == "table":
            tab_counter[0] += 1
            return f"Table {tab_counter[0]}. "
        return ""

    body = re.sub(r"\\captionof\{(figure|table)\}\{", repl_captionof, body)

    def repl_env_caption(env_name: str, label_word: str, counter: list[int], text: str) -> str:
        def _sub(m: re.Match) -> str:
            block = m.group(0)
            def _cap(_cm: re.Match) -> str:
                counter[0] += 1
                return f"{label_word} {counter[0]}. "
            return re.sub(r"\\caption\{", _cap, block, count=1)
        return re.sub(
            r"\\begin\{" + env_name + r"\}.*?\\end\{" + env_name + r"\}",
            _sub,
            text,
            flags=re.S,
        )

    body = repl_env_caption("summaryfigure", "Figure", fig_counter, body)
    body = repl_env_caption("summarytable", "Table", tab_counter, body)

    # Resolve \ref{...} to its numeric label value
    def repl_ref(match: re.Match) -> str:
        lbl = match.group(1)
        if lbl not in label_to_num:
            raise RuntimeError(f"Unresolved \\ref{{{lbl}}} in summary.tex")
        return label_to_num[lbl]

    body = re.sub(r"\\ref\{([^}]+)\}", repl_ref, body)

    # Strip \begin{tabularx}{width}{colspec} handling nested braces in colspec (e.g. >{\raggedright\arraybackslash}p{5.5cm})
    def strip_env_with_braced_args(text: str, env: str, n_args: int) -> str:
        pat = re.compile(r"\\begin\{" + re.escape(env) + r"\}")
        out = []
        pos = 0
        for m in pat.finditer(text):
            out.append(text[pos:m.start()])
            idx = m.end()
            for _ in range(n_args):
                while idx < len(text) and text[idx].isspace():
                    idx += 1
                if idx < len(text) and text[idx] == "[":
                    depth = 1
                    idx += 1
                    while idx < len(text) and depth > 0:
                        if text[idx] == "[":
                            depth += 1
                        elif text[idx] == "]":
                            depth -= 1
                        idx += 1
                    while idx < len(text) and text[idx].isspace():
                        idx += 1
                if idx < len(text) and text[idx] == "{":
                    depth = 1
                    idx += 1
                    while idx < len(text) and depth > 0:
                        if text[idx] == "{":
                            depth += 1
                        elif text[idx] == "}":
                            depth -= 1
                        idx += 1
            out.append(" ")
            pos = idx
        out.append(text[pos:])
        return "".join(out)

    body = strip_env_with_braced_args(body, "tabularx", 2)
    body = strip_env_with_braced_args(body, "tabular", 1)

    # Strip layout-only LaTeX commands and their layout arguments (never prose/table content)
    layout_patterns = [
        r"\\includegraphics(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\label\{[^}]*\}",
        r"\\nocite\{[^}]*\}",
        r"\\begin\{multicols\}\{\d+\}",
        r"\\end\{multicols\}",
        r"\\fontsize\{[^}]*\}\{[^}]*\}",
        r"\\setlength\{[^}]*\}\{[^}]*\}",
        r"\\renewcommand\{[^}]*\}\{[^}]*\}",
        r"\\vspace\*?\{[^}]*\}",
        r"\\hspace\*?\{[^}]*\}",
        r"\\hrule\s+height\s+[^\s\}]+",
        r"\\multicolumn\{\d+\}\{[^}]*\}",
        r"\\multirow\{\d+\}\{[^}]*\}",
        r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}",
        r"\\begin\{minipage\}(?:\[[^\]]*\])?\{[^}]*\}",
        r"\\(?:begin|end)\{[^}]*\}",
        r"\\rowcolor\{[^}]*\}",
        r"\\color\{[^}]*\}",
        r"\\fcolorbox\{[^}]*\}\{[^}]*\}",
        r"\\pageref\{[^}]*\}",
    ]
    for pat in layout_patterns:
        body = re.sub(pat, " ", body)

    # Replace math-mode >= and escaped symbols with plain text equivalents
    body = body.replace(r"$\ge$", "≥")
    body = body.replace(r"\ge", "≥")
    body = body.replace(r"\%", "%")
    body = body.replace(r"\&", "&")
    body = body.replace(r"\_", "_")

    # Strip remaining formatting command names while keeping their braced text contents
    body = re.sub(r"\\[A-Za-z]+\*?", " ", body)
    return body, fig_labels, tab_labels, all_refs


def main() -> int:
    if len(sys.argv) != 3:
        print("Usage: check_numbers.py <SUMMARY_2PAGE.md> <summary.tex>", file=sys.stderr)
        return 2

    md_path = Path(sys.argv[1])
    tex_path = Path(sys.argv[2])
    md_text = md_path.read_text(encoding="utf-8")
    tex_text = tex_path.read_text(encoding="utf-8")

    md_nums = extract_md_numbers(md_text)
    tex_clean, fig_labels, tab_labels, all_refs = extract_tex_content(tex_text)
    tex_nums = extract_numbers(tex_clean)

    md_counter = collections.Counter(md_nums)
    tex_counter = collections.Counter(tex_nums)

    missing = md_counter - tex_counter
    extra = tex_counter - md_counter
    diff_count = sum(missing.values()) + sum(extra.values())

    # Check figure/table captioning and referencing
    ref_set = set(all_refs)
    unreferenced_figs = [lbl for lbl in fig_labels if lbl not in ref_set]
    unreferenced_tabs = [lbl for lbl in tab_labels if lbl not in ref_set]

    print(f"md_numbers:  {len(md_nums)}")
    print(f"tex_numbers: {len(tex_nums)}")
    print(f"figures_defined: {len(fig_labels)} ({', '.join(fig_labels)})")
    print(f"tables_defined:  {len(tab_labels)} ({', '.join(tab_labels)})")
    print(f"unreferenced_figures: {len(unreferenced_figs)}")
    print(f"unreferenced_tables:  {len(unreferenced_tabs)}")
    print(f"differences: {diff_count}")

    if diff_count > 0:
        if missing:
            print("MISSING in summary.tex:", dict(missing), file=sys.stderr)
        if extra:
            print("EXTRA in summary.tex:", dict(extra), file=sys.stderr)
        return 1

    if unreferenced_figs or unreferenced_tabs:
        print(f"UNREFERENCED floats: figs={unreferenced_figs} tabs={unreferenced_tabs}", file=sys.stderr)
        return 1

    if len(fig_labels) == 0 or len(tab_labels) == 0:
        print("ERROR: expected at least 1 figure and 1 table.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
