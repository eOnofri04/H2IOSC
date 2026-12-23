"""Appendix table of the synthetic credible intervals (manuscript table tab:synCI).

    python scripts/intervals_appendix.py results/reproduced/synthetic/table_intervals.tex \
        > results/reproduced/synthetic/table_intervals_appendix.tex

Takes the rows written by synthetic_table.py (median [2.5 %, 97.5 %] per dataset) and drops the two [true] columns,
since the true values are in the main synthetic table.
"""
import re
import sys

rows = []
for line in open(sys.argv[1]):
    if line.startswith("%"):
        continue
    if line.startswith("\\multicolumn{7}"):
        if rows:
            rows.append("        \\addlinespace[4pt]")
        rows.append("        " + line.strip().replace("{7}", "{5}"))
        continue
    cells = [c.strip() for c in line.strip().removesuffix("\\\\").split("&")]
    keep = [c for c in cells if c != "[true]"]
    keep = [keep[0]] + [re.sub(r"^(\$[^$]*\$) (\$\[.*\]\$)$", r"\\ci{\1}{\2}", c) for c in keep[1:]]
    rows.append("        " + " & ".join(keep) + r" \\")
print(r"""\begin{sidewaystable}
    \caption{Synthetic study: weighted posterior medians and, in brackets, equal-tailed $95\%$ credible intervals (weighted $2.5\%$ and $97.5\%$ quantiles) for the datasets of Table~\ref{tab:1}, whose true values are listed there; noise-free nominal data: seed~$1$; $D$ in $\mathrm{cm^2/s}$}\label{tab:synCI}
    \centering\footnotesize
    \providecommand{\ci}[2]{\begin{tabular}[t]{@{}c@{}}#1\\#2\end{tabular}}
    \setlength{\tabcolsep}{2pt}
    \begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccc@{}}
        \toprule
        & \multicolumn{3}{c}{\textbf{Nominal}} & \textbf{Extra} \\
        \cmidrule(lr){2-4}\cmidrule(lr){5-5}
        \textbf{Parameter} & $\sigma = 0$ & $\sigma = 1\%$ & $\sigma = 5\%$ & $\sigma = 0$ \\
        \midrule""")
print("\n".join(rows))
print(r"""        \bottomrule
    \end{tabular*}
\end{sidewaystable}""")
