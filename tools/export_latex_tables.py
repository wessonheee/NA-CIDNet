"""
Export booktabs LaTeX tables directly from evaluation JSON files.
Automatically bolds the best value and underlines the second-best value per metric.
"""
import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

HIGHER_IS_BETTER = {"psnr", "ssim", "psnr_gtmean", "ssim_gtmean", "musiq", "clipiqa", "mAP50", "mAP50_95"}
LOWER_IS_BETTER = {"lpips", "niqe", "params_M", "gmacs_256", "latency_ms"}


def _rank_format(values: List[Any], metric: str, precision: int = 3) -> List[str]:
    valid = [(i, float(v)) for i, v in enumerate(values) if v is not None]
    if not valid:
        return ["--"] * len(values)
    reverse = metric in HIGHER_IS_BETTER
    ordered = sorted(valid, key=lambda kv: kv[1], reverse=reverse)
    best_val = ordered[0][1]
    second_val = next((v for _, v in ordered if abs(v - best_val) > 1e-9), None)

    out = []
    for v in values:
        if v is None:
            out.append("--")
            continue
        fv = float(v)
        s = f"{fv:.{precision}f}"
        if abs(fv - best_val) <= 1e-9:
            out.append(f"\\textbf{{{s}}}")
        elif second_val is not None and abs(fv - second_val) <= 1e-9:
            out.append(f"\\underline{{{s}}}")
        else:
            out.append(s)
    return out


def build_latex_table(rows: List[Dict[str, Any]], metrics: List[str], caption: str = "Quantitative results.", label: str = "tab:results") -> str:
    prec_map = {"psnr": 3, "psnr_gtmean": 3, "ssim": 4, "ssim_gtmean": 4, "lpips": 4, "niqe": 3, "musiq": 2, "clipiqa": 4, "params_M": 3, "gmacs_256": 2, "latency_ms": 2}
    formatted_cols = {}
    for m in metrics:
        formatted_cols[m] = _rank_format([r.get(m) for r in rows], m, precision=prec_map.get(m, 3))

    header_names = []
    for m in metrics:
        arrow = "$\\uparrow$" if m in HIGHER_IS_BETTER else ("$\\downarrow$" if m in LOWER_IS_BETTER else "")
        clean = m.replace("_", "\\_")
        header_names.append(f"{clean}{arrow}")

    col_spec = "l" + "c" * len(metrics)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Method & " + " & ".join(header_names) + " \\\\",
        "\\midrule",
    ]
    for idx, r in enumerate(rows):
        name = str(r.get("exp_name", f"Exp{idx}")).replace("_", "\\_")
        vals = [formatted_cols[m][idx] for m in metrics]
        lines.append(f"{name} & " + " & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Generate booktabs LaTeX table from eval JSONs.")
    p.add_argument("--json_dir", type=str, required=True, help="Directory containing *.json eval summaries.")
    p.add_argument("--out_tex", type=str, required=True)
    p.add_argument("--metrics", nargs="+", default=["params_M", "gmacs_256", "psnr", "ssim", "psnr_gtmean", "lpips"])
    p.add_argument("--caption", type=str, default="Ablation and quantitative comparison results.")
    p.add_argument("--label", type=str, default="tab:ablation")
    args = p.parse_args()

    files = sorted(Path(args.json_dir).glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No JSON files found in {args.json_dir}")
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    tex = build_latex_table(rows, args.metrics, caption=args.caption, label=args.label)

    out_p = Path(args.out_tex)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(tex, encoding="utf-8")
    print(f"[Exported] {out_p} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
