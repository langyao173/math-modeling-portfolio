# -*- coding: utf-8 -*-
"""一键复现：从 data/附件.xlsx 出发，依次生成全部结果、图件和论文数据表。
用法：在 code 目录下执行  python run_all.py
耗时：双核机器上全程约 40 分钟，其中问题三占绝大部分（逐解效率检验按 CPU 核数并行，核数多时更快）。"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STEPS = [
    ("数据审计", ["s0_audit.py"]),
    ("问题一", ["s1_products.py", "s1_demand.py"]),
    ("问题二", ["s2_evaluate.py"]),
    ("问题三", ["s3_optimize.py", "s3_preference.py", "s3_extra.py", "s3_sharing.py"]),
    ("问题四", ["s4_sensitivity.py", "s4_rolling.py", "s4_stochastic.py"]),
    ("图件", ["fig_overview.py", "fig_q1_products.py", "fig_q1_demand.py", "fig_q1_funnel.py", "fig_q1_matrix.py",
              "fig_q2_weights.py", "fig_q2_rank.py", "fig_q3_method.py", "fig_q3_pareto.py", "fig_q3_pref.py",
              "fig_q3_deploy.py", "fig_q4_sens.py", "fig_q4_wait.py", "fig_q4_tree.py"]),
    ("论文数据表", ["make_paper_tables.py"]),
]
NOISE = ("HighsMipSolverData", "findfont")          # 求解器与字体库的提示行，不影响结果


def main():
    for d in ("results", "figures"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    log = open(os.path.join(ROOT, "results", "run_log.txt"), "w", encoding="utf-8")
    t_all = time.time()
    for name, scripts in STEPS:
        for sc in scripts:
            t0 = time.time()
            r = subprocess.run([sys.executable, sc], cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
            out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if not any(k in l for k in NOISE))
            log.write(f"===== {sc} =====\n{out}\n")
            status = "完成" if r.returncode == 0 else "失败"
            print(f"[{name}] {sc:<24s} {status}  {time.time() - t0:6.1f} s", flush=True)
            if r.returncode != 0:
                print(out[-3000:])
                log.close()
                sys.exit(1)
    log.close()
    print(f"全部完成，用时 {time.time() - t_all:.0f} s。结果见 results/，图件见 figures/。")


if __name__ == "__main__":
    main()
