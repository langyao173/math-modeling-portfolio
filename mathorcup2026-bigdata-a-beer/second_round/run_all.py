"""一键复现：按顺序重跑全部计算、图表与论文数值。用法（在支撑材料根目录下）：
    python run_all.py                 # 全部阶段（单线程约 2.5 小时；问题二的交叉验证占绝大部分）
    python run_all.py q1 figs assets  # 只跑指定阶段
阶段：inputs（整理输入并核对附件指纹）→ q1（问题一：偏移、分解、调控、苦味检验、稳健性、孪生几何）→ q2main（问题二主评估）→ q2abl（方法对照、消融、泄漏对照、失效情形）
     → ceiling（缺陷标签的评审上限）→ q2post（逐属性信度上限、决策曲线、风格谱系、逐属性退化与覆盖率分层）
     → demo（新批次预警单演示）→ repro（独立复现核对）→ assets（论文数值宏与表格）→ figs（论文图）→ export（结果数据集）
各阶段的结果写入 q1/、q1_robust/、q2/、paper/figs/、paper/tables/、paper/numbers.tex 与 MCB2600347_计算结果.xlsx；论文用 XeLaTeX 编译 paper/main.tex。"""

import json, os, sys, time, warnings

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "code"))
warnings.filterwarnings("ignore")
STAGES = ["inputs", "q1", "q2main", "q2abl", "ceiling", "q2post", "demo", "repro", "assets", "figs", "export"]
ABL = {
    "main1": dict(augment=1),
    "noaug": dict(augment=0),
    "plain": dict(use_card=False, augment=1),
    "leak": dict(corr="file", augment=1),
    "leakn": dict(corr="mix", augment=1),
}  # 结构消融与泄漏对照：每档缺失率一次抽样，五个配置与方法对照（tag="imp"）共用同一批缺失掩码


def stage(name):
    import pandas as pd

    if name == "inputs":
        import build_inputs, build_contract

        build_inputs.run()
        F, C = build_contract.run(write=not os.path.exists("contract/folds.csv"))
    elif name == "q1":
        import q1_shift, q1_decomp, q1_design, q1_dose_raw, q1_bitter, q1_robust, q1_geometry

        q1_shift.run()
        q1_decomp.run()
        q1_design.run()
        q1_dose_raw.run()
        q1_bitter.run()
        q1_robust.run()
        q1_geometry.run()
    elif name == "q2main":
        import q2_eval

        log = q2_eval.run(tag="main", reps=(0, 1, 2), verbose=True, **q2_eval.MAIN)
        if log:
            pd.DataFrame(log).to_csv("q2/main_timing.csv", index=False)
        q2_eval.summarize("main")
        q2_eval.details("main")
    elif name == "q2abl":
        import q2_eval

        for tag, kw in ABL.items():
            q2_eval.run(tag=tag, reps=(0, 1, 2), draws=1, blocks=False, verbose=True, **kw)
            q2_eval.summarize(tag)
        q2_eval.run(tag="imp", reps=(0, 1, 2), verbose=True, **q2_eval.IMP)
        q2_eval.summarize("imp")
        q2_eval.run(tag="mnar", reps=(0, 1, 2), draws=1, blocks=False, verbose=True, rates=(), mnar=True, ablate=("unmatched",), augment=1)
        q2_eval.summarize("mnar")
        import q2_gamma_check

        q2_gamma_check.run()
        q2_eval.run(tag="main", out="q2_fixed010", reps=(0, 1, 2), gamma=.10, **q2_eval.MAIN)
        q2_eval.summarize("main", out="q2_fixed010")
        q2_eval.details("main", out="q2_fixed010")
    elif name == "ceiling":
        import q2_panel_ceiling

        q2_panel_ceiling.run()
    elif name == "q2post":
        import q2_attr_ceiling, q2_decision, q2_style_map, q2_attr_degr, q2_cover_attr, q2_pretrained_check

        q2_attr_ceiling.run()
        q2_decision.run()
        q2_style_map.run()
        q2_attr_degr.run()
        q2_cover_attr.run()
        q2_pretrained_check.summary()  # 表格基础模型的对照：只汇总 q2/pretrained/fm_results.npz 中已存的留出预测
        q2_pretrained_check.summary_missing()
    elif name == "demo":
        import predict_batch as pb, q2_eval

        P = q2_eval.prepare()
        df, pick = pb.demo(P)
        t0 = time.perf_counter()
        m, P = pb.load_model(exclude=pick, P=P)
        t1 = time.perf_counter()
        S, L, _ = pb.predict(df, m, P)
        t2 = time.perf_counter()
        os.makedirs("q2/demo", exist_ok=True)
        with open("q2/demo/timing.json", "w", encoding="utf-8") as f:
            json.dump(dict(train_s=t1-t0, predict_s_total=t2-t1, n_batches=len(df), gamma=float(m.gamma)), f, indent=2)
        df.to_csv("q2/demo/demo_input.csv", index=False)
        truth = pd.DataFrame(dict(batch=df.batch.values, true_style=P["D"]["style"][pick],
                                  fault_event=P["E"][pick, 0].astype(int)))
        truth.to_csv("q2/demo/demo_truth.csv", index=False, encoding="utf-8-sig")
        S.round(4).to_csv("q2/demo/batch_summary.csv", index=False, encoding="utf-8-sig")
        L.round(4).to_csv("q2/demo/batch_sensory.csv", index=False, encoding="utf-8-sig")
        pb.completed_table(df, m, P).round(4).to_csv("q2/demo/batch_completed.csv", index=False)
    elif name == "figs":
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt, figkit, figs_q1, figs_q2, figs_bio, figs_bio2, figs_checks

        figkit.style()
        for f in (
            figs_bio2.fig_metro,  # 技术路线（读论文数值宏，故 assets 阶段在前）
            figs_q1.fig_twin,
            figs_bio.fig_circos,  # 化合物与感官的偏移全景
            figs_q1.fig_sensory,
            figs_q1.fig_decomp,
            figs_bio.fig_oncoprint,  # 逐酒化学指纹
            figs_bio.fig_upset_levers,  # 调控抓手
            figs_bio.fig_pathway,  # 代谢通路
            figs_q2.fig_arch,
            figs_bio2.fig_degradation_fan,  # 稳定性
            figs_q2.fig_attr,
            figs_q2.fig_foundation,  # 表格基础模型在缺失输入下的保留率
            figs_bio2.fig_coverage_manhattan,  # 覆盖率
            figs_bio2.fig_style_tree,  # 风格谱系
            figs_q2.fig_fault,
            figs_q2.fig_blocks,
            figs_q2.fig_demo,
            figs_checks.fig_robust,  # 模型检验：设计选择的稳健性
        ):
            f()
            plt.close("all")
    elif name == "assets":
        import make_paper_assets

        make_paper_assets.main()
    elif name == "export":
        import export_results

        export_results.run()
    elif name == "repro":
        import reproduce_check

        reproduce_check.run()
    else:
        raise SystemExit(f"未知阶段 {name}；可选：{' '.join(STAGES)}")


if __name__ == "__main__":
    todo = sys.argv[1:] or STAGES
    for s in todo:
        t0 = time.time()
        print(f"[{s}] 开始", flush=True)
        stage(s)
        print(f"[{s}] 完成，用时 {time.time() - t0:.0f} s", flush=True)
