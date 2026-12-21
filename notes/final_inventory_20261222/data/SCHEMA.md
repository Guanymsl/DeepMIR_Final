# Shared conventions for the 2026-12-22 research inventory

## CSV row schema (ALL_EXPERIMENTS.csv); one row per (model/checkpoint, evaluation set)
Columns, in this exact order (leave empty if unknown; NEVER guess a number):
exp_id,phase,date_utc,backbone,clip_seconds,reward_train,method,variant,seed,gpu,lora_rank,lora_alpha,lr,ref_type,ref_coef,group_size,prompts_per_update,optimizer_updates,total_rollouts,ema,sampler_steps,cfg,eval_set,eval_n,metric_primary_name,metric_primary_value,M3,CLAP,FAD,KL_PaSST,Audiobox_PQ,Audiobox_CE,Audiobox_CU,Audiobox_PC,other_metrics,delta_vs_base,ci95,verdict,status,comparable_group,not_comparable_reason,source_path

- phase: one of P0_RM, P1_DDPO_LC (Nov28-Dec6, ACE-Step 1.5 SFT 30 s, rm_ab etc.), P2_TNFT (Dec10-14, 30 s, AIME/MERT RM), P3_STUDY10S (Dec15-16, 10 s, M3), P4_EXPR4_FORMAL (Dec16), P5_PHASE2 (Dec17-20), P6_PHASE3 (Dec21-), P7_HUMAN (listening).
- eval_set: dev_D100 / val20 / test100 (Expr4 locked test) / heldout / validation / human_<questionnaire> / training_log etc. Say exactly which.
- metric values: absolute values when available; deltas go in delta_vs_base (format "dM3 +0.12 [+0.05,+0.19]; dFAD ...").
- verdict: e.g. GQ PASS/FAIL/NONINF, "sig p=0.04", "n.s.", "collapse".
- status: DONE / FAILED / PENDING / NOT_RUN / RETRACTED.
- comparable_group: rows that share eval set + evaluator + backbone + clip length get the same group tag (e.g. "E4_D100_5090", "E4_TEST100", "LC_test553_rmab", "TNFT_heldout").
- not_comparable_reason: required when the row cannot be compared with the Expr4 D100 tables (different RM, clip length, prompts, evaluator...).
- source_path: path relative to the folder `深度學習於音樂分析及生成/` (e.g. `final_project/notes/lc_report.md:120`), or `cluster:<rel path>` for cluster files. Never an absolute path with a user/account name.

## Writing rules
- Language: Traditional Chinese (繁體) prose; keep technical terms/IDs in English.
- Every number must be copied from a file you opened; cite it (path[:line]). If you cannot find it, write "未查到" — never estimate or recall.
- Distinguish development / validation / formal test / human results explicitly.
- Label each finding CONFIRMED / DESCRIPTIVE / PRELIMINARY / FAILED / NO-EFFECT / PENDING / RETRACTED.
- Public-repo hygiene: do NOT write cluster account names, home paths, host names, real people's names, emails, listening answer keys or private seed offsets. Use role words ("teammate", "the cluster", "<SHARED>").

## 合併時加上的欄位(`merge_csv.py`)

- `status_detail`:原本 status 括號內的細節(例如 `not_started (gate not_started)`、`scientific gate NOT_QUALIFIED`)。`status` 本身只保留 enum。
- `human_valid_n`:該模型在盲聽問卷中的有效作答數。問卷列 = 其 eval_n;模型列寫明是哪個問卷、幾人、是否已分析;沒有放進任何問卷的寫 `0(未納入盲聽)`。
- 尚未執行(PENDING / NOT_RUN)的列，若 plan 項目在快照時還沒有解析出設定，lr / ref_coef / total_rollouts 等欄位會是空的；設定以 `source_path` 指向的 YAML 為準。

