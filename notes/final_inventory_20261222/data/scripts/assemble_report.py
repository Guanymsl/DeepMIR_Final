"""Assemble COMPLETE_RESEARCH_REPORT.md: report_head.md (P3E table inserted) + sections S1-S4 as parts 2-5 (headings demoted one level)."""
import re
head=open('report_head.md',encoding='utf8').read().replace('P3E_VAL_TABLE',open('p3e_val_table.md',encoding='utf8').read().strip())
parts=[('第 2 部分　早期研究：P0 Reward Model、P1 DDPO / Local Credit、P2 Temporal DiffusionNFT','../sections/S1_early_phases.md'),
       ('第 3 部分　10 秒 M3 研究與 Expr4 正式規格','../sections/S2_study10s_expr4formal.md'),
       ('第 4 部分　Phase 2 / Phase 3:分析、數學與機制','../sections/S3_phase2_phase3_analysis.md'),
       ('第 5 部分　真人盲聽','../sections/S4_human_listening.md')]
out=[head]
for title,f in parts:
    txt=open(f,encoding='utf8').read()
    lines=[]; fence=False
    for L in txt.split('\n'):
        if L.startswith('```'): fence=not fence
        if not fence and re.match(r'^#{1,5} ',L): L='#'+L
        lines.append(L)
    out.append(f'\n# {title}\n\n> 來源檔:`tmp/inventory_20261222/sections/{f.split("/")[-1]}`(盤點 agent 撰寫，數字附 `路徑:行號`)。\n\n'+'\n'.join(lines))
open('COMPLETE_RESEARCH_REPORT.md','w',encoding='utf8').write('\n'.join(out))
print(sum(len(o.splitlines()) for o in out))
