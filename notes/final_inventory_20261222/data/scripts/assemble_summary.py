"""Assemble FINAL_RESULTS_SUMMARY.md = summary_head.md + master_tables.md + G5 (early, optional) + summary_qa.md (tradeoff table and early refuted rows inserted)."""
import os
h=open('summary_head.md',encoding='utf8').read()
t=open('master_tables.md',encoding='utf8').read()
g5=open('summary_g5.md',encoding='utf8').read() if os.path.exists('summary_g5.md') else '### G5 早期研究線\n\n(待補)\n'
q=open('summary_qa.md',encoding='utf8').read()
q=q.replace('TRADEOFF_TABLE',open('tradeoff.md',encoding='utf8').read().strip())
er=open('summary_early_refuted.md',encoding='utf8').read().strip() if os.path.exists('summary_early_refuted.md') else ''
q=q.replace('EARLY_REFUTED',er)
open('FINAL_RESULTS_SUMMARY.md','w',encoding='utf8').write(h+t+'\n'+g5+'\n'+q)
print('ok', len((h+t+g5+q).splitlines()))
