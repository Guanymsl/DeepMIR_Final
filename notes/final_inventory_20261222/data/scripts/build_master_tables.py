"""Build comparable-group master tables (markdown) for FINAL_RESULTS_SUMMARY.md.
Inputs: Phase 3 tables (table04, table04c CSV), report_latest/tables (absolute_metrics, master_vs_base, backbone_v1_vs_15).
Every value is read from those files; config columns come from table01 / resolved configs (cfg_all.json) as noted."""
import csv,sys,os
P3=sys.argv[1] if len(sys.argv)>1 else '../../../final_project/research_data_20261221/phase3/tables'
RL='report_latest/tables'
out=[]
def rd(p): return list(csv.DictReader(open(p,encoding='utf8')))
# ---------- G1: locked TEST100, RTX 5090, one evaluator ----------
cfg={'B0':('1.5 Base','—','none','—','—','—','—','—','0','—','—'),
     'B1':('1.5 Base','M3 raw','DDPO','8/8','6e-4','KL β .04, clip 1e-4','1×4','200','800','—','raw'),
     'B2':('1.5 Base','M3 raw','NFT formal','8/8','1e-4','c_ref 1e-4','1×4','200','800','—','raw'),
     'B3':('1.5 Base','M3 raw','NFT c=1','8/8','1e-4','c_ref 1','1×4','200','800','—','raw'),
     'R0':('1.5 Base','z(M3)','NFT (P3)','8/8','4e-5','c_ref 1','4×4','50','800','.99',''),
     'R1':('1.5 Base','mean(z_M3,z_AB)','NFT (P3)','8/8','4e-5','c_ref 1','4×4','50','800','.99',''),
     'R2':('1.5 Base','min(z_M3,z_AB)','NFT (P3)','8/8','4e-5','c_ref 1','4×4','50','800','.99','')}
out.append('### G1 鎖定測試集 test100(RTX 5090,同一評估器;絕對值)\n')
out.append('| arm | backbone | 訓練 reward | 方法 | seed | LoRA r/α | LR | 參考正則 | prompts×rollouts/更新 | 更新數 | rollouts | EMA | 權重 | M3↑ | CE↑ | PQ↑ | CLAP↑ | FAD↓ | KL-PaSST↓ | centroid Hz | 真人有效 n |')
out.append('|'+'---|'*21)
rows=rd(os.path.join(P3,'table04_final_test_metrics.csv'))+rd(os.path.join(P3,'table04c_raw.csv'))
seen=set()
for r in rows:
    a=r['arm']; key=(a,r['seed'],r['checkpoint_type'])
    if key in seen: continue
    seen.add(key)
    c=cfg[a]; w=r['checkpoint_type'] if a.startswith('R') else (c[10] or r['checkpoint_type'])
    human={'B0':'0 可推論;pair1 S1 1 人(每對 4 題)、pick1 1 人完成(未分析)','B1':'0 可推論;pair1 S1 1 人(每對 4 題)、pick1 1 人完成(未分析)','B2':'0 可推論;pair1 S1 1 人(每對 4 題)、pick1 1 人完成(未分析)','B3':'0(pair1 S2 已部署，無作答)'}.get(a,'0')
    if a=='R1' and w=='ema' and str(r['checkpoint_update'])=='50' and str(r['seed'])=='42': human='pick2 收集中(未分析)'
    out.append(f"| {a} | {c[0]} | {c[1]} | {c[2]} | {r['seed']} | {c[3]} | {c[4]} | {c[5]} | {c[6]} | {r['checkpoint_update']} | {c[8] if a!='B0' else 0} | {c[9]} | {w} | {float(r['m3']):.3f} | {float(r['ce']):.3f} | {float(r['pq']):.3f} | {float(r['clap']):.4f} | {float(r['fad']):.2f} | {float(r['kl_passt']):.3f} | {float(r['spectral_centroid_hz']):.0f} | {human} |")
out.append('\n來源:`research_data_20261221/phase3/tables/table04_final_test_metrics.csv`、`table04c_raw.csv`、設定 `table01_training_config.csv`。M3/CE/PQ 是訓練用或相關 reward;FAD/KL-PaSST 是獨立指標;CLAP 和 M3 共用編碼器，只算部分獨立(`COMPLETE_RESEARCH_REPORT.md` §0.5)。R0–R2 在 u50 的 rollouts = 50×4×4 = 800,與 B1–B3 的 200×1×4 相同。真人 n:這些模型在任何問卷都沒有可推論的作答(pair1 S1 只有 1 位聽者看 Base/B1/B2,每對 4 題;pick1 有 1 人完成但未分析;pick2 含 R1 EMA u50,收集中)。\n')
# ---------- G2: D100 dev, abs + delta vs same-card Base ----------
absd={r['key']:r for r in rd(os.path.join(RL,'absolute_metrics.csv'))}
mvb={r['key']:r for r in rd(os.path.join(RL,'master_vs_base.csv'))}
g2=[('base5090','1.5 Base','—','—','—','0','—'),('base5070','1.5 Base','—','—','—','0','—'),
 ('nft_1686','NFT formal','1e-4','c_ref 1e-4','1×4','200','r8/α8'),('nft_rep2_90','NFT formal(同設定重跑)','1e-4','c_ref 1e-4','1×4','200','r8/α8'),('nft_rep3_90','NFT formal(同設定重跑)','1e-4','c_ref 1e-4','1×4','200','r8/α8'),
 ('nft_r01','NFT formal','1e-4','c_ref 1e-4','1×4','200','r8/α8'),('nft_s43','NFT formal','1e-4','c_ref 1e-4','1×4','200','r8/α8'),('nft_s44','NFT formal','1e-4','c_ref 1e-4','1×4','200','r8/α8'),
 ('c1_90_s42','NFT c=1','1e-4','c_ref 1','1×4','200','r8/α8'),('c1_90_s43','NFT c=1','1e-4','c_ref 1','1×4','200','r8/α8'),('c1_90_s44','NFT c=1','1e-4','c_ref 1','1×4','200','r8/α8'),('c1_70_s42','NFT c=1','1e-4','c_ref 1','1×4','200','r8/α8'),
 ('q4_lw_s42','NFT 低 LR 弱參考','4e-5','c_ref 1e-4','1×4','200','r8/α8'),('q4_ls_s42','NFT 低 LR c=1','4e-5','c_ref 1','1×4','200','r8/α8'),
 ('dose_03','NFT c=0.3','1e-4','c_ref .3','1×4','200','r8/α8'),('dose_06','NFT c=0.6','1e-4','c_ref .6','1×4','200','r8/α8'),('dose_3','NFT c=3','1e-4','c_ref 3','1×4','200','r8/α8'),
 ('u600_c1_90','NFT c=1 600 輪','1e-4','c_ref 1','1×4','600','r8/α8'),('u600_c3_90','NFT c=3 600 輪','1e-4','c_ref 3','1×4','600','r8/α8'),
 ('ar_pi_s42','AR-pi','1e-4','自適應 δ 1.2e-3','1×4','200','r8/α8'),('ar_dual_s42','AR-dual','1e-4','自適應 δ 1.2e-3','1×4','200','r8/α8'),('ar_prop_s42','AR-prop','1e-4','自適應 δ 1.2e-3','1×4','200','r8/α8'),
 ('ddpo_r04','DDPO','6e-4','KL β .04','1×4','200','r8/α8'),('ddpo_b04_s43','DDPO','6e-4','KL β .04','1×4','200','r8/α8'),('ddpo_b04_s44','DDPO','6e-4','KL β .04','1×4','200','r8/α8'),('ddpo_b04_s45','DDPO','6e-4','KL β .04','1×4','200','r8/α8'),('ddpo_b04_s46','DDPO','6e-4','KL β .04','1×4','200','r8/α8'),
 ('ddpo_b02_s42','DDPO β .02','6e-4','KL β .02','1×4','200','r8/α8'),('ddpo_b02_s43','DDPO β .02','6e-4','KL β .02','1×4','200','r8/α8'),('ddpo_b02_s44','DDPO β .02','6e-4','KL β .02','1×4','200','r8/α8'),('ddpo_b02_s45','DDPO β .02','6e-4','KL β .02','1×4','200','r8/α8'),('ddpo_b02_s46','DDPO β .02','6e-4','KL β .02','1×4','200','r8/α8'),('ddpo_b04_s43_u600','DDPO 600 輪','6e-4','KL β .04','1×4','600','r8/α8'),
 ('rubric_like','Rubric-paper-like 近似','3e-4','c_ref 1e-3, pooled adv, 39 ts','1×4','125','r8/α8'),('official_like','official-like light','3e-4','c_ref 1e-4, pooled, G24, 16 ts','1×24','100','r8/α8')]
out.append('### G2 開發集 D100(100 prompts;絕對值 + 相對同卡 Base 的差與 95% CI)\n')
out.append('| key | 卡 | seed | 方法 | LR | 參考正則 | prompts×rollouts | 更新數 | LoRA | M3 | CLAP | FAD | KL | centroid Hz | ΔM3 [CI] | ΔFAD [CI] | ΔCLAP [CI] | ΔKL [CI] | GQ |')
out.append('|'+'---|'*19)
for k,meth,lr,ref,bs,u,lora in g2:
    a=absd.get(k); m=mvb.get(k,{})
    if not a: out.append(f'| {k} | (缺) |'); continue
    out.append(f"| {k} | {a['card']} | {a['seed']} | {meth} | {lr} | {ref} | {bs} | {u} | {lora} | {float(a['M3']):.3f} | {float(a['CLAP']):.4f} | {float(a['FAD']):.2f} | {float(a['KL']):.3f} | {float(a['centroid_Hz']):.0f} | {m.get('dM3_95CI','')} | {m.get('dFAD_95CI','')} | {m.get('dCLAP_95CI','')} | {m.get('dKL_95CI','')} | {m.get('GQ','')} |")
out.append('\n來源:`report_latest/tables/absolute_metrics.csv`、`master_vs_base.csv`(叢集 `expr4_report_auto/out/20261221T165104Z`,job 2082)。CI 為 prompt 配對 bootstrap,不含訓練 seed 變異;同設定重跑在 5090 上 FAD 可差到 4.4。全部 rollouts = 更新數 × prompts × rollouts;EMA 都沒有使用。\n')
# ---------- G3: v1 ----------
out.append('### G3 ACE-Step v1(D100,每臂對 v1 自己的 Base;絕對值與差)\n')
out.append('| method | seed | backbone | state | abs M3 | abs CLAP | abs FAD | ΔM3 [CI] | ΔFAD [CI] | ΔCLAP [CI] | ΔKL [CI] | Δcentroid Hz | GQ |')
out.append('|'+'---|'*13)
for r in rd(os.path.join(RL,'backbone_v1_vs_15.csv')):
    if r['backbone'] not in ('v1','1.5'): continue
    out.append(f"| {r['method']} | {r['seed']} | {r['backbone']} | {r['comparison']} | {r['abs_M3']} | {r['abs_CLAP']} | {r['abs_FAD']} | {r['dM3_95CI']} | {r['dFAD_95CI']} | {r['dCLAP_95CI']} | {r['dKL_95CI']} | {r['dcentroid_Hz_95CI']} | {r['GQ']} |")
out.append('\n來源:`report_latest/tables/backbone_v1_vs_15.csv`。v1 是 3.5B DiT、shift 3、UMT5 文字編碼器、16 kHz vocoder,與 1.5 的絕對差混合了這些因素，只能描述。\n')
out.append('### G4 Phase 3 延長(P3E)驗證集 VAL20(RTX 5070 Ti,s42;絕對值與相對 Base 的配對差)\n')
out+= open('p3e_val_table.md',encoding='utf8').read().strip().split('\n')
out.append('\n來源:叢集 `ext/P3E_CK_*_s42_*/` 驗證輸出，本機副本 `data/snapshot/p3e_ck_s42.json`(`data/scripts/p3e_val_table.py` 產生此表)。VAL20 是驗證用 20 個 prompt(FAD 用 19 個),單一訓練 seed,CI 為 prompt 配對 bootstrap。R0–R2 設定同 G1(LR 4e-5、c_ref 1、4×4、EMA .99),u75/u100 = 1,200/1,600 rollouts。R3 = 只用 Audiobox(z_AB)當 reward。s43/s44 的同樣驗證還在排程中。\n')
open('master_tables.md','w',encoding='utf8').write('\n'.join(out)+'\n')
print(len(out))
