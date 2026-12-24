# EVALUATION_GUIDE:10 秒客觀評估

> **不用 controller 重跑:**評估與配對統計的完整指令在 [STANDALONE.md](STANDALONE.md) 第 6 節;評估環境(Audiobox、MuQ、CLAP)與權重取得方式在 [env/](env/README.md)。`eval10.py` 的 `TNFT_ROOT` 預設是 repo 的 `temporal_nft/`(訊號指標 `eval_extension_signal.py` 已收進該資料夾),`mean_pairwise_cos_dist` 已內嵌,不再需要私有的 eval_std。

**現況:**評估套件已在 A0 的 320 首器樂候選池(20 題 × k 0–15)上跑過;正式 A0 Baseline 是其中 k = 0 的 20 首(`docs/BENCHMARK_10S.md` 表 (b))。A3 / A1 / 正式 Best-of-N 還沒有可評估的音檔。

## 1. 指標
| 指標 | 程式 | 備註 |
|---|---|---|
| Audiobox Aesthetics PQ / CE / CU / PC | `eval/eval10.py` | PQ / CU 會獎勵截斷與靜音尾，不能當結尾品質的證據(`robustness/EVALUATOR_ROBUSTNESS.md`);正式比較前先做響度對齊 |
| CLAP laion-unfused(文字對齊) | `eval/eval10.py` | 對輕度雜訊不敏感 |
| CLAP HW3 協定(`music_audioset_epoch_15_esc_90.14.pt`) | `eval/clap_hw3_10s.py` | HW3 指定的 checkpoint |
| MuQ-MuLan(文字對齊) | `eval/eval10.py` | 加性雜訊會提高分數，不能當 reward-hacking 的反證 |
| KL-PaSST(softmax 與 av-benchmark sigmoid 版) | `eval/eval10.py` | 只對有 MusicCaps 參考音訊的 prompt 計算 |
| FD-VGGish | `eval/eval10.py` | 小 n 的 set-level 值，不是標準 FAD,只作描述 |
| 訊號統計(最後有聲時間、尾端靜音、last1_rel_db、clipping) | `eval/eval10.py` | 10 秒版:body = [1, 9) s,last1 = [9, 10) s |
| 人聲合規檢查(PaSST 人聲類 + CLAP 零樣本) | `eval/vocal_check.py` | 門檻 = 器樂參考音訊的第 95 百分位;召回率低(合併約 0.50),標記只記錄，不刪檔 |
| 舊 AIME RM | gen10 寫入的參考欄 | 只作參考 |
| 主線 RM(M3) | `train/score_dir.py` | 只作訓練目標與 BoN 選擇器，不當獨立證據 |
| MQAScore | HW3 協定 | 10 秒版還沒跑;只能用 320 首器樂池(`docs/MQA_POOL_AUDIT.md`) |

- `laion/larger_clap_music` 的公開權重是壞的(文字塔 LayerNorm 全是 1.0),不要用(`eval/larger_clap_music_check.json`)。
- 老師指定的三項必測指標**尚未確認**。最可能是 FD-VGGish、KL-PaSST、CLAP(HW3 協定),三項都已實作(`eval/README.md` §1)。

## 2. 需要的東西(不在 repo 裡)
| 項目 | 指定方式 |
|---|---|
| gen10 產生的音檔與 per-clip JSON(`<example_id>_k<k>.wav`,48 kHz,剛好 10 秒) | `--clips <arm 資料夾>` |
| prompt manifest(caption、ytid) | `GCCA_ROOT`;凍結的最終集會被拒絕讀取 |
| MusicCaps 參考音訊壓縮檔(KL-PaSST、vocal_check 校準) | `STUDY10S_MUSICCAPS_ZIP` |
| 評估器權重(Audiobox、CLAP、MuQ、PaSST、VGGish) | 各套件的快取(HF / torch hub) |
| 放 TemporalDiffusionNFT 等的上層資料夾 | `STUDY10S_BASE`、`TNFT_ROOT` |

## 3. 指令
```
python eval/eval10.py --clips <arm 資料夾> --out <dir> --label PROVISIONAL [--device cuda|cpu]
python eval/clap_hw3_10s.py --clips <arm 資料夾> --manifest gradient_eval.json --ckpt <CKPT> --out <dir>
python eval/vocal_check.py score --cache <eval 輸出>/cache --calibration <dir>/calibration.json \
       --decisions dec_gradient_eval.json --out <dir>/scores_<name>.csv
python eval/paired.py --a A0/per_clip.csv --b A3/per_clip.csv --out paired.json      # 差值 = B − A
python math/bon/apply_prereg_oldrm.py <per_clip.csv> <out.json>                    # BoN 探索(舊 RM 選擇器)
```
- 統計:以 prompt 為單位的配對 bootstrap(B = 10000)95% CI;同 prompt、同生成種子配對。多個對比時標明是否預先登記。
- 所有模型的面板都套用同一份 vocal_check(相同門檻);合規失敗只記錄，不針對特定模型重生成。
- 排名只在同一張卡、同一個 seed 內比較。

## 4. 已公開的結果
- `results/A0_instr20_perclip_anonymised.csv`:A0 器樂池 320 首的逐首指標，只有 prompt 序號，沒有 id。
- `docs/BENCHMARK_10S.md`:A0 Baseline 與 BoN 候選池的探索性分析。
- `math/bon/`:BoN 理論、預先登記預測、舊 RM 與 M3 選擇器的結果。

## 5. 測試
```
cd eval && python -m unittest test_eval10 -v        # 合成訊號，只用 CPU
```
