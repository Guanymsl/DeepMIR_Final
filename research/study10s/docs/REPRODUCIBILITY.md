# REPRODUCIBILITY:如何重現 10 秒研究的數字

> **重跑入口:**[STANDALONE.md](../STANDALONE.md)(不需要遠端 controller 的完整指令)、[env/README.md](../env/README.md)(環境、模型雜湊、資料切分重建)。下面的「公開與不公開」仍然有效:沒有音訊、權重、prompt 文字或 id。

## 公開與不公開
| 公開 | 不公開(原因) |
|---|---|
| 程式、測試、設定檔、文件 | 音檔、模型權重、checkpoint(授權與容量) |
| 匿名化的逐首指標表(results/,只有 prompt 序號，沒有 id) | prompt id、caption、manifest(資料授權;id 可以反查 MusicCaps) |
| 切分的數量與 id 雜湊(results/SPLITS_MANIFEST_instr_v2_public.json) | 凍結的最終測試集(從未開啟) |
| 數學推導、MC 程式與結果 | controller 的部署腳本與叢集設定(叢集敏感資訊) |

## 決定性
- **種子:**seed_for(*items) = int(sha256(":".join(items))[:8], 16) mod (2³¹ − 1)。
  - 生成種子：seed_for("study10s", example_id, k);
  - dev 排序：seed_for("weekend_validation", example_id)。
- **生成重現檢查:**生成 job 會重生成前幾首並與已存的 WAV 比對;最大誤差記在各 job 的 repro.json。
- **切分:**由 instrumental_filter_v2 決定，數量與 id 雜湊見 results/SPLITS_MANIFEST_instr_v2_public.json。
  - 公開版 filter 把凍結測試集的檔名換成佔位名 frozen_candidate_list,所以檔案雜湊和部署版不同;判斷邏輯相同。

## 重現步驟(有 MusicCaps 與 gcca manifest 的人)
1. 用 `code/splits10.py` 與 `code/instrumental_filter.py` 重建切分，並核對雜湊。
2. 用 `code/gen10.py` 生成。設定:ACE-Step 1.5 base、10 秒、50 steps、shift 1.0、guidance 1.0、instrumental、`[Instrumental]`。
3. 用 `eval/eval10.py` 與 `eval/clap_hw3_10s.py` 評估，再用 `eval/vocal_check.py` 做人聲檢查。
4. BoN 探索分析:`math/bon/apply_prereg_oldrm.py <per_clip.csv> <out.json>`。程式雜湊在 PREREG_HASH.txt。
5. 測試:
   - `code/`、`eval/`、`rm/`、`train/` 底下的 test_*.py;
   - 各研究資料夾的 test_*.py 或 tests/。

## 已知的重現限制
- 不同 GPU 的生成結果有微小差異。排名只在同一張卡、同一個 seed 內比較，不跨硬體或跨 seed 排名。
- 舊 RM(AIME)權重不公開，所以舊 RM 的數字只能在實驗室環境重現。
- FD-VGGish 是小 n 的 set-level 指標，不是標準 FAD。
