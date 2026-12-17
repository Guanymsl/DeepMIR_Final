# 持久化背景運算(Phase III 合成實驗)

**結論。** 背景實驗現在由一個**脫離 Claude session 程序樹**的 supervisor 管理。AI session 結束、壓縮或重啟都不會再停止運算。
- 每個 run 每 50 次更新存一次 checkpoint。被中斷的 run 從 checkpoint 續跑,結果與不中斷**逐位相同**(實測差 0.0)。
- heartbeat 與狀態每 30 秒更新一次,寫在 `logs/heartbeat.json` 與 `logs/STATUS.md`。

## 原因

- 20:00 前的 pool 是 Claude 的背景 shell 的子程序。session 結束時,這些 shell 的程序樹被一起終止,screen 2/3 停在 10/115 與 5/28。
- 實測這個 shell **不在** Windows Job Object 裡(`IsProcessInJob` = False,沒有 kill-on-close 旗標),所以停止機制是依父子關係殺程序樹,不是 job。

## 做法

1. **`synth/launch_detached.py`**:用 WMI 的 `Win32_Process.Create` 啟動程序,視窗隱藏。
   - 新程序的父程序是 `WmiPrvSE.exe`,不在 Claude shell 的程序樹裡,所以樹狀終止碰不到它。
   - 仍在使用者的互動 session(session 1)執行,CUDA 可用。
   - 不需要排程工作,不改系統設定。
2. **`synth/supervisor.py`**(單一實例,`logs/supervisor.pid`):
   - 每個佇列一個 pool:GPU 用 `run_pool.py`,沿用筆電 GPU mutex、溫度 < 84°C、外來程序 > 300 MiB 就讓出;CPU 用 `cpu_pool.py`。
   - pool 異常結束且佇列未完成時重啟,每個佇列最多 6 次。
   - 每 30 秒寫 heartbeat 與 `STATUS.md`:完成數、有 checkpoint 的進行中 run、**每類 run 的實測秒數**、剩餘時間估計、預計完成時刻。
   - 全部完成後自動結束並釋放 GPU lock。
3. **`synth/synth_flow.py` 的 mid-run checkpoint**:
   - 每個 eval 點(50 次更新)原子寫入 `<out>.ckpt.pt`,內容是 net、old、AdamW、generator 與 torch RNG 狀態、running std 狀態、已有的 rows。
   - 重啟時 cfg 相同就續跑;完成後刪除 checkpoint。
   - pool 只跳過已有最終輸出的 run。

## 驗證

| 檢查 | 結果 |
|---|---|
| 被 WMI 啟動的程序的父程序 | `WmiPrvSE.exe`,session 1,CUDA True |
| 從背景 shell 啟動測試程序後,用 TaskStop 強制停止該 shell(等同 session 結束時的處理) | 測試程序在 shell 停止(20:05)後繼續 heartbeat,跑到預定的第 47 次(20:08:57)正常結束 |
| checkpoint 續跑:E2、A6 running std、120 次更新,在第 50 次更新強制結束(exit 17)後重啟 | 從第 50 次續跑,3 個 eval 列與不中斷版本最大差 **0.0**;完成後 checkpoint 已刪 |
| supervisor 實跑 | 20:05 啟動,兩個 pool 都在跑,heartbeat 正常 |

**沒有驗證的情況。**
- 筆電睡眠:程序會暫停,醒來後續跑。
- 重開機或登出:程序會終止;重新執行下面的指令即可從 checkpoint 續跑。
- 沒有安裝開機自動啟動的排程工作(那會是持久系統設定)。

## 指令

狀態:看 `logs/STATUS.md`。

重新啟動(重開機後;已在跑時會自動拒絕第二個實例):

```
python synth/launch_detached.py "<本資料夾的完整路徑>" "<python.exe 完整路徑>" synth/supervisor.py synth/plan_phase3.json
```

停止:結束 `logs/supervisor.pid` 裡的程序及它的 pool。
- 已完成的 run 不受影響。
- 進行中的 run 下次從最後一個 checkpoint 續跑。
- GPU lock 要手動把 owner 改回 `none`。
