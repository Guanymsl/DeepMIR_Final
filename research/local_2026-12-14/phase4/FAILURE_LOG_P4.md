# FAILURE_LOG_P4

- **E6-ρ\* 一階 pooling 公式被 MC 否證。**
  - τ = 0 時 MC 最佳 ρ = 1,公式給 0.889;τ = 0.5 時 MC 為 0.21,公式給 0.38–0.48。
  - 只保留定性方向與數值結論(`results/mc_pooling.json`)。
- **band credit 初版的邊界加權錯誤。**
  - 初版除以截斷後的窗格數,會放大邊界位置,包括尾段,違反 E4 的不偏條件。
  - 已在實驗開始前改為固定分母 min(2B+1, T),並加入單元測試。
- **新穎性降級。** 以下各項都已有前例(`NOVELTY_AUDIT.md`):
  - A6 公式;
  - λ 退火;
  - noise 相依的混合權重;
  - lagged / pooled std;
  - DiffusionNFT 用於音樂;
  - RLOO = U-statistic;
  - 「RLOO 是 UMVUE」:已撤回,因為 E[s] = 0 已知時不成立。
- **Phase III `run_pool.py` 的 GPU mutex 缺陷。** 啟動時無條件把 lock owner 改成 claude-phase3,可能覆蓋 codex。
  - Phase III 的 pool 正在跑,所以沒有修改它。
  - Phase IV 的版本已改成只在 lock 空閒時取得。
- **兩項工作未完成。**
  - 獨立數學與 novelty 審查:派工呼叫失敗,Claude token 用盡,沒有完成。
  - 繁中 PDF:未產出。
- **67 頁報告的文字擷取問題。** 擷取結果(`lit/src`)公式亂碼、表格錯位。索引代理改從 md 原始檔取公式。該擷取檔不公開。

## 12-14 Codex 獨立審查後新增(詳見 MATH_PHASE4 開頭勘誤)

**數學過度主張,共 5 項:**
- E4(b) 的「無 UMVUE」;
- E8 缺少絕對值與正倍率條件;
- G1 的 q 可以為負;
- N2 忽略了隨樣本變化的分母;
- W1 把中心占比上升誤推成帶寬縮小。

**其他:**
- **C3 晚期 checkpoint 不再成立:** 2/6 組,成對差中位數 −0.019。
- **C1 的 (2B+1) 分母**會讓梯度尺度隨 t 變化。已在合成實驗開跑前改成固定分母 `fixD`。
- **waiter 程序消失:** 12-13 夜間 Phase III 結束後,Phase IV waiter 未啟動 supervisor,50 組合成實驗一組都沒跑,原因不明(筆電可能睡眠或重開)。12-14 09:26 重新部署。
- **GPU 鎖的競態:** 舊的 owner 檔是「讀取 → 寫入」兩步,不能保證跨程序互斥。
  - 改用 `LAPTOP_GPU.mutex` 原子建檔,搭配 owner 檔;讀不到 owner 檔就視為忙碌。
  - 這套鎖寫在 `local_eval_2026-12-14/eval_std/core.py`,Phase IV `run_pool` 已改用。

## 12-14 上午:整晚 0/50 的根因與防護

**事件序列**(Windows 系統事件記錄,只讀查詢):
- 01:07:59:Phase III supervisor 最後一次 heartbeat;
- 01:08:02:開始選單發出電源操作(event 1074);
- 01:08:19:系統進入睡眠(event 42);
- 約 09:00:喚醒,時鐘重新同步;
- 09:11–09:50:又進入 Modern Standby 一次。

**結果**:喚醒後 Phase III supervisor 與 Phase IV waiter 都已不存在,行程消失的確切機制無法從記錄判定。睡眠期間本來就不可能運算。

**防護(09:56 起)**:`local_eval_2026-12-14/ops/watchdog.py`
- 以 WMI 脫離 session 啟動;
- 用 `SetThreadExecutionState` 阻擋**閒置**睡眠:不改任何電源設定,行程結束即釋放;
- 每 120 s 檢查一次,服務死掉就脫離式重啟:
  - 每個服務最多 5 次;
  - 若舊 worker 還活著,不重啟,避免重複執行;
- 寫 heartbeat;
- 監管兩個服務:評估抽取、Phase IV supervisor。

**仍無法防護的情形**:
- 使用者手動睡眠或闔上螢幕;
- 重開機。重開機恢復需要 Windows 工作排程器,屬於持久性系統設定,須使用者同意。

**教訓**:
- 「脫離 session」不等於「能撐過睡眠或電源事件」;
- 需要有獨立於工作本身的 watchdog,並把 heartbeat 過期列為可見的警訊。
