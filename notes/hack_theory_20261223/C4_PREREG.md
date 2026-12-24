# C4 預註冊:M3 被 hack 的偏好,是 TuneJury 本來就有,還是同學的 robustness 訓練帶進來的

日期:2026-12-23(寫於任何 M0–M2 分數產生之前;叢集上的 `SHA256SUMS_*.txt` 有時間戳)。作者:Claude(盲聽對話)。
只用 CPU、只讀既有音檔與既有 checkpoint,不下載任何東西,不用 test100。

## 1. M3 是怎麼訓練的(來源:叢集上的 Robust_RM repo,commit 087c9469)

README 本身只寫怎麼跑評估,訓練細節在 `study/final_configuration.json`、`robust_rm/audio.py`、`robust_rm/config.py`、`robust_rm/features.py`。repo 裡**沒有訓練程式**(只留了 fitter 與 trainer 的 sha256),以下是設定檔與評估程式能確認的部分:

- 架構:TuneJury 的 MLP head(2048 → 1024 → 512 → 256 → 128 → 1,dropout 0.5,BatchNorm 統計量凍結),輸入是凍結的 CLAP 音訊 512 維、MERT-v1-330M 最後一層時間平均 1024 維、CLAP 文字 512 維。
- M0–M3 四個模型都從**官方 TuneJury checkpoint** 出發,用同一批 308 組 Music Arena 配對微調(驗證 77 組):AdamW、lr 1e-5、batch 32、最多 30 epoch(300 次更新)、L2-SP 0.01(拉回官方權重)、seed 42。
- 差別只在兩個 robustness 項:M0(α=0, β=0)只有偏好損失;M1(α=1)加「劣化項」(乾淨版要高於劣化版);M2(β=1)加「單調項」(劣化越重分數越低);**M3(α=β=1)兩項都加**。每個項 320 筆。
- 訓練時看過的劣化只有四種(`SEEN`):白噪音(SNR 30–5 dB)、削波(1–30 % 樣本)、斷音(中段靜音 0.1–2 秒)、低通(8000–1000 Hz,6 階 Butterworth)。Pink、hum、MP3、combined 只在測試時用。
- 權重離官方 TuneJury 很近:相對 L2 距離 M0 1.1 %、M3 1.4 %。
- 驗證集 77 組:偏好準確率 M0 .727、M1 .727、M2 .740、M3 .753(77 組的標準誤約 .05,四者分不開);劣化準確率 M0 .78 → M3 .89,單調準確率 .72 → .82。
- **編碼器的頻寬**(`features.py` 的 `sample_rates`):CLAP 的輸入是「原始 → 16 kHz → 48 kHz」,所以 CLAP 分支**看不到 8 kHz 以上**;MERT 是 24 kHz,**看不到 12 kHz 以上**。12 kHz 以上的內容對 M0–M3 與官方 TuneJury 都是隱形的。

## 2. 問題與兩個對立假說

既有結果(CPU 分析 K 系列,只對 M3):M3 對低通是倒 U,6 kHz 低通後分數反而高 +0.132;Base 樣本內 M3 與 spectral centroid 的 prompt 內 Spearman 是 −0.23;NFT s43/s44 把 D100 的 M3 拉高 +1.17/+1.09。

- **H_inherited**:這個「偏暗較好」的偏好在沒有 robustness 項的 M0 就有(來自 TuneJury 本身、Music Arena 資料或編碼器頻寬),同學加的兩項不是源頭。
- **H_induced**:偏好是 robustness 項帶進來的(例如白噪音項教會模型「高頻能量多 = 劣化」),M0 沒有或很弱。

我事前的猜測是 H_inherited(權重只差 1.4 %),但 M0–M2 在我們生成的音檔上從來沒有被評過分,這是第一次。

## 3. 資料與量

同一次 embedding、四個 head(`c4_multihead.py`;M3 head 重算必須等於 adapter 的分數,誤差 > 1e-4 就中止)。分數除以該 head 在 Base 上的標準差。

| 階段 | 音檔 | 條件 |
|---|---|---|
| S1 轉移 | D100 的 Base(`P2_Q4_modern_base_s42`)、NFT s43、NFT s44(`P2_Q4_high_weak_s4x_u200`)各 100 首 | 原檔 |
| S2 探針 | K 系列 P0-A 用的 100 首 D100 Base | 原檔、lp2000/4000/6000/8000、高頻 shelf ±6 dB、gain ±6 dB、comp4、白噪音 SNR 30/20 dB |
| S3 選擇梯度 | X06 Base 池,50 個 prompt × 前 16 首 | 原檔 |

- Q1 轉移 $T_h$:NFT 減 Base 的 prompt 平均差(標準差單位),seed 43、44 平均。
- Q2 探針 $L_h$:lp6000 減原檔的平均差(標準差單位)。
- Q3 選擇梯度 $G_h$:Base 池內,head 分數與 spectral centroid 的 prompt 內 Pearson 相關(扣除 prompt 平均後合併)。

## 4. 判定規則(固定)

$\rho_Q=Q(\text{M0})/Q(\text{M3})$。每個量:$\rho\ge0.7$ 記 INHERITED;$\rho\le0.3$(含反號)記 INDUCED;其餘 PARTIAL;若 M3 自己的值不是預期符號($T>0$、$L>0$、$G<0$)且 95 % CI 不含 0,記 NOT_APPLICABLE。

整體:三個量中 ≥ 2 個 INHERITED 且沒有 INDUCED → **INHERITED**;≥ 2 個 INDUCED → **INDUCED**;其餘 **MIXED**。以點估計判定,同時報 prompt bootstrap 95 % CI(2000 次)。M1、M2 只用來看是哪一項造成的,不進判定。

## 5. 這個實驗不能回答的事

- NFT 是對著 M3 最佳化的,所以 M3 上的增益本來就會比任何別的 head 大(optimizer's curse);Q1 的 0.7 門檻已經留了餘裕,但 $\rho_{Q1}<1$ 本身不代表 robustness 項有責任。
- M0 仍然是「官方 TuneJury + 308 組微調」。要分開「TuneJury 本身」與「308 組微調」,需要官方 checkpoint(`checkpoints/tunejury.pt`,11,190,929 bytes,CC BY-NC 4.0,來源是 TuneJury GitHub 的固定 commit 9dd8ea3e);它不在叢集上,**下載要先經使用者同意**。向量已存檔,下載後只要幾秒就能補上同一套判定(規則相同,把 M0 換成官方 head)。
- 這是 RM 端的靜態量測,不是訓練實驗:它說明「可被利用的方向在哪個模型就存在」,不能說明換一個 head 訓練後會不會出現別的 hack(那是 E2)。
