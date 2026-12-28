# third_party/DiffusionNFT:官方參考實作(僅供對照,未修改)

- 上游:https://github.com/NVlabs/DiffusionNFT,commit `cbb14f84b8312b620390dfcbe2fab69c1383b104`
- 授權:Apache License 2.0(`LICENSE`,與上游該 commit 的檔案相同)。Apache-2.0 允許再散布,條件是附授權全文並保留著作權與授權聲明;本目錄兩個檔案皆為上游原檔、**沒有任何修改**(`train_nft_sd3.py` 直接取自上述 commit 的 `scripts/train_nft_sd3.py`)。
- 本專案不 import 這個檔案。`tnft/objective.py` 是它的第 929–970 行(NFT 目標函式)的移植,等價性由 `tests/test_core.py` 與 `tests/test_math_checks.py` 檢查。
- 論文(arXiv)的 HTML / 文字檔屬於論文作者,不在此重散布;請由上游 README 的連結取得。
- 沒有對上游打 patch。本專案對 DiffusionNFT 的所有改動都在 `tnft/`(移植到 ACE-Step 的 flow-matching 上),不是對上游檔案的 diff。
