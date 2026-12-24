| Model | CLAP ↑ | FAD ↓ | KL-PaSST ↓ |
|---|---:|---:|---:|
| ACE-Step 1.5 Base | **0.2486** | 6.339 | 1.520 |
| + DDPO (M3) | 0.2306 | **6.286** | **1.504** |
| + DiffusionNFT (M3) | 0.1350 | 12.232 | 2.043 |

CLAP: cosine similarity between audio and original caption (music-audioset CLAP), mean of 100 prompts. FAD: VGGish Frechet distance of each model's 100 clips to the same 100 MusicCaps references (one set-level value; 100-sample estimate). KL-PaSST: mean over 100 prompts of KL(reference || generated) over PaSST AudioSet class distributions (nats). Bold = best column value by the unrounded number; "-" = not yet measured.
