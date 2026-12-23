# Qwen3-0.6B: status of large-collision runs

Status collected 23 December 2026 from Slurm accounting and Boyle logs.

## MS MARCO Passage

- The 100-step pilot (Slurm 7972) completed successfully on an A100.
- The full S=1000 run started, but did not complete the planned 3 epochs. Its last logged validation point was step 39,000 (epoch 2.40): bucket coverage was 52.45%, 71.50%, and 86.33% for B=8, 32, and 128. Mean candidates were 23,165, 73,293, and 226,774 respectively.
- The job failed while writing a PyTorch checkpoint (`PytorchStreamWriter ... file write failed`). These are intermediate training diagnostics, not final retrieval metrics.
- Neither requested retrieval-order evaluation completed. There are no Qwen Passage Recall@K or ranking results to compare.

## ORCAS

- Qwen token preparation completed. The prepared split contains 10,300,436 train queries and 104,307 validation queries.
- The document embedding stage failed (Slurm 7968, after 3:05). Its dependent S=1000 index and Qwen pilot did not run successfully. No ORCAS Qwen training or retrieval evaluation completed.

## Existing completed result

The only completed full retrieval results currently available are the earlier T5 Passage runs in [the 16 December report](2026-12-16/passage.md), across S=100/500/1000 and B=8/32/128, with and without the 8,000-candidate cap. Those results are separate from the requested Qwen runs.

## Outcome

The four requested Qwen comparisons (two corpora × two retrieval orders) have **not** been completed. Do not interpret pilot coverage or partial Passage training coverage as retrieval quality. To finish, recover disk-write/checkpoint handling for Passage, repair ORCAS embedding, then rerun the dependent training and both evaluations.
