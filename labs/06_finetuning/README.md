# Lab 6: fine-tuning a small language model

Qwen2.5 with half a billion parameters turns log entries into JSON. It is asked with an instruction, with three examples, and after training
with LoRA, which is part of this code.

![Log entries with all five fields right for four methods, on layouts from training and on a new one, and the single fields in the new layout after both trainings](figure.png)

## What came out

The entry `2026-11-08 02:17 ostrzeżenie reports: saved without changes (code 8160)` should give the time, the level `warning`, the service
`reports`, the code 8160 and no number of seconds. The table shows entries with all five fields right, 60 of each kind. The names of the
services in the test occur neither in training nor in the examples.

| Method | Layouts from training | A new layout |
|---|---:|---:|
| instruction only | 5% | 0% |
| instruction and 3 examples | 23% | 2% |
| LoRA | 100% | 0% |
| LoRA, time written in 3 ways | 100% | 83% |

- The form is not the problem. Without training all 240 replies contain proper JSON, but the level is right in 40% of the entries at most.
- LoRA trains 540 672 numbers, 0.1% of the model, on 160 entries. This is enough for the layouts from training.
- In a new layout the trained model copies the service, the code and the seconds without a mistake, but it leaves the letter T in every time, as
  in `2026-10-03T04:14`. No entry in training had such a time.
- The second training has the same 160 entries, only every layout writes the time in three ways, one of them with the T. Now all times are
  right. The 10 mistakes left are levels that were copied and not translated, such as `ERR` or `błąd`.

## Code

[`src/nlplabs/finetuning.py`](../../src/nlplabs/finetuning.py), run with `python labs/06_finetuning/run.py` after
`pip install -e ".[models]"`. It downloads the model (1 GB), takes about 35 minutes on two processor cores and needs up to 8 GB of memory.

The error counts only the answer, not the instruction. The model comes with a penalty for repeated tokens, which is switched off, because here an
answer repeats parts of the question. The tests check that the correction changes nothing before training, that only the chosen layers are
trained, and that every value of an answer can be found in its entry.

## Limitations

Each training was run once. The entries come from four layouts and eight messages, real logs vary much more.
