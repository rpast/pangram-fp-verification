# Pangram false-positive check on the Liang et al. TOEFL essays

This is an independent check of Pangram's claim of 0 false positives on the 91 human-written TOEFL essays from
[Liang et al. (2023), "GPT detectors are biased against non-native English writers"](https://arxiv.org/abs/2304.02819).
In that study, seven older detectors misclassified 61% of these essays as AI-generated on average.

## Result (Pangram 4.1, REST API v3, queried 2026-12-07)

| Set | n | Flagged as AI | Rate | 95% CI (Clopper-Pearson) |
|---|---|---|---|---|
| TOEFL_real_91 (human, non-native) | 91/91 | 0 | **FPR 0.0%** | [0.0%, 4.0%]; one-sided upper bound 3.2% |
| CollegeEssay_gpt3_31 (GPT-3.5, positive control) | 14/31* | 14 | 100% | [76.8%, 100%] |

The result is the same under all three pre-registered definitions: label ≠ Human, label = AI, and `fraction_ai` > 0.5.
The highest `fraction_ai` on any TOEFL essay was 1.45e-24. The duplicate essays #46 and #51 got identical predictions.

\* The run stopped on HTTP 402 (out of credits) after 14 control essays. `python main.py run` resumes it and fetches only the missing files.

Full output: [`results.txt`](results.txt). Raw API responses: [`pangram_results/`](pangram_results/).

## Caveats

- n = 91 is small. A result of 0/91 means the true FPR on this set is below about 4%. It does not show that the FPR is 0.
- The set has been public since 2023. Pangram states it is held out from training, but that cannot be verified from outside.
  The next step is a test on ESL essays the model cannot have seen.

## Reproduce

```bash
pip install -r requirements.txt
export PANGRAM_API_KEY=...        # or put it in ~/.config/pangram/api_key
python main.py run                # resumable; never re-queries saved essays
python main.py analyze
```

The data comes from [Weixin-Liang/ChatGPT-Detector-Bias](https://github.com/Weixin-Liang/ChatGPT-Detector-Bias).
Copies are kept in `pangram_results/*.data.json`.
