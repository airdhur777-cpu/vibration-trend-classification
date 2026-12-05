# Vibration Trend Classification

[![make.fun](https://make.fun/api/badge.svg)](https://make.fun/c/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

`main.py` classifies the trend in each machine's vibration history: it reads
every `.in` file (a JSON object with `timestamps` and `values`) in
`MAKEFUN_INPUT_DIR` and writes one JSON line per machine to the matching
`.out` file in `MAKEFUN_OUTPUT_DIR`, with a `label` (`sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`) and an
`onset_time` (or `null`).

Method: readings on the inactive floor are set aside first. On the log of the
remaining active readings, isolated glitches are dropped and the level is
analysed with robust statistics — a two-segment split scan, a spike/recovery
shape test, and a plateau-departure scan for sustained rises — all gated by
the confirmation rules (enough active readings before and after the change,
spanning enough days) and the insufficient-data rules.
