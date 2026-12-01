# Paired tests (full scale)

| Setting | Metric | Comparison | Mean diff | Positive | paired t p | Wilcoxon p |
|---|---|---|---|---|---|---|
| stationary | avg reward (pp) | sw_nb2_w500 - nb2 | +1.70 | 10/10 | 2.6e-08 | 0.002 |
| stationary | avg reward (pp) | sw_nb2_w1000 - nb2 | +1.85 | 10/10 | 2.1e-07 | 0.002 |
| stationary | avg reward (pp) | sw_nb2_w5000 - nb2 | +2.17 | 10/10 | 4.3e-09 | 0.002 |
| stationary | avg reward (pp) | full_replay_nb2 - nb2 | +2.81 | 10/10 | 8.9e-09 | 0.002 |
| stationary | avg reward (pp) | sw_nb2_w5000 - full_replay_nb2 | -0.64 | 0/10 | 0.00039 | 0.002 |
| nonstationary | avg reward (pp) | sw_nb2_w500 - nb2 | -0.25 | 4/10 | 0.41 | 0.49 |
| nonstationary | avg reward (pp) | sw_nb2_w1000 - nb2 | +0.25 | 7/10 | 0.33 | 0.19 |
| nonstationary | avg reward (pp) | sw_nb2_w5000 - nb2 | +1.58 | 10/10 | 4.4e-06 | 0.002 |
| nonstationary | post-drift reward (pp) | sw_nb2_w5000 - nb2 | -0.92 | 3/10 | 0.59 | 0.62 |
| nonstationary | recovery (steps, paired events) | sw_nb2_w5000 - nb2 | -4120 | 19/30 faster | 0.57 | 0.3 |
| nonstationary | avg reward (pp) | full_replay_nb2 - nb2 | -4.22 | 0/10 | 1e-08 | 0.002 |
| nonstationary | avg reward (pp) | sw_nb2_w5000 - full_replay_nb2 | +5.80 | 10/10 | 7.9e-09 | 0.002 |
