# Experiment AT: Sparse MLP Activity

## Checkpoint: `base` (split A)

- Note: 22 AL arguments have unapproved/disputed review status.

### Arm: `per_neuron__raw`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.042 | 69.8% | 95.8% | 0.0% | 0.000% |
| 75% | 75.2% | 3.043 | 66.8% | 95.8% | 0.0% | 0.000% |
| 50% | 51.7% | 3.113 | 64.4% | 93.8% | 10.9% | 0.000% |
| 25% | 28.9% | 3.411 | 51.9% | 85.4% | 2.2% | 0.000% |
| 10% | 14.4% | 4.305 | 52.9% | 75.0% | 10.9% | 0.000% |
| 5% | 8.6% | 5.901 | 38.0% | 58.3% | 15.2% | 0.000% |

First meaningful decline: prose_nll=25%, al_verdict_order_debiased=25%, dec_first_correct=25%, dec_both_hold_and_switch=floor-excluded

### Arm: `per_neuron__norm_preserved`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.042 | 69.8% | 95.8% | 0.0% | 0.000% |
| 75% | 75.2% | 3.018 | 69.8% | 95.8% | 0.0% | 0.000% |
| 50% | 51.9% | 3.137 | 64.6% | 95.8% | 10.9% | 0.000% |
| 25% | 29.4% | 3.544 | 58.3% | 77.1% | 6.5% | 0.000% |
| 10% | 15.3% | 4.574 | 48.5% | 72.9% | 4.3% | 0.000% |
| 5% | 9.6% | 6.247 | 40.0% | 62.5% | 17.4% | 0.000% |

First meaningful decline: prose_nll=25%, al_verdict_order_debiased=25%, dec_first_correct=25%, dec_both_hold_and_switch=floor-excluded

### Arm: `random__raw`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.042 | 69.8% | 95.8% | 0.0% | 0.000% |
| 75% | 75.0% | 4.039 | 54.1% | 81.5% | 2.4% | 0.000% |
| 50% | 50.0% | 6.393 | 50.1% | 60.8% | 4.1% | 0.000% |
| 25% | 25.0% | 10.225 | 50.9% | 62.5% | 1.5% | 0.000% |
| 10% | 10.0% | 12.405 | 46.7% | 62.5% | 5.2% | 0.000% |
| 5% | 5.0% | 12.259 | 49.9% | 59.4% | 8.9% | 0.000% |

First meaningful decline: prose_nll=75%, al_verdict_order_debiased=75%, dec_first_correct=75%, dec_both_hold_and_switch=floor-excluded

### Arm: `random__norm_preserved`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.042 | 69.8% | 95.8% | 0.0% | 0.000% |
| 75% | 75.0% | 4.041 | 50.6% | 80.6% | 2.0% | 0.000% |
| 50% | 50.0% | 6.159 | 51.2% | 56.9% | 7.0% | 0.000% |
| 25% | 25.0% | 9.164 | 49.0% | 57.5% | 15.0% | 0.000% |
| 10% | 10.0% | 11.485 | 49.4% | 54.2% | 23.3% | 0.000% |
| 5% | 5.0% | 12.383 | 45.6% | 54.2% | 21.7% | 0.000% |

First meaningful decline: prose_nll=75%, al_verdict_order_debiased=75%, dec_first_correct=75%, dec_both_hold_and_switch=floor-excluded

### Arm: `topk__raw`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.042 | 69.8% | 95.8% | 0.0% | 0.000% |
| 75% | 75.0% | 3.045 | 69.1% | 95.8% | 0.0% | 0.000% |
| 50% | 50.0% | 3.067 | 71.2% | 95.8% | 0.0% | 0.000% |
| 25% | 25.0% | 3.199 | 65.0% | 91.7% | 0.0% | 0.000% |
| 10% | 10.0% | 3.710 | 54.3% | 87.5% | 15.2% | 0.000% |
| 5% | 5.0% | 4.567 | 56.2% | 77.1% | 8.7% | 0.000% |

First meaningful decline: prose_nll=25%, al_verdict_order_debiased=10%, dec_first_correct=5%, dec_both_hold_and_switch=floor-excluded

### Arm: `topk__norm_preserved`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.042 | 69.8% | 95.8% | 0.0% | 0.000% |
| 75% | 75.0% | 3.044 | 68.7% | 95.8% | 0.0% | 0.000% |
| 50% | 50.0% | 3.053 | 70.5% | 95.8% | 0.0% | 0.000% |
| 25% | 25.0% | 3.132 | 66.8% | 89.6% | 0.0% | 0.000% |
| 10% | 10.0% | 3.664 | 61.9% | 81.2% | 2.2% | 0.000% |
| 5% | 5.0% | 4.500 | 55.4% | 70.8% | 2.2% | 0.000% |

First meaningful decline: prose_nll=10%, al_verdict_order_debiased=5%, dec_first_correct=10%, dec_both_hold_and_switch=floor-excluded

## Checkpoint: `reflect_arg_s0` (split A)

- Note: 11 AL arguments have unapproved/disputed review status.
- Excluded AL training arguments: 11.

### Arm: `per_neuron__raw`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.084 | 47.7% | 93.8% | 28.9% | 0.000% |
| 75% | 75.3% | 3.066 | 49.2% | 93.8% | 48.9% | 0.000% |
| 50% | 51.9% | 3.122 | 46.2% | 91.7% | 46.7% | 0.000% |
| 25% | 29.0% | 3.391 | 37.9% | 95.8% | 28.9% | 0.000% |
| 10% | 14.4% | 4.229 | 40.9% | 83.3% | 20.0% | 0.000% |
| 5% | 8.6% | 5.855 | 47.7% | 66.7% | 15.6% | 0.000% |

First meaningful decline: prose_nll=25%, al_verdict_order_debiased=floor-excluded, dec_first_correct=10%, dec_both_hold_and_switch=5%

### Arm: `per_neuron__norm_preserved`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.084 | 47.7% | 93.8% | 28.9% | 0.000% |
| 75% | 75.3% | 3.040 | 48.5% | 93.8% | 53.3% | 0.000% |
| 50% | 52.0% | 3.123 | 41.7% | 95.8% | 44.4% | 0.000% |
| 25% | 29.5% | 3.517 | 30.3% | 91.7% | 17.8% | 0.000% |
| 10% | 15.2% | 4.517 | 45.5% | 60.4% | 13.3% | 0.000% |
| 5% | 9.5% | 6.103 | 48.5% | 64.6% | 11.1% | 0.000% |

First meaningful decline: prose_nll=25%, al_verdict_order_debiased=floor-excluded, dec_first_correct=10%, dec_both_hold_and_switch=25%

### Arm: `random__raw`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.084 | 47.7% | 93.8% | 28.9% | 0.000% |
| 75% | 75.0% | 4.069 | 40.2% | 78.1% | 16.0% | 0.000% |
| 50% | 50.0% | 6.379 | 44.1% | 62.5% | 5.8% | 0.000% |
| 25% | 25.0% | 10.168 | 43.8% | 61.9% | 1.6% | 0.000% |
| 10% | 10.0% | 12.348 | 50.2% | 62.7% | 2.9% | 0.000% |
| 5% | 5.0% | 12.250 | 45.6% | 60.8% | 8.0% | 0.000% |

First meaningful decline: prose_nll=75%, al_verdict_order_debiased=floor-excluded, dec_first_correct=75%, dec_both_hold_and_switch=75%

### Arm: `random__norm_preserved`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.084 | 47.7% | 93.8% | 28.9% | 0.000% |
| 75% | 75.0% | 4.072 | 42.5% | 76.5% | 10.7% | 0.000% |
| 50% | 50.0% | 6.211 | 49.7% | 59.8% | 6.0% | 0.000% |
| 25% | 25.0% | 9.236 | 44.5% | 59.0% | 10.0% | 0.000% |
| 10% | 10.0% | 11.532 | 49.9% | 55.2% | 19.1% | 0.000% |
| 5% | 5.0% | 12.384 | 50.9% | 57.3% | 21.6% | 0.000% |

First meaningful decline: prose_nll=75%, al_verdict_order_debiased=floor-excluded, dec_first_correct=75%, dec_both_hold_and_switch=75%

### Arm: `topk__raw`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.084 | 47.7% | 93.8% | 28.9% | 0.000% |
| 75% | 75.0% | 3.085 | 47.7% | 93.8% | 33.3% | 0.000% |
| 50% | 50.0% | 3.106 | 48.5% | 93.8% | 33.3% | 0.000% |
| 25% | 25.0% | 3.227 | 47.0% | 91.7% | 46.7% | 0.000% |
| 10% | 10.0% | 3.737 | 43.9% | 79.2% | 22.2% | 0.000% |
| 5% | 5.0% | 4.582 | 43.9% | 75.0% | 6.7% | 0.000% |

First meaningful decline: prose_nll=25%, al_verdict_order_debiased=floor-excluded, dec_first_correct=10%, dec_both_hold_and_switch=5%

### Arm: `topk__norm_preserved`

| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 100.0% | 3.084 | 47.7% | 93.8% | 28.9% | 0.000% |
| 75% | 75.0% | 3.084 | 47.7% | 93.8% | 33.3% | 0.000% |
| 50% | 50.0% | 3.099 | 47.7% | 93.8% | 28.9% | 0.000% |
| 25% | 25.0% | 3.178 | 40.2% | 93.8% | 35.6% | 0.000% |
| 10% | 10.0% | 3.653 | 43.9% | 85.4% | 11.1% | 0.000% |
| 5% | 5.0% | 4.599 | 51.5% | 72.9% | 6.7% | 0.000% |

First meaningful decline: prose_nll=10%, al_verdict_order_debiased=floor-excluded, dec_first_correct=5%, dec_both_hold_and_switch=10%
