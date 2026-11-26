  d["we"] = pd.to_datetime(d.trip_date).dt.dayofweek >= 5
# Error analysis (final blend, test trains, OOF)

Fold wRMSE: {'A': {'all': 0.118, 'near': 0.1219, 'far': 0.1154}, 'B': {'all': 0.0751, 'near': 0.0628, 'far': 0.0816}, 'C': {'all': 0.1609, 'near': 0.0838, 'far': 0.1871}} summary 0.118

27/28 in fold C are cold-start (no history before 2026-01-12): not representative of test.


## wRMSE by train group x fold

| train group | A | B | C |
|---|---|---|---|
| 27/28 | - | - | 0.3514 |
| 709/710 | 0.2334 | 0.1734 | 0.2208 |
| 731-734 | 0.0872 | 0.0496 | 0.0635 |

## wRMSE by weekend x fold

| weekend | A | B | C |
|---|---|---|---|
| False | 0.1129 | 0.06 | 0.1619 |
| True | 0.127 | 0.0965 | 0.1587 |

## wRMSE by train_n x fold

| train | A | B | C |
|---|---|---|---|
| 27 | - | - | 0.3582 |
| 28 | - | - | 0.3444 |
| 709 | 0.2465 | 0.1735 | 0.227 |
| 710 | 0.2195 | 0.1733 | 0.2147 |
| 731 | 0.0852 | 0.0364 | 0.0572 |
| 732 | 0.077 | 0.0439 | 0.0437 |
| 733 | 0.1005 | 0.0631 | 0.0783 |
| 734 | 0.0841 | 0.051 | 0.0694 |

## Bias (mean pred - mean occ) by group x fold

27/28 {'C': 0.256}
709/710 {'A': 0.158, 'B': 0.13, 'C': -0.024}
731-734 {'A': -0.009, 'B': 0.01, 'C': -0.014}

## Public/private stability (bootstrap over days, 500 draws, seed 0)

| fold | near mean/sd | far mean/sd | P(near<far) |
|---|---|---|---|
| A | 0.1215/0.0077 | 0.1142/0.0090 | 0.26 |
| B | 0.0620/0.0087 | 0.0815/0.0056 | 0.97 |
| C | 0.0836/0.0096 | 0.1871/0.0080 | 1.00 |
