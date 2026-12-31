## Scenario A

Varying n & k with 10 non-overlapping constraints spanning equal portions of the n-range

### Uniform sampling.

#### Timing Results

| `k` | `n`  | `m`          | `randint`                                                | `randint_constrained`<br>(eager=False) | `randint_constrained`<br>(eager=True) |
| --- | ---- | ------------ | -------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| 2   | 10   | 10           | <span style="color:#00aa00">**573.8 nsec ± 0.4%**</span> | 1.725 μsec ± 0.2%                      | 1.585 μsec ± 0.3%                     |
| 4   | 10   | 10           | <span style="color:#00aa00">**574.4 nsec ± 0.4%**</span> | 2.052 μsec ± 0.1%                      | 1.997 μsec ± 0.1%                     |
| 8   | 10   | 10           | <span style="color:#00aa00">**603.0 nsec ± 0.3%**</span> | 3.046 μsec ± 0.2%                      | 3.059 μsec ± 0.2%                     |
| 2   | 100  | 10           | <span style="color:#00aa00">**583.9 nsec ± 0.4%**</span> | 1.928 μsec ± 0.4%                      | 1.972 μsec ± 0.2%                     |
| 4   | 100  | 10           | <span style="color:#00aa00">**594.2 nsec ± 0.5%**</span> | 2.701 μsec ± 0.2%                      | 2.734 μsec ± 0.1%                     |
| 8   | 100  | 10           | <span style="color:#00aa00">**582.0 nsec ± 0.3%**</span> | 4.552 μsec ± 0.2%                      | 4.483 μsec ± 0.2%                     |
| 16  | 100  | 10           | <span style="color:#00aa00">**618.1 nsec ± 0.5%**</span> | 7.903 μsec ± 0.1%                      | 7.849 μsec ± 0.2%                     |
| 32  | 100  | 10           | <span style="color:#00aa00">**646.6 nsec ± 0.5%**</span> | 15.02 μsec ± 0.2%                      | 15.02 μsec ± 0.1%                     |
| 64  | 100  | 10           | <span style="color:#00aa00">**695.4 nsec ± 0.3%**</span> | 29.52 μsec ± 0.1%                      | 29.51 μsec ± 0.2%                     |
| 2   | 1000 | 10           | <span style="color:#00aa00">**813.5 nsec ± 0.3%**</span> | 4.534 μsec ± 0.2%                      | 4.520 μsec ± 0.3%                     |
| 4   | 1000 | 10           | <span style="color:#00aa00">**848.8 nsec ± 0.4%**</span> | 7.983 μsec ± 0.2%                      | 7.938 μsec ± 0.7%                     |
| 8   | 1000 | 10           | <span style="color:#00aa00">**892.8 nsec ± 0.3%**</span> | 15.17 μsec ± 0.2%                      | 15.07 μsec ± 0.3%                     |
| 16  | 1000 | 10           | <span style="color:#00aa00">**644.0 nsec ± 0.5%**</span> | 29.32 μsec ± 0.4%                      | 29.23 μsec ± 0.4%                     |
| 32  | 1000 | 10           | <span style="color:#00aa00">**663.8 nsec ± 0.2%**</span> | 57.16 μsec ± 1.0%                      | 57.25 μsec ± 0.9%                     |
| 64  | 1000 | 10           | <span style="color:#00aa00">**697.5 nsec ± 0.3%**</span> | 117.5 μsec ± 0.5%                      | 117.1 μsec ± 0.8%                     |
| 128 | 1000 | 10           | <span style="color:#00aa00">**786.1 nsec ± 0.3%**</span> | 245.6 μsec ± 0.6%                      | 243.6 μsec ± 0.4%                     |
| 256 | 1000 | 10           | <span style="color:#00aa00">**962.2 nsec ± 0.2%**</span> | 507.0 μsec ± 2.0%                      | 500.2 μsec ± 0.5%                     |
|     |      | **Geomean:** | <span style="color:#00aa00">**683.5 nsec ± 0.3%**</span> | 13.26 μsec ± 0.4%                      | 13.15 μsec ± 0.3%                     |

#### Accuracy Results

| `k` | `n`  | `m`       | `randint`                                     | `randint_constrained`<br>(eager=False)         | `randint_constrained`<br>(eager=True)          |
| --- | ---- | --------- | --------------------------------------------- | ---------------------------------------------- | ---------------------------------------------- |
| 2   | 10   | 10        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 4   | 10   | 10        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 8   | 10   | 10        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 2   | 100  | 10        | 90.0%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 4   | 100  | 10        | 54.0%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 8   | 100  | 10        | 2.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 16  | 100  | 10        | 1.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 32  | 100  | 10        | 4.5%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 64  | 100  | 10        | 13.5%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 2   | 1000 | 10        | 90.5%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 4   | 1000 | 10        | 49.5%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 8   | 1000 | 10        | 2.5%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 16  | 1000 | 10        | 1.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 32  | 1000 | 10        | 1.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 64  | 1000 | 10        | 0.5%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 128 | 1000 | 10        | 0.5%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 256 | 1000 | 10        | 0.5%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
|     |      | **Mean:** | 35.94%                                        | <span style="color:#00aa00">**100.00%**</span> | <span style="color:#00aa00">**100.00%**</span> |
