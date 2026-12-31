### Non-uniform sampling (custom p).

#### Timing Results

| `k` | `n`  | `m`          | `randint`                                                | `randint_constrained`<br>(eager=False) | `randint_constrained`<br>(eager=True) |
| --- | ---- | ------------ | -------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| 2   | 10   | 10           | <span style="color:#00aa00">**738.8 nsec ± 0.5%**</span> | 1.538 μsec ± 3.0%                      | 1.567 μsec ± 0.7%                     |
| 4   | 10   | 10           | <span style="color:#00aa00">**739.6 nsec ± 0.7%**</span> | 2.052 μsec ± 0.3%                      | 2.072 μsec ± 0.6%                     |
| 8   | 10   | 10           | <span style="color:#00aa00">**799.3 nsec ± 0.4%**</span> | 3.085 μsec ± 0.3%                      | 2.994 μsec ± 0.2%                     |
| 2   | 100  | 10           | <span style="color:#00aa00">**995.2 nsec ± 0.5%**</span> | 1.949 μsec ± 0.2%                      | 1.957 μsec ± 0.4%                     |
| 4   | 100  | 10           | <span style="color:#00aa00">**1.150 μsec ± 0.4%**</span> | 2.740 μsec ± 0.2%                      | 2.736 μsec ± 0.3%                     |
| 8   | 100  | 10           | <span style="color:#00aa00">**1.446 μsec ± 0.3%**</span> | 4.426 μsec ± 0.2%                      | 4.403 μsec ± 0.3%                     |
| 16  | 100  | 10           | <span style="color:#00aa00">**2.329 μsec ± 0.3%**</span> | 7.837 μsec ± 0.3%                      | 7.843 μsec ± 0.2%                     |
| 32  | 100  | 10           | <span style="color:#00aa00">**2.426 μsec ± 0.3%**</span> | 14.69 μsec ± 0.2%                      | 14.64 μsec ± 0.2%                     |
| 64  | 100  | 10           | <span style="color:#00aa00">**2.353 μsec ± 0.3%**</span> | 28.85 μsec ± 0.2%                      | 28.97 μsec ± 0.2%                     |
| 2   | 1000 | 10           | <span style="color:#00aa00">**2.445 μsec ± 0.2%**</span> | 4.611 μsec ± 0.2%                      | 4.618 μsec ± 0.3%                     |
| 4   | 1000 | 10           | <span style="color:#00aa00">**3.785 μsec ± 0.2%**</span> | 7.926 μsec ± 0.3%                      | 7.923 μsec ± 0.4%                     |
| 8   | 1000 | 10           | <span style="color:#00aa00">**3.410 μsec ± 0.2%**</span> | 15.15 μsec ± 0.2%                      | 15.21 μsec ± 0.6%                     |
| 16  | 1000 | 10           | <span style="color:#00aa00">**4.807 μsec ± 0.5%**</span> | 29.43 μsec ± 0.5%                      | 29.11 μsec ± 0.1%                     |
| 32  | 1000 | 10           | <span style="color:#00aa00">**7.555 μsec ± 0.2%**</span> | 56.89 μsec ± 1.0%                      | 57.32 μsec ± 0.8%                     |
| 64  | 1000 | 10           | <span style="color:#00aa00">**9.700 μsec ± 0.3%**</span> | 115.3 μsec ± 0.7%                      | 115.7 μsec ± 1.0%                     |
| 128 | 1000 | 10           | <span style="color:#00aa00">**10.27 μsec ± 0.6%**</span> | 237.2 μsec ± 0.3%                      | 236.6 μsec ± 0.5%                     |
| 256 | 1000 | 10           | <span style="color:#00aa00">**10.96 μsec ± 0.5%**</span> | 486.9 μsec ± 0.5%                      | 485.5 μsec ± 0.7%                     |
|     |      | **Geomean:** | <span style="color:#00aa00">**2.609 μsec ± 0.4%**</span> | 13.07 μsec ± 0.5%                      | 13.07 μsec ± 0.4%                     |

#### Accuracy Results

| `k` | `n`  | `m`       | `randint`                                     | `randint_constrained`<br>(eager=False)         | `randint_constrained`<br>(eager=True)          |
| --- | ---- | --------- | --------------------------------------------- | ---------------------------------------------- | ---------------------------------------------- |
| 2   | 10   | 10        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 4   | 10   | 10        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 8   | 10   | 10        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 2   | 100  | 10        | 87.5%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 4   | 100  | 10        | 42.0%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 8   | 100  | 10        | 0.5%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 16  | 100  | 10        | 0.5%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 32  | 100  | 10        | 0.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 64  | 100  | 10        | 0.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 2   | 1000 | 10        | 84.5%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 4   | 1000 | 10        | 43.0%                                         | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 8   | 1000 | 10        | 0.5%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 16  | 1000 | 10        | 0.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 32  | 1000 | 10        | 0.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 64  | 1000 | 10        | 0.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 128 | 1000 | 10        | 0.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
| 256 | 1000 | 10        | 0.0%                                          | <span style="color:#00aa00">**100.0%**</span>  | <span style="color:#00aa00">**100.0%**</span>  |
|     |      | **Mean:** | 32.85%                                        | <span style="color:#00aa00">**100.00%**</span> | <span style="color:#00aa00">**100.00%**</span> |
