## Scenario A

Varying n & k with 10 non-overlapping constraints spanning equal portions of the n-range

### Uniform sampling.

#### Timing Results

| `k` | `n`  | `m`          | `randint`                                                | `randint_constrained`<br>(eager=False) | `randint_constrained`<br>(eager=True) |
| --- | ---- | ------------ | -------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| 2   | 10   | 10           | <span style="color:#00aa00">**571.4 nsec ± 0.3%**</span> | 1.621 μsec ± 0.2%                      | 1.624 μsec ± 0.2%                     |
| 4   | 10   | 10           | <span style="color:#00aa00">**611.4 nsec ± 0.3%**</span> | 2.069 μsec ± 0.4%                      | 2.085 μsec ± 0.8%                     |
| 8   | 10   | 10           | <span style="color:#00aa00">**617.8 nsec ± 0.2%**</span> | 3.052 μsec ± 0.4%                      | 3.084 μsec ± 0.3%                     |
| 2   | 100  | 10           | <span style="color:#00aa00">**593.6 nsec ± 0.4%**</span> | 1.942 μsec ± 0.1%                      | 1.952 μsec ± 0.2%                     |
| 4   | 100  | 10           | <span style="color:#00aa00">**609.7 nsec ± 0.1%**</span> | 2.727 μsec ± 0.1%                      | 2.767 μsec ± 0.2%                     |
| 8   | 100  | 10           | <span style="color:#00aa00">**620.9 nsec ± 0.4%**</span> | 4.642 μsec ± 0.2%                      | 4.513 μsec ± 0.4%                     |
| 16  | 100  | 10           | <span style="color:#00aa00">**636.5 nsec ± 0.3%**</span> | 8.125 μsec ± 0.2%                      | 8.202 μsec ± 0.1%                     |
| 32  | 100  | 10           | <span style="color:#00aa00">**694.5 nsec ± 0.1%**</span> | 15.59 μsec ± 0.1%                      | 15.66 μsec ± 0.1%                     |
| 64  | 100  | 10           | <span style="color:#00aa00">**788.7 nsec ± 0.2%**</span> | 30.16 μsec ± 0.1%                      | 29.53 μsec ± 0.3%                     |
| 2   | 1000 | 10           | <span style="color:#00aa00">**850.9 nsec ± 2.2%**</span> | 4.490 μsec ± 0.2%                      | 4.683 μsec ± 1.0%                     |
| 4   | 1000 | 10           | <span style="color:#00aa00">**896.8 nsec ± 1.5%**</span> | 8.306 μsec ± 0.9%                      | 8.335 μsec ± 0.6%                     |
| 8   | 1000 | 10           | <span style="color:#00aa00">**915.1 nsec ± 0.6%**</span> | 15.78 μsec ± 0.1%                      | 15.78 μsec ± 0.2%                     |
| 16  | 1000 | 10           | <span style="color:#00aa00">**652.9 nsec ± 0.5%**</span> | 30.87 μsec ± 0.2%                      | 30.93 μsec ± 0.1%                     |
| 32  | 1000 | 10           | <span style="color:#00aa00">**724.9 nsec ± 0.4%**</span> | 60.81 μsec ± 0.1%                      | 60.77 μsec ± 0.1%                     |
| 64  | 1000 | 10           | <span style="color:#00aa00">**736.3 nsec ± 0.4%**</span> | 124.5 μsec ± 0.1%                      | 124.3 μsec ± 0.1%                     |
| 128 | 1000 | 10           | <span style="color:#00aa00">**819.6 nsec ± 0.9%**</span> | 255.2 μsec ± 0.3%                      | 255.7 μsec ± 0.2%                     |
| 256 | 1000 | 10           | <span style="color:#00aa00">**987.9 nsec ± 0.3%**</span> | 523.3 μsec ± 0.2%                      | 522.6 μsec ± 0.2%                     |
|     |      | **Geomean:** | <span style="color:#00aa00">**714.9 nsec ± 0.5%**</span> | 13.56 μsec ± 0.2%                      | 13.60 μsec ± 0.3%                     |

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
