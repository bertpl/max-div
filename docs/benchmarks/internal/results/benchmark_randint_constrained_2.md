### Non-uniform sampling (custom p).

#### Timing Results

| `k` | `n`  | `m`          | `randint`                                                 | `randint_constrained`<br>(eager=False) | `randint_constrained`<br>(eager=True) |
| --- | ---- | ------------ | --------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| 2   | 10   | 10           | <span style="color:#00aa00">**767.7 nsec ± 0.2%**</span>  | 1.658 μsec ± 0.2%                      | 1.658 μsec ± 0.5%                     |
| 4   | 10   | 10           | <span style="color:#00aa00">**784.1 nsec ± 0.2%**</span>  | 2.106 μsec ± 0.1%                      | 2.044 μsec ± 0.4%                     |
| 8   | 10   | 10           | <span style="color:#00aa00">**775.0 nsec ± 0.3%**</span>  | 3.066 μsec ± 0.3%                      | 3.050 μsec ± 0.3%                     |
| 2   | 100  | 10           | <span style="color:#00aa00">**1.006 μsec ± 0.3%**</span>  | 1.952 μsec ± 0.1%                      | 1.984 μsec ± 1.0%                     |
| 4   | 100  | 10           | <span style="color:#00aa00">**1.175 μsec ± 0.2%**</span>  | 2.741 μsec ± 0.2%                      | 2.808 μsec ± 0.1%                     |
| 8   | 100  | 10           | <span style="color:#00aa00">**1.475 μsec ± 0.3%**</span>  | 4.475 μsec ± 0.1%                      | 4.391 μsec ± 0.3%                     |
| 16  | 100  | 10           | <span style="color:#00aa00">**2.370 μsec ± 0.3%**</span>  | 8.219 μsec ± 0.3%                      | 8.107 μsec ± 0.2%                     |
| 32  | 100  | 10           | <span style="color:#00aa00">**2.516 μsec ± 0.2%**</span>  | 15.44 μsec ± 0.2%                      | 15.48 μsec ± 0.4%                     |
| 64  | 100  | 10           | <span style="color:#00aa00">**2.472 μsec ± 0.3%**</span>  | 29.84 μsec ± 0.1%                      | 30.04 μsec ± 0.4%                     |
| 2   | 1000 | 10           | <span style="color:#00aa00">**2.498 μsec ± 21.1%**</span> | 4.756 μsec ± 0.6%                      | 4.747 μsec ± 0.3%                     |
| 4   | 1000 | 10           | <span style="color:#00aa00">**2.851 μsec ± 0.3%**</span>  | 8.371 μsec ± 0.2%                      | 8.399 μsec ± 0.1%                     |
| 8   | 1000 | 10           | <span style="color:#00aa00">**4.608 μsec ± 0.2%**</span>  | 16.15 μsec ± 0.1%                      | 16.20 μsec ± 0.3%                     |
| 16  | 1000 | 10           | <span style="color:#00aa00">**5.035 μsec ± 0.3%**</span>  | 31.35 μsec ± 0.1%                      | 31.43 μsec ± 0.1%                     |
| 32  | 1000 | 10           | <span style="color:#00aa00">**7.800 μsec ± 0.2%**</span>  | 61.77 μsec ± 0.1%                      | 61.96 μsec ± 0.1%                     |
| 64  | 1000 | 10           | <span style="color:#00aa00">**10.03 μsec ± 0.3%**</span>  | 124.8 μsec ± 0.1%                      | 125.1 μsec ± 0.2%                     |
| 128 | 1000 | 10           | <span style="color:#00aa00">**10.58 μsec ± 0.5%**</span>  | 254.4 μsec ± 0.2%                      | 254.8 μsec ± 0.3%                     |
| 256 | 1000 | 10           | <span style="color:#00aa00">**11.41 μsec ± 0.4%**</span>  | 519.3 μsec ± 0.2%                      | 518.8 μsec ± 0.1%                     |
|     |      | **Geomean:** | <span style="color:#00aa00">**2.678 μsec ± 1.3%**</span>  | 13.65 μsec ± 0.2%                      | 13.65 μsec ± 0.3%                     |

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
