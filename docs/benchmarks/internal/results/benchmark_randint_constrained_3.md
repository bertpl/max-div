## Scenario B

Fixed n=1000 & k=100 with varying number of constraints spanning random 1% portions of the n-range

### Uniform sampling.

#### Timing Results

| `k` | `n`  | `m`          | `randint`                                                | `randint_constrained`<br>(eager=False) | `randint_constrained`<br>(eager=True) |
| --- | ---- | ------------ | -------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| 100 | 1000 | 2            | <span style="color:#00aa00">**807.4 nsec ± 0.4%**</span> | 170.7 μsec ± 0.1%                      | 171.6 μsec ± 0.3%                     |
| 100 | 1000 | 4            | <span style="color:#00aa00">**807.4 nsec ± 0.4%**</span> | 171.9 μsec ± 0.2%                      | 171.9 μsec ± 0.1%                     |
| 100 | 1000 | 8            | <span style="color:#00aa00">**802.9 nsec ± 0.8%**</span> | 175.1 μsec ± 0.2%                      | 174.5 μsec ± 0.1%                     |
| 100 | 1000 | 16           | <span style="color:#00aa00">**804.9 nsec ± 0.5%**</span> | 179.0 μsec ± 0.1%                      | 176.0 μsec ± 0.1%                     |
| 100 | 1000 | 32           | <span style="color:#00aa00">**800.4 nsec ± 0.4%**</span> | 192.3 μsec ± 0.2%                      | 180.7 μsec ± 0.1%                     |
| 100 | 1000 | 64           | <span style="color:#00aa00">**801.9 nsec ± 1.0%**</span> | 226.4 μsec ± 0.1%                      | 193.4 μsec ± 0.1%                     |
| 100 | 1000 | 128          | <span style="color:#00aa00">**789.2 nsec ± 0.5%**</span> | 272.6 μsec ± 0.3%                      | 219.0 μsec ± 0.2%                     |
| 100 | 1000 | 256          | <span style="color:#00aa00">**803.3 nsec ± 0.3%**</span> | 332.8 μsec ± 0.1%                      | 271.7 μsec ± 0.2%                     |
| 100 | 1000 | 384          | <span style="color:#00aa00">**788.3 nsec ± 0.3%**</span> | 407.4 μsec ± 0.3%                      | 335.8 μsec ± 0.3%                     |
| 100 | 1000 | 512          | <span style="color:#00aa00">**813.4 nsec ± 1.4%**</span> | 502.7 μsec ± 0.6%                      | 413.8 μsec ± 0.3%                     |
| 100 | 1000 | 768          | <span style="color:#00aa00">**798.8 nsec ± 0.9%**</span> | 679.0 μsec ± 0.4%                      | 604.7 μsec ± 0.3%                     |
| 100 | 1000 | 1024         | <span style="color:#00aa00">**799.7 nsec ± 0.5%**</span> | 984.9 μsec ± 0.3%                      | 935.5 μsec ± 0.5%                     |
|     |      | **Geomean:** | <span style="color:#00aa00">**801.4 nsec ± 0.6%**</span> | 298.3 μsec ± 0.2%                      | 269.7 μsec ± 0.2%                     |

#### Accuracy Results

| `k` | `n`  | `m`       | `randint`                                   | `randint_constrained`<br>(eager=False)        | `randint_constrained`<br>(eager=True)         |
| --- | ---- | --------- | ------------------------------------------- | --------------------------------------------- | --------------------------------------------- |
| 100 | 1000 | 2         | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 4         | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 8         | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 16        | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 32        | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 64        | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 128       | 0.0%                                        | <span style="color:#00aa00">**100.0%**</span> | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 256       | 0.0%                                        | 98.5%                                         | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 384       | 0.0%                                        | 0.0%                                          | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 512       | 0.0%                                        | 0.0%                                          | <span style="color:#00aa00">**39.5%**</span>  |
| 100 | 1000 | 768       | <span style="color:#00aa00">**0.0%**</span> | <span style="color:#00aa00">**0.0%**</span>   | <span style="color:#00aa00">**0.0%**</span>   |
| 100 | 1000 | 1024      | <span style="color:#00aa00">**0.0%**</span> | <span style="color:#00aa00">**0.0%**</span>   | <span style="color:#00aa00">**0.0%**</span>   |
|     |      | **Mean:** | 0.00%                                       | 66.54%                                        | <span style="color:#00aa00">**78.29%**</span> |
