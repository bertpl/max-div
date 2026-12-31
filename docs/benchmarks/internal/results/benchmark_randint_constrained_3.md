## Scenario B

Fixed n=1000 & k=100 with varying number of constraints spanning random 1% portions of the n-range

### Uniform sampling.

#### Timing Results

| `k` | `n`  | `m`          | `randint`                                                | `randint_constrained`<br>(eager=False) | `randint_constrained`<br>(eager=True) |
| --- | ---- | ------------ | -------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| 100 | 1000 | 2            | <span style="color:#00aa00">**769.2 nsec ± 0.4%**</span> | 153.4 μsec ± 0.3%                      | 152.9 μsec ± 0.3%                     |
| 100 | 1000 | 4            | <span style="color:#00aa00">**762.5 nsec ± 0.3%**</span> | 154.6 μsec ± 0.5%                      | 154.2 μsec ± 0.4%                     |
| 100 | 1000 | 8            | <span style="color:#00aa00">**749.5 nsec ± 0.8%**</span> | 156.6 μsec ± 0.2%                      | 155.9 μsec ± 0.3%                     |
| 100 | 1000 | 16           | <span style="color:#00aa00">**756.9 nsec ± 0.3%**</span> | 160.6 μsec ± 0.4%                      | 157.2 μsec ± 0.2%                     |
| 100 | 1000 | 32           | <span style="color:#00aa00">**755.4 nsec ± 0.4%**</span> | 173.7 μsec ± 1.2%                      | 163.0 μsec ± 1.2%                     |
| 100 | 1000 | 64           | <span style="color:#00aa00">**750.6 nsec ± 0.4%**</span> | 201.5 μsec ± 0.7%                      | 178.2 μsec ± 0.8%                     |
| 100 | 1000 | 128          | <span style="color:#00aa00">**782.5 nsec ± 0.5%**</span> | 254.9 μsec ± 0.5%                      | 204.5 μsec ± 0.3%                     |
| 100 | 1000 | 256          | <span style="color:#00aa00">**763.8 nsec ± 0.3%**</span> | 316.8 μsec ± 0.4%                      | 256.9 μsec ± 0.2%                     |
| 100 | 1000 | 384          | <span style="color:#00aa00">**789.9 nsec ± 0.6%**</span> | 392.5 μsec ± 0.3%                      | 316.5 μsec ± 0.1%                     |
| 100 | 1000 | 512          | <span style="color:#00aa00">**762.1 nsec ± 0.4%**</span> | 479.5 μsec ± 0.2%                      | 398.8 μsec ± 0.3%                     |
| 100 | 1000 | 768          | <span style="color:#00aa00">**767.5 nsec ± 0.5%**</span> | 647.4 μsec ± 0.5%                      | 574.9 μsec ± 0.3%                     |
| 100 | 1000 | 1024         | <span style="color:#00aa00">**754.3 nsec ± 0.3%**</span> | 945.5 μsec ± 0.6%                      | 905.2 μsec ± 0.6%                     |
|     |      | **Geomean:** | <span style="color:#00aa00">**763.6 nsec ± 0.4%**</span> | 275.9 μsec ± 0.5%                      | 249.4 μsec ± 0.4%                     |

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
