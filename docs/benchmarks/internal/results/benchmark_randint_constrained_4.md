### Non-uniform sampling (custom p).

#### Timing Results

| `k` | `n`  | `m`          | `randint`                                                | `randint_constrained`<br>(eager=False) | `randint_constrained`<br>(eager=True) |
| --- | ---- | ------------ | -------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| 100 | 1000 | 2            | <span style="color:#00aa00">**10.18 μsec ± 0.4%**</span> | 169.8 μsec ± 0.3%                      | 167.3 μsec ± 0.2%                     |
| 100 | 1000 | 4            | <span style="color:#00aa00">**10.10 μsec ± 0.2%**</span> | 168.5 μsec ± 0.1%                      | 168.2 μsec ± 0.2%                     |
| 100 | 1000 | 8            | <span style="color:#00aa00">**10.10 μsec ± 0.4%**</span> | 170.9 μsec ± 0.2%                      | 170.5 μsec ± 0.7%                     |
| 100 | 1000 | 16           | <span style="color:#00aa00">**10.17 μsec ± 0.4%**</span> | 176.5 μsec ± 0.2%                      | 173.1 μsec ± 0.4%                     |
| 100 | 1000 | 32           | <span style="color:#00aa00">**10.08 μsec ± 0.3%**</span> | 187.2 μsec ± 0.1%                      | 177.3 μsec ± 0.1%                     |
| 100 | 1000 | 64           | <span style="color:#00aa00">**11.19 μsec ± 0.3%**</span> | 219.0 μsec ± 0.2%                      | 188.5 μsec ± 0.2%                     |
| 100 | 1000 | 128          | <span style="color:#00aa00">**10.13 μsec ± 0.5%**</span> | 265.3 μsec ± 0.1%                      | 213.8 μsec ± 0.2%                     |
| 100 | 1000 | 256          | <span style="color:#00aa00">**10.14 μsec ± 0.4%**</span> | 324.3 μsec ± 0.2%                      | 264.4 μsec ± 0.3%                     |
| 100 | 1000 | 384          | <span style="color:#00aa00">**10.15 μsec ± 0.6%**</span> | 398.7 μsec ± 0.3%                      | 328.3 μsec ± 0.4%                     |
| 100 | 1000 | 512          | <span style="color:#00aa00">**10.10 μsec ± 0.3%**</span> | 489.4 μsec ± 0.4%                      | 402.8 μsec ± 0.3%                     |
| 100 | 1000 | 768          | <span style="color:#00aa00">**10.10 μsec ± 0.5%**</span> | 665.7 μsec ± 0.3%                      | 594.4 μsec ± 0.2%                     |
| 100 | 1000 | 1024         | <span style="color:#00aa00">**10.11 μsec ± 0.2%**</span> | 983.8 μsec ± 0.3%                      | 940.3 μsec ± 0.4%                     |
|     |      | **Geomean:** | <span style="color:#00aa00">**10.21 μsec ± 0.4%**</span> | 292.3 μsec ± 0.2%                      | 264.2 μsec ± 0.3%                     |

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
| 100 | 1000 | 384       | 0.0%                                        | 0.5%                                          | <span style="color:#00aa00">**100.0%**</span> |
| 100 | 1000 | 512       | 0.0%                                        | 0.0%                                          | <span style="color:#00aa00">**43.5%**</span>  |
| 100 | 1000 | 768       | <span style="color:#00aa00">**0.0%**</span> | <span style="color:#00aa00">**0.0%**</span>   | <span style="color:#00aa00">**0.0%**</span>   |
| 100 | 1000 | 1024      | <span style="color:#00aa00">**0.0%**</span> | <span style="color:#00aa00">**0.0%**</span>   | <span style="color:#00aa00">**0.0%**</span>   |
|     |      | **Mean:** | 0.00%                                       | 66.58%                                        | <span style="color:#00aa00">**78.62%**</span> |
