# Findings (generated)
Data 2007-09-17 to 2026-12-24, snapshot 920d0e2f9459. Current regime: LOW.

## Regime statistics
```
           n  episodes  mean_log_daily  std_daily  median_daily  mu_annual  sigma_annual  max_drawdown_worst_episode
regime                                                                                                              
LOW     2595        86          0.0003     0.0079        0.0005     0.0751        0.1251                      0.1093
MEDIUM  1435       113          0.0001     0.0121        0.0004     0.0463        0.1916                      0.1529
HIGH     373        48          0.0012     0.0176        0.0015     0.3502        0.2799                      0.1273
CRISIS   304        19          0.0006     0.0310        0.0012     0.2726        0.4920                      0.4054
```

## Current-regime risk
```
                 1 month  3 months  6 months
VaR 95%           0.0517    0.0830    0.1033
CVaR 95%          0.0653    0.1063    0.1331
VaR 99%           0.0737    0.1205    0.1526
CVaR 99%          0.0840    0.1403    0.1724
P(return<0)       0.4402    0.3950    0.3470
P(loss>10%)       0.0009    0.0256    0.0541
P(loss>20%)       0.0000    0.0001    0.0009
Median max DD     0.0304    0.0550    0.0765
95th pct max DD   0.0660    0.1121    0.1515
```

## Daily transition probabilities
```
col_0      LOW  MEDIUM    HIGH  CRISIS
row_0                                 
LOW     0.9672  0.0324  0.0004  0.0000
MEDIUM  0.0592  0.9213  0.0188  0.0007
HIGH    0.0027  0.0777  0.8713  0.0483
CRISIS  0.0000  0.0000  0.0625  0.9375
```

## Backtest, 1 month
```
             model  VaR  tests  breaches  observed  expected  kupiec_p
0       Regime GBM  95%     67         3    0.0448      0.05    0.8418
1       Regime GBM  99%     67         0    0.0000      0.01    0.2458
2  Historical sim.  95%     67         0    0.0000      0.05    0.0087
3  Historical sim.  99%     67         0    0.0000      0.01    0.2458
```

## Backtest, 3 months
```
             model  VaR  tests  breaches  observed  expected  kupiec_p
0       Regime GBM  95%     22         0       0.0      0.05    0.1330
1       Regime GBM  99%     22         0       0.0      0.01    0.5061
2  Historical sim.  95%     22         0       0.0      0.05    0.1330
3  Historical sim.  99%     22         0       0.0      0.01    0.5061
```

## Backtest, 6 months
```
             model  VaR  tests  breaches  observed  expected  kupiec_p
0       Regime GBM  95%     11         0       0.0      0.05    0.2881
1       Regime GBM  99%     11         0       0.0      0.01    0.6382
2  Historical sim.  95%     11         0       0.0      0.05    0.2881
3  Historical sim.  99%     11         0       0.0      0.01    0.6382
```
