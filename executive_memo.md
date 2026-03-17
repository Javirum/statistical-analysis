# Marketing Channel Performance Analysis — Executive Memo

**Date:** 2026-03-16
**Analyst:** Statistical Analysis Pipeline (automated)
**Dataset:** Marketing Campaign Dataset (Kaggle, 200,000 campaign records)
**Period Analyzed:** 2021-01-01 to 2021-12-11
**Channels Evaluated:** Email, Facebook, Google Ads, Instagram, Website, YouTube (6 channels)

---

## Executive Summary

An extensive statistical analysis of 200,000 marketing campaign records across
6 channels reveals that **all channels perform virtually identically** on every
key metric tested. While some statistically significant differences were detected
(particularly on binary outcomes via Fisher's exact test), the actual effect sizes are
negligibly small — well below any threshold that would justify differential budget
allocation. The channels are functionally interchangeable from a performance standpoint.

---

## Key Findings

### 1. Channel Performance Is Uniform

| Metric | Range Across Channels | Spread |
|--------|----------------------|--------|
| CPA | $634.49 – $652.30 | <1% |
| Conversion Rate | 7.98% – 8.02% | <0.5pp |
| ROAS | 5.98x – 6.00x | <0.4% |
| Profit Margin | ~83% across all channels | ~0% |

### 2. Top Performing Channels (marginal differences)

- **#1 Google Ads** — CPA $282.71, ROAS 6.00x, Conv Rate 8.02%
- **#2 Website** — CPA $283.88, ROAS 6.00x, Conv Rate 8.01%
- **#3 Email** — CPA $283.11, ROAS 5.98x, Conv Rate 8.00%

### 3. Statistical Testing Results

| Test | Comparisons | Significant (uncorrected) | Significant (FDR) | Significant (Bonferroni) |
|------|-------------|---------------------------|-------------------|--------------------------|
| t-tests (6 metrics) | 90 | 2 | 0 | 0 |
| Fisher's exact (2 outcomes) | 30 | 23 | 21 | 16 |
| **Total** | **120** | **25** | **18** | **16** |

All t-test significances vanished after multiple comparisons correction. Fisher's exact
test significances persist due to massive sample counts (~18M per channel), but effect
sizes are negligible (odds ratios between 0.993 and 1.008).

### 4. Data Adequacy (Power Analysis)

| Detectable Difference | Days Needed (80% power) | Current Data (50 weeks) |
|----------------------|------------------------|--------------------------------------|
| 5% CPA difference | 150 days | Insufficient |
| 10% CPA difference | 40 days | Adequate |
| 15% CPA difference | 20 days | Adequate |
| 20% CPA difference | 20 days | Adequate |

With the current dataset we can reliably detect CPA differences of ~10-15% or larger.
Smaller differences (<5%) would require significantly more data collection periods.

---

## Recommendations

### Resource Allocation

Given the statistical equivalence of all channels, we recommend a **near-equal
allocation** with slight tilts based on composite ranking:

| Channel | Recommended Allocation | Rationale |
|---------|----------------------|-----------|
| Google Ads | 25.0% | Rank #1 composite score |
| Website | 25.0% | Rank #2 composite score |
| Email | 14.3% | Rank #3 composite score |
| YouTube | 14.3% | Rank #4 composite score |
| Facebook | 10.7% | Rank #5 composite score |
| Instagram | 10.7% | Rank #6 composite score |

### Strategic Actions

1. **Maintain balanced spending** — No channel warrants dramatic budget shifts based on
   current data. Performance differences are <1% across all metrics.

2. **Diversify by audience and reach** — Since ROI is equivalent, channel selection should
   be driven by audience targeting, creative format fit, and reach goals rather than
   performance metrics.

3. **Run controlled A/B tests** — To detect meaningful differences (>5%), design dedicated
   experiments with sufficient duration (90+ days) and control for external variables.

4. **Monitor for trend shifts** — Set up dashboards tracking weekly CPA and ROAS by
   channel. Flag any sustained deviation >10% from baseline for investigation.

---

## Statistical Caveats

1. **Dataset source:** Kaggle marketing campaign dataset — synthetic/aggregated data
   that may not reflect real-world variance patterns.

2. **Multiple comparisons:** 120 statistical tests were performed. Benjamini-Hochberg
   FDR correction was applied to control false discovery rate. ~7 of 25 initially
   significant results were likely false positives.

3. **Confidence intervals:** 95% bootstrap CIs for CPA overlap substantially across
   all channels, confirming no meaningful difference.

4. **Statistical vs. practical significance:** Fisher's exact test detected statistically
   significant differences in click and conversion rates, but the absolute differences
   are <0.07 percentage points — far too small to be actionable.

5. **Power limitations:** Current data provides 80% power only for CPA differences
   >=10-15%. Smaller but potentially meaningful differences may go undetected.

6. **External factors:** Seasonality, market conditions, creative quality, and audience
   targeting strategies are not controlled for in this analysis.

7. **Derived metrics:** Conversions and Revenue were estimated from Conversion_Rate
   and ROI columns respectively. Results depend on these derivations being accurate.

---

## Next Steps

- [ ] Validate findings with real production data over a 90+ day controlled period
- [ ] Design A/B test framework to isolate channel effects from creative/audience factors
- [ ] Implement weekly performance monitoring dashboard with alerting
- [ ] Conduct audience-level analysis (segment by Customer_Segment, Target_Audience)
- [ ] Evaluate creative performance within channels (Campaign_Type breakdown)
- [ ] Reassess allocation quarterly as market conditions evolve
