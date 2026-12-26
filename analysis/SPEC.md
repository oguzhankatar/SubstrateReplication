# Definitions

Both programs follow these definitions. Every program writes `id,value,mc_se` with full floating precision; `mc_se` is the standard error of a simulated value and is empty for a calculated one.

## 1 Data
**A2** `data/laboratory_A/set2_identity.csv.gz` (one row per cell). group = `date`, film = `expID`, position = `patchID` (11..84), coupon = `patchID // 10`. Baseline: `evac_duration == 720`, `molarity` rounded to 3 digits == 0.67, `ratio == 1`. Efficiency `PCE_forward`, `PCE_backward`; fill factor `FF_forward`, `FF_backward` (as fraction or percent: bring to percent). **A2** excludes date 20230425, **A2i** includes it.
**A1** `data/laboratory_A/set1_labels.csv`: film = `sub`, position = `patch`, `pce_forward`, `pce_backward`, `ff_forward`, `ff_backward` (bring to percent). One group.
**B** `data/laboratory_B/nz2c00463_si_004.xlsx`: skip the unit row and the empty row; columns in order: file name, batch, measurement m, supplier, bottle, Voc-f, Jsc-f, FF-f, PCE-f, Voc-b, Jsc-b, FF-b, PCE-b. Drop rows without file name. File name pattern `^(\d{6})_[A-Za-z]*\d+[A-Za-z]*_(.+?)_p(\d+)_IV` gives date, substrate name, cell. group = date + batch column + bottle. **batch** (deletion unit) = date + batch column. Substrate key = group + substrate name. *Repeated names separate:* read rows in file order; for each substrate key keep the set of complete file names seen in the current copy; when a file name comes again, start a new copy (new substrate) and empty the set. Exception: file name containing `A35` with substrate name `d4` never starts a new copy. *First scan:* then stable sort by m and keep the first row per (substrate, cell). *Merged version:* no copies; first row per (substrate key, cell) after the same sort.
**Si** `data/wafer/thresholds.pkl` (pandas; own file made from Zenodo 10601293): columns x, y, gate name, threshold in V. die = (x, y). Device: walk through the rows; a new device starts when the die changes or when the gate's position in the list of the first 27 gate names is not larger than that of the previous row. First 232 devices = main (58 dies x 4). Values in mV after subtracting the mean of the same gate name over the used devices. All 27 electrodes = main; the 12 plunger gates P1..P12 = sensitivity.

## 2 Filters and rows
A cell is valid when its efficiency exists and is inside 0-30, and its fill factor in the same direction is inside [lo, hi] (both ends included). F1 = 20-90, F2 = 40-82, F0 = no fill factor condition. Direction `f`, `b`, or `m` (efficiency = mean of both; fill factor must be inside in both directions, both efficiencies inside 0-30).
Order: filter; drop groups with fewer than two films or substrates with a valid cell; position step (A only): subtract the plain mean over all remaining cells at that position; estimate.
Row name = `<set>_<filter>_<dir>[_<variant>]`. Rows:
- A2, A2i, A1, B x F1, F2 x f, b, m.
- A2, A1, B: F0 f. A2, A1: `G8` f (efficiency > 8, no fill factor condition).
- Variants, each for F1 f and F2 f: `eqw` (equal group weights; A2, B), `nopos` (A2, A1), `pref` (A1 with group = first two letters of the film name; interval deletes films), `merged` (B), `no30` (B without substrates whose name contains `3,0`), `rec6` (B, substrates with at least six recorded cells, that is rows after the first-scan step and before the filter), `val5`, `val6`, `val7` (B, at least so many valid cells). The restriction is applied before groups with fewer than two substrates are dropped.
- `same` (B): cells valid in both directions; rows `B_F1_f_same`, `B_F1_b_same`, and F2.

## 3 Estimation
Per group: g_c = mean over films of [half the mean squared difference over all within-coupon cell pairs of the film]; g_s = the same over pairs of cells on different coupons; g_b = mean over film pairs of [half the mean squared difference over all cell pairs across the two films]. Films without a value are skipped in g_c or g_s. B has no coupon: g_c = g_s = value over all cell pairs of the substrate. Groups where one of them is undefined are left out of all. Weight = number of films in the group with a valid cell minus one, the same for all three.
Components: cell = g_c, coup = g_s - g_c, sub = g_b - g_s. icc = sub/g_b; icc_coupon = (sub+coup)/g_b.
Ids: `<row>.n_cells .n_sub .n_groups .v_sub .v_coup .v_cell .icc .icc_coupon` (counts over groups that contribute).
Batch part, rows A2_F1_f, A2_F2_f, B_F1_f, B_F2_f. Groups: exactly those that contribute above (single-film groups are not used; A: values after the position step of the row). For group h with k_h films: m_hi = plain mean of the valid cells of film i, M_h = mean of m_hi, s2_h = sum_i (m_hi - M_h)^2/(k_h - 1). For two groups of different batches of one bottle (B) or different dates (A2): v_ab = [(M_a - M_b)^2 - s2_a/k_a - s2_b/k_b]/2. `<row>.v_batch` = plain mean of v_ab over the pairs of a bottle, then mean over bottles with weight (contributing groups of the bottle - 1); A2 is one bottle. Negative values are printed as they are. `.v_batch_lo`, `.v_batch_hi`: jackknife of section 4 with the same deleted units, untransformed scale, G - 1 degrees of freedom; everything from the position step on is repeated.
Supplement, an alternative definition: `<row>.v_batch_old` = g_between - g_b, g_between as follows. For a group h: M = mean over films of film means, E = mean over films of the film mean of squares, over all groups with a valid cell, single-film groups included (A: position means are those of the row, applied also to single-film dates). Pair value (E_a + E_b - 2 M_a M_b)/2. A2: plain mean over all date pairs. B: mean over pairs of different batches with the same bottle, then over bottles with weight number of groups minus one.

## 4 Intervals
Deleted unit: A2 date; B batch; A1 film; only units with a contributing group. Everything from the position step on is repeated. Quantity q: se = sqrt((G-1)/G * sum (q_i - mean q_i)^2), ends = full estimate -+ t(0.975, G-1) * se. ICC on arctanh, V on log. Ids `.G .icc_lo .icc_hi`.

## 5 Design
V(K, m) = max(sub,0) + max(coup,0)/K + cell/(K m). Power: two-sided 5 %, noncentral t, both tails, noncentrality D/sqrt(2V/S), df = 2S - ceil(S/3) - 1. S = smallest integer >= 2 with power >= 0.8. Placements KxM: A `1x1, 1x4, 4x1, 8x1, 8x2`; B `1x1, 1x4, 1x6, 1x8`.
Ids: `<row>.S_<KxM> .S_<KxM>_lo .S_<KxM>_hi` (ends from the interval of V).
**Main rows** (A2_F1_f, A2_F2_f, A2i_F1_f, A1_F1_f, A1_F2_f, B_F1_f, B_F2_f), additionally for each placement:
- `.S05_<p>`, `.S2_<p>`: gain 0.5 and 2, with `_lo`, `_hi`.
- `.gain<n>_<p>` with `_lo`, `_hi`, n = 3, 5, 10, 20: gain with power exactly 0.8 for S = n.
- `.Nind_<p>`: cells per arm when cells are independent with variance sub+coup+cell (clipped), df = 2N - 2, smallest N; `.Sind_<p>` = max(2, ceil(Nind/(K m))); `.pow_<p>` = power of the substrate-mean test at Sind with V(K, m) and the df above.
- primary placement only (A 4x1, B 1x6): `.S_b1, .S_b2, .S_b6` with G = ceil(S/b) in the df (1, 2, 6 substrates per arm and batch); `.S_tau0, .S_tau025, .S_tau05`: G = ceil(S/3) >= 2, variance 2V/S + tau^2/G, df = G - 1.
- B: `.S_remain`: V = sub + cell * mean(1/n) over the contributing substrates, n = valid cells.
- `.reml_sub .reml_coup .reml_cell .reml_S` (primary placement): restricted maximum likelihood, fixed group effects, nonnegative components, same cells as the row after the position step.
- `.p_shuffle` (Monte Carlo, 1000 shuffles): share (1+k)/(1+1000) with v_sub(shuffled) >= v_sub. B: cells permuted inside a group. A: whole coupons; inside a group and for each coupon number, film labels permuted.
- `.chk_power`, `.chk_false` (Monte Carlo, at least 20000): blocked test on real substrates at S' = 3 ceil(S/3) of the primary placement (B: of `S_remain`). Film values: A one random cell from each of four random coupons (films with cells on at least four coupons), B mean of all valid cells. Values are centred by subtracting the group mean of the film means over all cells, then multiplied by sqrt(k/(k-1)), k films in the group. Each block: six different films drawn at random from the pool of all groups, three per arm; blocks independent. Test: block + arm model on film values, df = 2S' - S'/3 - 1; gain 1 for power, 0 for false alarms.
ICC only, rows F1 f, first scan: `<set>_F1_voc.icc`, `_jsc.icc`, `_ff.icc` with `_lo`, `_hi`, for A2, A1, B (forward columns; the efficiency filter stays; absolute value of the current).

## 6 False alarms
Rows A2_F1_f, A2_F2_f, A1_F1_f, A1_F2_f, B_F1_f, B_F2_f; values after the position step (`pos`) and, for A, without it (`raw`). Placements `<S>x<n>`: A `1x4c` (four cells of one coupon that has four valid cells), `1x4s` (one cell from each of four random coupons), `1x6, 1x16, 2x8, 4x4, 3x6` (random valid cells of the film); B `1x4, 1x6, 3x6`. Usable films have enough cells; a group is usable with at least 2S usable films. 2S different films, equal-variance two-sided t-test, 5 %. Ids: `<row>.fa_<pos|raw>_<p>` (cells counted), `.._sm` (t-test on film means, S >= 2, `pos` only), `.._sh` (2 S n cells drawn at random without replacement from all cells of the usable films of the group; `pos` only), `.._ng` (usable groups), `.._npair` (groups with exactly 2S usable films). Combined with weight usable films minus one. `.._se`: delete-one-unit jackknife of the weighted mean (A2 date, B batch); A1: jackknife over films, using the draws that do not contain the film. At least 4000 draws per group, 40000 for one group. A placement of A2 or B is reported only when at least two deletion units (dates or batches) are usable; otherwise only `_ng` and `_npair` are written. `.._known` (supplement, `pos`): |difference| > 1.96 * s * sqrt(2/(S n)), s = SD (ddof 1) of all cells of the usable films in the group.

## 7 Label order
Films of A2_F1_f; value = film mean after the position step (`pce`), and film mean of `PLQY` over all rows of the film (`plqy`). Label = third letter of `expID`. Dates with more than five films. A film without a finite value counts as absent. Window = six consecutive letters, all present. con = (mean of first three - mean of last three)^2; alt = (mean of 1st, 3rd, 5th - mean of 2nd, 4th, 6th)^2; ran = mean of the squared arm difference over all splits 3 + 3. Ids `order.<pce|plqy>.con` = sum con / sum ran over all windows and dates, `.alt` likewise, `.nwin`, `.ndate` (dates with a window), `.con_se`, `.alt_se` (date jackknife), `.con_p` = share (1+k)/(1+5000) of permutations of film values among the present letters inside each date with con ratio >= observed, `.alt_p` with alt ratio <= observed (Monte Carlo).

## 8 Two published calculations
**Luber**, A2_F1_f, raw efficiencies: 16 cells as `1x16, 2x8, 4x4` from different films of one date (random valid cells); Z = (mean - mu)/(s/4), s = SD of the 16 cells (ddof 1), mu = mean of all valid cells of the date; share of |Z| > 1.96. `luber_<p>`, `_oth` (mu from films not drawn), `_sh` (16 random cells of the usable films of the date, mu as in the main version), `_ng`, `_se`. Usable films, weights and SE as in section 6 (at least S+1 usable films per date).
**Goetz**, B_F1_f and B_F2_f: components b = v_batch, s = v_sub, c = v_cell, each clipped at 0; 3 batches x 4 substrates x 5 cells, normal model. `<row>.goetz60` = coverage of the 95 % t interval from 60 cells (df 59), computed without simulation: P(A X1 < 20 (b + s/4 + c/20) X2 + 5 (s + c/5) X9 + c X48), A = 3540 (b/3 + s/12 + c/60)/t(0.975, 59)^2, X independent chi-square with 1, 2, 9, 48 degrees of freedom. `_lo`, `_hi`: delete-one-unit jackknife on the logit scale, same deleted units as in section 4, G - 1 degrees of freedom. The interval from three batch means is exactly 95 % in this model and is not computed. Supplement: `<row>.goetz60_old` = the same formula with b = v_batch_old (no interval).

## 9 Quench time
Data: A2 file, `molarity` 0.67, `ratio` 1, dates >= 20230816; setting = evac_duration/3 - 60 seconds (20, 30, 60, 120, 180, 240, 600). Forward, F1 and F2; **no position step**; `Q_F1`, `Q_F2`; variant `_drop` without films DEM and DEP. Films: OLS of film means on date + setting; cells: OLS of cells on the same terms. 21 pairs. Ids: `.n_sub, .n_cells`, `.sig_film, .sig_cell` (p < 0.05), `.holm_film, .holm_cell`, `.sig_hc3` (film model, HC3, residual df), `.ratio_med` (median over pairs of SE film / SE cell); per pair `.d_<a>_<b>` = film estimate b minus a, `.lo_ .hi_` film 95 % interval, `.hlo_ .hhi_` HC3 interval, `.dc_ .clo_ .chi_` cell estimate and interval. Shuffles (Monte Carlo, 4000; setting labels permuted among the films of each date): `.sh_film, .sh_cell` (mean share of 21 pairs with p < 0.05), `.shany_film, .shany_cell` (share of shuffles with at least one pair significant after Holm).

## 10 Silicon
Device value = mean over its electrodes. Trend: least squares on 1, x, y, x^2, y^2, xy over the device values. `raw` and `det` (residuals). Estimator of section 3 with one group, die as film, device as cell: `si_<raw|det>.v_die, .v_dev, .icc`; `det` also `.icc_lo, .icc_hi` (delete one die, trend refitted). Three levels: `.sd_gate` = sqrt of the mean over devices of the variance (ddof 1) over electrodes; `.sd_dev3` = sqrt(max(0, v_dev - mean over devices of (gate variance of the device / its number of electrodes))); `.sd_die` = sqrt(max(0, v_die)). False alarms four against four devices, all die pairs: `.fa_1x4` (exact), `.fa_1x4_se` (die jackknife of the pair matrix), `.fa_1x4_sh` (Monte Carlo, 8 random devices). Gap: absolute difference of die means (of device values); bins of Euclidean distance d in die steps: `d<1.5`, `1.5<=d<3`, `3<=d<=5`, `d>5`: `.gap_1 .. .gap_4` median, `.gapn_1 ..` number of pairs. Variants with ids `si12_...` (P1..P12 only) and `si246_...` (all 246 devices; no false alarms).

## 11 Counts
`cnt.<A2|A2i|A1|B>_<F1|F2>.eligible` (cells with an efficiency inside 0-30 before the filter), `.removed` (of these, removed by the fill factor), `cnt.<set>.outside` (cells with an efficiency outside 0-30 or missing), forward direction.

# Further items

**Tolerance.** Closed-form numbers: relative difference at most 1e-9 or absolute difference at most 1e-9. Probabilities from Imhof's integral: absolute 1e-7. REML components, slopes and their intervals: relative 1e-5 or absolute 1e-6; the resulting S must be equal. Simulated numbers: within three combined Monte Carlo standard errors (MCSE).

**Quantiles** are linear interpolations of order statistics (numpy default, type 7). MCSE of a bootstrap end = [Q(p + d) - Q(p - d)]/2 with d = sqrt(p(1 - p)/B), after conversion to the reported scale.

**Cells.** Unless stated, every item uses exactly the cells of contributing groups of the PCE row (section 3), after the position step of that row in laboratory A.

## R1 Electrical parameters

Rows A2, A1, B, F1 (main) and F2, forward. Cells: those of the PCE row (filter on PCE and fill factor); no further filter on the outcome. VOC = 1000 x column in V; JSC absolute value; FF in percent. Components, icc, icc_coupon and intervals as section 3 and 4, position step and deletions applied to the outcome itself. `mean` = plain mean of the outcome over the cells of the contributing groups before the position step. `cv` = 100 sqrt(V)/mean, V at the primary placement (A 4x1, B 1x6). S with interval (interval of V, section 4) for

(a) D = 20 mV, 1 mA cm^-2, 2 points, 1 point; also D in % of the mean and D x mean(PCE)/mean(X), the change of PCE that it would cause alone;

(b) D = mean(X)/mean(PCE) x 1 point, the same relative difference for all quantities, the one that alone changes PCE by one point. Means of the full data set, fixed in the interval.

`dicc_<a>_<b>` = icc(a) − icc(b) for voc−pce, jsc−pce, ff−pce, jsc−voc, jsc−ff, delete-one-unit jackknife of the difference, untransformed, t(G − 1).

Contribution of X to the substrate component of PCE: X* = X times mean(PCE)/mean(X), both means over the used cells of the group (day, batch-bottle, set); then the position step (A); cov_sub(a, b) = [sub(a + b) − sub(a) − sub(b)]/2 with sub = g_b − g_s of section 3; share_X = cov_sub(PCE, X*)/sub(PCE), remainder = 1 − sum of the three; delete-one-unit intervals, untransformed.

The group means in X* are calculated again in every deletion; this matters only for set 1. If sub(PCE) is not positive in the full data or in any deletion, the shares have no interval. D of (a) and (b) is fixed in the intervals.

Ids: `<set>_<filter>_<voc|jsc|ff|pce>.mean .cv .v_sub .v_coup .v_cell .icc .icc_lo .icc_hi .icc_coupon .Sa .Sa_lo .Sa_hi .Da_rel .Da_pce .Sb .Sb_lo .Sb_hi .Db`, `<set>_<filter>.dicc_<a>_<b>` with `_lo _hi`, `<set>_<filter>.share_<voc|jsc|ff|rest>` with `_lo _hi` (prefix `R1.`).

## R2 Film thickness, set 1

F1 (main) and F2, forward, cells of the PCE row. T = `meanThickness`/100 [100 nm]. T* = T minus the plain mean of T over all used cells at that position; the outcome y* likewise. Tb = plain mean of T* over the used cells of the film. Tw = T* − Tb. Q = (T − plain mean of T over all used cells)^2, formed before the position step, then Q* by the position step and Qw = Q* minus its film mean. L = log10 of `rmsThickness` or `peak2valleyThickness` (L*, Lb, Lw in the same way).

Model 0: intercept. Model 1: intercept, Tb, Tw. Model 2: Model 1 + Qw. Model 3a: Model 1 + Lb, Lw of `rmsThickness`; Model 3b: the same with `peak2valleyThickness` (one column at a time). Random: film, coupon in film, cell. Fit: REML, minimising −2 l_R = log|V| + log|X'V^-1 X| + (y − Xb)'V^-1(y − Xb) with nonnegative film and coupon components; the smallest value of the interior solution and of the three solutions with film = 0, coupon = 0 or both = 0 is taken. Slopes = GLS at these components. Models with different fixed effects are not compared by likelihood.

Output: slopes [points per 100 nm]; `diff` = slope Tb − slope Tw; components of all models; absolute change c0 − cM of each component. Intervals: delete one film, repeating position step, split and REML; untransformed; t(0.975, 37). Percentage 100(1 − cM/c0): point value only, not calculated if c0 = 0. `T_posshare` = share of the total sum of squares of T that belongs to the position means.

Model 2: vertex T_opt = mean of T − b(Tw)/(2 b(Qw)) (point value).

Sensitivity (Model 1, PCE, F1): (i) prefix (first two letters of the film name) as fixed effect, t(37); (ii) no position step in y and T; (iii) 32 position effects in the model with raw y and with T split without centring.

Every deletion repeats all steps, including the mean of T in Q. T_opt uses the mean of T and the percentiles (type 7) over all used cells of the full data. `diff` is given for Models 1 to 3b. `T_posshare` = sum over positions of n_p (mean of T at p − mean of T)^2 / sum over cells of (T − mean of T)^2. Sensitivity (iii): intercept and 31 position indicators, Tb = film mean of T, Tw = T − Tb. The sensitivity slopes have intervals by the same jackknife (`_lo _hi`). Additional ids: `.pct_film .pct_coup .pct_cell` for m1 to m3b.

Ids: `R2.<F1|F2>_<pce|voc|jsc|ff>.m<0|1|2|3a|3b>.<b_Tb|b_Tw|b_Qw|b_Lb|b_Lw|diff|film|coup|cell|d_film|d_coup|d_cell>` with `_lo _hi` for slopes, diff and d_; `.T_opt`, `R2.F1.T_posshare`; sensitivity `R2.F1_pce.s<i|ii|iii>.<b_Tb|b_Tw>`.

## R3 Fixed resources

V(n) = max(sub,0) + (max(coup,0) + cell)/n for n cells on n coupons (laboratory A) or n cells on one substrate (B); V1(4) = max(sub,0) + max(coup,0) + cell/4 for four cells on one coupon. df = 2S - ceil(S/3) - 1: S = 2 gives 2, S = 3 gives 4, S = 4 gives 5, S = 5 gives 7. S = 1 has no test. Power: noncentral t, both tails.

(a) N = 12, 24, 48, 96; n = 1, 2, 4, 6, 8 for all sets, and four on one coupon in A; only if N/n is an integer; S = N/n.

(b) S(n) = smallest S >= 2 with power >= 0.80 for 1 point; C(n) = S(n)(r + n), per arm, in units of the cost of one further cell; r = 1, 5, 10, 20, 50; n = 1..8. n_best = argmin C, the smallest n at a tie. Also all n with C <= 1.05 min C; C(1)/min C; C(8)/min C; and n_cont = sqrt(r (max(coup,0) + cell)/max(sub,0)), limited to 1..8, without rounding.

(c) V/D^2 = R^2 [rho + (1 - rho)/4], rho = 0, 0.1, ..., 0.8, R = total SD within a batch / gain = 1, 1.5, 2, 2.5, 3, 4, 5; S as in (b). The coupon part is in the cell term (four coupons).

Only combinations with an integer S of at least 2.

Id numbers are written without trailing zeros (`rho0.1`, `R2.5`).

Ids: `R3.<row>.pow_N<N>_n<n>` (`_1c` for four on one coupon), `R3.<row>.S_n<n>`, `R3.<row>.C_r<r>_n<n>`, `R3.<row>.nbest_r<r>`, `R3.<row>.ncont_r<r>`, `R3.map_rho<rho>_R<R>`. Rows A2_F1_f, A1_F1_f, B_F1_f, B_F2_f.

## R4 Complete batches

S_c = 3G, G the smallest integer >= 1 with power >= 0.80 at df = 5G - 1 and variance 2V/(3G). Because power rises with S, S_c = 3 ceil(S/3); both programs assert this. Test on batch differences: each complete batch gives one difference with variance 2V/3 + tau^2; variance of the mean (2V/3 + tau^2)/G, df = G - 1, G >= 2; S = 3G with the smallest G that reaches 0.80; tau = 0, 0.25, 0.5.

Rows: A2_F1_f, A1_F1_f, B_F1_f, B_F2_f, A2_F2_f, A1_F2_f and A2i_F1_f (set 2 with 25 April 2023), gain 1 point.

Ids: `R4.<row>.Sc`, `R4.<row>.Sb_tau0 .Sb_tau025 .Sb_tau05`, primary placement; `R4.<row>.Sc_<KxM>` for the placements of section 5.

## R5 Interval methods

Rows A2, A1, B with F1 and F2, forward. theta = log V (primary placement, V with clipped components) and atanh(icc) (icc not clipped). Unit = day (A2), batch (B), film (A1); G contributing units.

**Cluster draw.** G units are drawn with replacement from the contributing units with all their cells. In A2 and B every copy of a unit is a new unit with new group and film names; copies never meet in g_b, because g_b is formed inside a group. In A1 copies of a film are separate films for g_c, g_s and the position means, and g_b* = sum over i < j of c_i c_j h_ij / sum over i < j of c_i c_j, i and j different original films, c = number of copies, h = pair value of section 3. In A the position means are calculated again from the drawn cells, counted with their copies. Group weights: section 3.

(i) Percentile: quantiles 0.025 and 0.975 of theta*, B = 10,000. (ii) Studentized: t* = (theta* - theta)/se*, se* = delete-one-drawn-unit jackknife of the replicate (one copy deleted at a time, position step repeated); ends theta - q(0.975) se and theta - q(0.025) se, se of section 4, B = 4,000; replicates with se* = 0 or a single distinct unit are drawn again and counted. (iii) Parametric: normal film, coupon and cell effects with variances max(component, 0) on the real cells, estimator with position step, B = 10,000; ends 2 theta0 - q(0.975) and 2 theta0 - q(0.025) of theta*, moved by theta - theta0, theta0 = value of the clipped components (basic interval on the transformed scale, exact for a multiple of a chi-square).

Negative estimates stay as they are in every replicate and are clipped only inside V. Ends of V are converted to S with section 5.

Ids: `R5.<row>.V_<perc|stud|par>_lo`, `_hi` = ends of V in points squared; `R5.<row>.icc_<...>_lo`, `_hi`; `R5.<row>.S_<...>_lo`, `_hi` = ends of V converted to substrates; `R5.<row>.nredraw`. The two programs are compared on V and icc. S follows from V and may differ by the rounding that the accepted difference of V allows.

## R6 Coverage of the intervals

Rows A2_F1_f, A1_F1_f, B_F1_f, B_F2_f. Cells = cells of the contributing groups. vs, vc, ve = max(component, 0) of the row. y = d_h + sqrt(vs) a_i + sqrt(vc) b_ij + sqrt(ve) e_ijk; d_h normal with variance max(v_batch, 0) in A2 and 0 elsewhere (it cancels in B). Position effects are not simulated: the position step removes any additive ones exactly. Estimator, position step, group rules, V, icc and jackknife as section 3 and 4. R = 2,000 data sets per scenario and row.

(n) a, b, e standard normal. (t5) each = t5/sqrt(5/3). (skew) each = [0.6 z - 4 B + 0.24]/sqrt(1.2624), z standard normal, B Bernoulli(0.06). (het; A2 and B) normal, and all three effects of a day or batch multiplied by exp(0.4 z_h - 0.16), so that the mean variance is unchanged; batch = deletion unit. (mis) scenario (n); then each cell is removed with probability 1/(1 + exp(-(-2.5642215 - u))), u = (y - d_h)/sqrt(vs + vc + ve), which gives 10% on average; film and group rules are applied again. (fail) scenario (n) plus -4 points for each substrate with probability 0.05, independent.

**Truth.** n, t5, skew, het: V and icc of vs, vc, ve. mis: the same values, that is without loss, so bias from the loss counts as error. fail: vs replaced by vs + 0.05 x 0.95 x 16 = vs + 0.76.

Output per scenario: coverage of V and icc; share of intervals that end below the truth (`low_V`); median of estimate/truth for V and icc; number of data sets without an estimate or interval, counted as not covered; MCSE.

The MCSE of a median ratio is that of a quantile with p = 0.5.

Ids: `R6.<row>.<n|t5|skew|het|mis|fail>.<cov_V|cov_icc|low_V|ratio_V|ratio_icc|nofit>`.

## R7 Position and group in one model

y = measured value (no position step), cells of the row. X = one indicator per contributing group and 31 position indicators (the first position present is the reference); dependent columns are removed by rank. Film and coupon random. Same likelihood as R2, -2 l_R = log|V| + log|X'V^-1 X| + r'V^-1 r, r = y - Xb with b by GLS, dense or block form, components nonnegative with the same four candidates. Rows A2 and A1, F1 and F2. Output: three components, V and S for 4x1 and 1x4. No interval.

Ids: `R7.<row>.<sub|coup|cell|V_4x1|V_1x4|S_4x1|S_1x4>`.

## R8 Silicon wafer

Device value: section 10, 27 gates, 232 devices, gate means not repeated in deletions. u = x - 6.5, v = y - 5. Trends by least squares on device values (equal to a fit to die means, four devices per die): none (1); linear (1, u, v); radial (1, u^2 + v^2); quadratic (1, u, v, u^2, v^2, uv). Also radial with u^2 + (1.27 v)^2, for steps of 26 mm x 33 mm.

(a) v_die, v_dev, icc as section 10. `v_die_df` = sum over dies of (mean residual)^2/(58 - p) - v_dev/4, p = number of columns. `red` = 1 - v_die/v_die(none) and `red_df` = 1 - v_die_df/v_die(none). sd = sqrt(max(0, v)). Interval of icc only for quadratic.

(b) Prediction of the die mean: leave one die out; leave one block out, blocks by x in {2-4, 5-8, 9-11} and y in {2-3, 4-6, 7-8} (3, 8, 3, 9, 12, 9, 3, 8, 3 dies). R^2 = 1 - sum (m_i - prediction_i)^2 / sum (m_i - mean of the training dies)^2, both sums pooled over all dies. No interval.

(c) Moran's I = (58/W) sum_ij w_ij z_i z_j / sum_i z_i^2, w = 1 for 0 < d^2 <= 2 (191 pairs, W = 382), z = die means minus their mean, or die means of the residuals (not centred again). One-sided p for positive association. Raw: (1 + number of permuted I >= I)/(1 + 10,000). Residuals: exact for independent normal die means, P(q'(A - (W/58) I_obs M)q >= 0) with q independent standard normal, M = I - X(X'X)^-1 X', A = M w M, by Imhof's integral, checked with 10,000 simulated sets. Expected value and SD under independence are given.

(d) Semivariance. Same die: v_dev. Different dies: for each die pair the mean of the 16 half squared device differences, then the plain mean over the pairs of class k = 1, 2, ..., d^2 from k^2 - k + 1 to k^2 + k; classes with at least 30 pairs. Raw and after the quadratic trend. Pointwise 95% envelope for dies without spatial order, 10,000 sets: raw, whole dies permuted over the 58 places; residuals, die means = M q (q standard normal) rescaled to the observed sum of squares, spread inside each die as observed. The number of pairs is given for each class.

Ids: `R8.<none|lin|rad|radp|quad>.<v_die|v_dev|icc|sd_die|v_die_df|red|red_df|r2_die|r2_block|moran|moran_e|moran_sd|moran_p>`, `R8.sv_<raw|quad>_<same|1..8>` with `_lo _hi` (envelope), `R8.svn_<1..8>`.

## R9 Counts

Counted are cells, substrates with at least one cell left, groups of section 1 (A2: day; B: batch and bottle; A1: one), and deletion units (A2: day; B: batch; A1: film). An infinite value counts as missing. For A1 and B, step 2 equals step 1. Counts after each step: (1) rows of the baseline (B: after the first-scan step); (2) without the excluded day (A2 only); (3) PCE recorded; (4) PCE inside 0 to 30%; (5) fill factor recorded and inside the filter; (6) groups with at least two substrates; (7) contributing groups (= used). Forward.

Ids: `R9.<A2|A1|B>_<F1|F2>.step<1..7>_<cells|subs|groups|units>`.

## R10 Repeated values

The simulated value `A2_F2_f.fa_raw_4x4_se` (section 6) is calculated by both programs with at least 400,000 draws per day and other seeds. The results are in `results/R10_repeat.csv`. `R5.B_F2_f.icc_perc_lo` is calculated by program 2 with four times the draws (`results/extra/p2_part/`).

## R11 Positions of the cells of laboratory A

**Map** (coating from left to right for set 1; for set 2 the direction is taken over from set 1; side of view uncertain: the order across the coating may be mirrored). First digit a = coupon, second digit b = cell. Coupon column c = floor((a - 1)/2) + 1 (1 to 4 along the coating), coupon row r = 1 for odd a and 2 for even a. Inside a coupon: b = 3 upper left, 1 upper right, 4 lower left, 2 lower right. Distances are between coupon centres on the film before cutting, 16 mm x sqrt(dc^2 + dr^2). Distances inside a coupon are not stated.

**(a) Semivariance by distance.** Sets A2 and A1, filters F1 (main) and F2, forward, cells of the PCE row after the position step (section 3). A coupon pair counts if both coupons have a valid cell; its value is the mean half squared difference over its cell pairs. Classes: near = 16.0 and 22.6 mm, mid = 32.0 and 35.8 mm, far = 48.0 and 50.6 mm.

For each film: g_class = plain mean over its coupon pairs of the class. Then the plain mean over the films of a day that have the class, then the mean over days with the weight (films of the day in the PCE row - 1); days without a value are left out. Set 1 is one group (plain mean over films).

far_near = the same weighted mean of the per-film difference far - near, only films with both classes; it need not equal g_far - g_near.

matched = the same for the mean of the pairs (1,7), (1,8), (2,7), (2,8) minus the mean of (1,2), (7,8), only films with cells in all four coupons (same coupons in both parts, so a larger scatter at the ends cancels).

far_near_c4 = the same for the mean of the four pairs between coupon columns 1 and 4 minus the mean of the four pairs between columns 3 and 4, only films with a value in both.

Intervals for g_*, far_near, matched, far_near_c4: delete one day (A2) or one film (A1), position step and all steps repeated, untransformed, t quantile with G - 1 degrees of freedom.

**(b) Recurring pattern.** Same cells, values before the position step. y' = y minus the mean of the film. `posshare` = 1 - (1 - q) n/(n - P), q = sum over positions of n_p (mean of y' at p)^2 / sum of y'^2, P = positions present, n = cells. `end` = plain mean over the cells of coupon column 4 minus plain mean over all cells of columns 1 to 3, first per film (films with both), then plain mean over films, same deletions (t, G - 1). `m_c1..m_c4` = per film the mean of y' over the cells of the column, then plain mean over films. The same for the thickness of set 1 [100 nm] (prefix `T_`). `m_p<label>` = plain mean of y' over the cells at a position, also `T_m_p<label>`. posshare and the means have no interval.

Ids: `R11.<A2|A1>_<F1|F2>.<g_near|g_mid|g_far|far_near|matched|far_near_c4|end|posshare|m_c1..m_c4|m_p11..m_p84>`, `_lo _hi` where an interval is defined, `.np_near .np_mid .np_far .np_matched` (coupon pairs; films for matched); `R11.A1_<F>.T_...` for thickness.

# Network items

## Data and inputs
Cells of A2_F1_f with their in situ signals: four channels (ND, LP725, LP780, SP775), logarithm of the median of five frames, 102 blocks of 7 frames at 3 frames per second. `centred` form: the 12 days with at least six films, signals minus the mean over all films of the day, efficiency of the training cells minus the mean of the training cells of the day. `uncentred` form: all days, no centring. In `films_by_day.csv`, `selection` marks the days that were used to choose the settings of the network.

**Channel order.** Only the four cyclic orders are allowed. The order of an image sequence is the path of least cost through these states and is found from the signals alone (`restore.py`, `channel_order.csv`). Images at a change are treated as missing.

**Windows** [blocks]: 1: 0 to 2, 2: 2 to 9, 3: 9 to 17, 4: 17 to 69, 5: 69 to 81, 6: 81 to 102.

## Models
One-dimensional convolutional network: kernels 7, 5, 3, strides 2, 2, 1, padding 3, 2, 1, 24 channels, batch normalization, average pooling to four bins, dropout 0.3, one linear output (5,593 parameters). AdamW, weight decay 0.01, batches of 128, 40 epochs, one-cycle schedule with maximum 0.002, smooth L1 loss, no early stopping, ensemble of three seeds. Comparison: training mean, ridge regression and gradient boosting on 20 summary features.

## Scores
Five folds of films, balanced by day. Target cells are those on four random coupons of each test film and are the same for all splits.
- `b`, new films: training on the films of the other folds.
- `a`, new cells of known films: as `b`, after as many random cells of other films were replaced by cells on the other coupons of the test films.
- `c`, new days: training on films of other days only.

All training sets of a repeat have the same size. Three repeats. R2, correlation of film means within a day and correlation within films. Control: film means of the efficiency exchanged between the films of a day.

## Importance
Unit: percentage points of efficiency, mean of three networks, cells of films that were not used in training, ten trainings with other folds and seeds.
- Expected gradients: 200 draws per cell and network, reference = random training cell, position on the path uniform in 0 to 1.
- Occlusion: prediction minus the prediction after one channel in one window was replaced by the mean curve of the training cells.
- HiResCAM: output of the last convolutional block times its gradient, summed over the 24 feature channels.
- References: networks with random weights, networks trained on shuffled labels, the signals themselves.

## Checks of the importance methods
1. Known answer: artificial target from one channel in one window (20 targets, best possible R2 0.3). The largest mean importance lies at the target or at an input whose window mean correlates with it at r of at least 0.8, for at least 15 of 20 targets (HiResCAM 12 of 16).
2. Randomization: the rank agreement of two trained ensembles exceeds that with random weights and with shuffled labels by at least 0.2.
3. Repeatability: signed agreement of two trainings of at least 0.6.
4. Deletion: replacing the inputs in the order of importance changes the prediction more than random order and more than the order of the signal amplitude.
5. Window 1: share of the absolute expected gradients below 0.0098.

## Coverage
Quantity: mean difference in absolute importance between two channels (six pairs) or two of the windows 2 to 6 (ten pairs, per second) over 100 cells. Films with at least 25 valid cells (118 of 128). Draws: 100, 32, 16, 8 or 4 films with replacement and 100 cells in total, or four different films of one day with 25 cells each (`day`). 20,000 draws. Nominal 95% t interval with cells or with film means as units. Coverage = share of intervals that contain the mean over all films (for `day`: over the films of the other days), averaged over pairs and trainings. The expected coverage follows from the film share of the difference alone.

## Intervals
Delete-one-day jackknife with the t quantile. Networks are not trained again when a day is deleted. For importance values, the variance between the ten trainings divided by ten is added.

## N1 to N6
- **N1** Same cells and jobs with and without centring. `R2_train` = 1 - sum (y - p)^2 / sum (y - mean of the training cells)^2; `R2_test`: the reference is the mean of the target cells; `R2_day`: both measured values and predictions are centred by the day means of the target cells.
- **N2** Reference level of the channel order, calculated without the films of a day or of a fold. Margin = second smallest minus smallest total cost over the four orders of the first image.
- **N3** Ridge regression trained on cells, on cells with equal weight for every film, and on one row per film. R2 of film means.
- **N4** Coverage for films drawn without replacement. Target: mean of the 118 films.
- **N5** Numbers of test cells (1,909, 1,906, 1,917) and of training cells per model (3,063, 3,067, 3,052) in the three repeats.
- **N6** Coverage of the mean over the nine other trainings, and film means with the wider interval SE^2 = s_f^2/k + (1 + 1/9) s_T^2, s_T = SD between trainings, degrees of freedom after Welch and Satterthwaite.
