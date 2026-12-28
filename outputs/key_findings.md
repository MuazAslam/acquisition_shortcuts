# Key findings — CXR acquisition-shortcut experiments


*Auto-generated from 27 runs (3 conditions x 3 rho x 3 seeds).*


**1. The shortcut is real and dose-dependent.** With no correction the reliance gap rises from -0.003 at rho 0.5 to +0.845 at rho 0.9 (increase +0.848, 95% CI [0.77, 0.92]).

**2. Detectable but not used.** At rho 0.5 the source is near-perfectly detectable (probe AUC 1.000) yet the gap is ~0 (none: -0.003). Detectability is not evidence of reliance.

**3. Detection does not track reliance.** Probe AUC stays >= 0.994 at every rho while the gap ranges from ~0 to ~0.85. Spearman r_s(probe, gap) over all 27 runs = -0.09 (caveat: probe is saturated near 1.0, a ceiling effect). out_src_auc is a second operationalization of reliance that agrees with the gap (r_s = +0.99) -- confirmation, not independent evidence.

**4. Intensity corrections do not remove reliance.** Gap increase 0.5->0.9: none +0.848 [0.77,0.92]; HM +0.793 [0.72,0.86]; CLAHE +0.808 [0.73,0.88]. Decision rule (upper CI < 0.05): none did NOT remove reliance; HM did NOT remove reliance; CLAHE did NOT remove reliance.

**5. They do not remove detectability either.** Probe AUC >= 0.994 after HM and CLAHE. Expected: these are intensity/contrast methods, not site-removal methods, so this alone is not a novel result.

**6. How the shortcut fails clinically.** At rho 0.9 (none), 81% of TB patients from the 'Normal' hospital B are missed and 67% of healthy people from the 'TB' hospital A are flagged as TB.

**7. In-distribution accuracy hides the shortcut.** AUC on the aligned test set at rho 0.9 (none) is still 0.998, so a standard same-pairing test set would not reveal the problem.

**8. Robustness.** 45 test images are Sakha sub-batch; removing them changes the rho-0.9 gap by only 0.022 on average. Within-site brightness separates TB from Normal at 0.73 (Sakha) / 0.67 (Shenzhen) over audited images (0.77 / 0.69 on the 200 test images); TB is the darker class. Listed as a limitation.


*Flagged check (criterion set before analysis) -- corrections at rho 0.7.* Per-seed gaps: none [+0.64, +0.14, +0.17], hm [+0.20, +0.22, +0.00], clahe [+0.26, +0.18, +0.22]. The paired-bootstrap differences vs none (HM -0.174, 95% CI [-0.23,-0.12]; CLAHE -0.094, 95% CI [-0.16,-0.04]) are driven entirely by none seed 0 (+0.64); none seeds 1-2 (+0.14, +0.17) are BELOW hm seeds 0-1 (+0.20, +0.22). So there is NO evidence that HM or CLAHE reduces reliance at rho 0.7 (the bootstrap covers test-set variance only, not this seed variance). What rho 0.7 does show: the three none models span gaps +0.14-+0.64 (a ~4-5x range in reliance) yet all have probe AUC ~1.0 -- the probe cannot tell apart models that differ several-fold in how much they actually use the site.
