# MatRisk AI Technical Report

## 1. Introduction

MatRisk AI addresses a gap between material science and financial risk modelling. Commodity desks, infrastructure lenders, insurers, and ESG portfolio teams often price assets using market histories and accounting data while ignoring the material physics that drive supply quality, failure probability, maintenance cost, and substitution demand. The central research question is: can material properties and degradation signals improve financial risk estimates in commodity and infrastructure portfolios?

This submission implements a dual-domain MatRisk AI system on the DS1-DS6 datasets. It validates physical plausibility, engineers compositional and market features, trains explainable material-property models, quantifies commodity signal contribution through ablation, scores bridge RUL and credit risk, estimates insurance tail loss, ranks ESG substitution opportunities, proposes cost-constrained compositions, and packages those results in a dashboard/API plus a MatRisk Lab simulator.

## 2. Literature Review

Graph neural networks have become a standard tool for structure-property prediction because materials are naturally represented as atoms and bonds. CGCNN introduced graph convolution over crystal structures, MEGNet added global state attributes, SchNet used continuous-filter convolutions, and ALIGNN incorporated atomistic line graphs to represent bond angles. Physics-informed neural networks add scientific constraints directly to the loss, which is valuable when training data are limited or noisy. In finance, alternative data has been used for signals from satellite imagery, web data, logistics, and NLP; MatRisk AI extends that logic to material science features.

Infrastructure risk modelling traditionally combines engineering inspection ratings, survival analysis, and credit risk formulas. PD, LGD, and EAD remain standard credit quantities, while insurance catastrophe modelling uses event frequency, severity distributions, VaR, and TVaR. ESG analysis connects carbon intensity, substitution feasibility, and green bond eligibility.

## 3. Methodology

### 3.1 Data

The project uses six datasets:

- DS1 material properties with crystal system, formula, elastic moduli, band gap, stability, and density.
- DS2 commodity prices with technical indicators for eight commodities.
- DS3 infrastructure bridge records with material, condition, corrosion, thickness, traffic, loans, and insurance premium fields.
- DS4 daily cross-domain material-financial features including MQI and supply disruption probability.
- DS5 monthly element prices for cost-aware inverse design.
- DS6 historical failure events for insurance and severity calibration.

### 3.2 Validation

Material checks enforce the brief's physics constraints:

```text
K > 0
G > 0
-1 < nu < 0.5
density > 0
stable material => formation_energy < 0
E_shear = 2G(1 + nu)
E_bulk = 3K(1 - 2nu)
```

The elastic consistency audit reports the share of records where the two Young's modulus estimates are within 30 percent. Bridge validation confirms condition ratings, nonnegative corrosion, nonnegative loans/premiums, and remaining thickness not exceeding original thickness.

### 3.3 Feature Engineering

The material feature pipeline parses formulas into compositional descriptors: unique element count, total atoms, atomic-number moments, atomic-number range, and composition entropy. It adds derived physics signals such as elastic relative error, stability margin, and specific stiffness.

The financial pipeline computes point-in-time rolling returns, volatility, moving averages, 21-day forward labels, and merges DS2 with DS4 on `(date, commodity)`. Fusion variables include material quality shock, green value spread, and market concentration risk.

Bridge features include age ratio, thickness loss, strength margin, and traffic stress.

### 3.4 Models

The material property module uses closed-form ridge regression for explainable multi-property estimation. The physics audit is expressed through the same elastic consistency relationship used by PINN-style material models:

```text
L_total = L_data + lambda_elastic * |2G(1+nu) - 3K(1-2nu)| + lambda_bounds * L_bounds
```

Commodity signals are evaluated with four ablation variants:

- A: traditional technical signal only.
- B: traditional plus material trend.
- C: cross-domain material-financial shock only.
- D: full model combining momentum, MQI trend, supply risk, and green value spread.

Infrastructure RUL is a material-aware deterministic survival proxy combining design remaining life, corrosion years, condition, and traffic penalty. Credit conversion follows:

```text
PD_5y = 1 - exp(-5 / RUL)
EL = PD * LGD * EAD
```

The insurance model samples annual event counts from a Poisson distribution and severities from empirical repair costs, then computes expected loss, VaR 99.5%, and TVaR 99.5%.

### 3.5 Inverse Design

The inverse-design module generates valid composition vectors from a Dirichlet distribution, prices them using latest element prices, estimates a weighted strength target, and ranks candidates by property error plus cost-budget violation.

### 3.6 MatRisk Lab

The simulator implements two campaign levels:

- Level 1: Steel Quality Shock.
- Level 2: Climate-Accelerated Corrosion.

Scores follow the 1000-point framework: portfolio return, risk management, material science application, and insurance/ESG.

## 4. Results

Running `python -m matrisk_ai.cli` generates all result artifacts:

- `material_validation_report.csv`
- `material_model_metrics.csv`
- `commodity_ablation.csv`
- `infrastructure_risk_scores.csv`
- `esg_scores.csv`
- `inverse_design_candidates.csv`
- `matrisk_lab_scorecard.csv`
- `executive_summary.json`

The executive summary records the minimum physics pass rate, best commodity ablation variant, bootstrap Sharpe difference, infrastructure expected loss, insurance tail metrics, top green-bond candidate, and campaign score.

## 5. Discussion

The results show an integrated material-financial workflow across all required domains. The main limitation is dataset scale: larger external material and infrastructure datasets would support richer graph modelling, stronger validation, and more robust stress-test calibration.

Further development should add Materials Project/AFLOW/NBI ingestion, grouped chemical-system cross-validation, crystal-graph construction, MLflow experiment tracking, DVC remote storage, SHAP/PDP visual explainability, and formal statistical testing with 10,000 bootstrap resamples.

## 6. Conclusion and Future Work

MatRisk AI demonstrates how material science features can be inserted into commodity trading, infrastructure credit, insurance, ESG, and learning-simulation workflows. The project is organized into clear modules so each modelling component can evolve independently while preserving the dashboard, API, and reporting layer.

Next steps should focus on graph neural network training, physics-informed losses, WGAN-GP inverse design, DeepSurv calibration, expanded stress scenarios, and patent-ready documentation of cross-domain material-financial signal generation.

## References

1. Xie, T. and Grossman, J. C. Crystal Graph Convolutional Neural Networks for an Accurate and Interpretable Prediction of Material Properties. Physical Review Letters, 2018.
2. Chen, C. et al. Graph Networks as a Universal Machine Learning Framework for Molecules and Crystals. Chemistry of Materials, 2019.
3. Schutt, K. T. et al. SchNet: A Continuous-filter Convolutional Neural Network for Modeling Quantum Interactions. NeurIPS, 2017.
4. Choudhary, K. and DeCost, B. Atomistic Line Graph Neural Network for Improved Materials Property Predictions. npj Computational Materials, 2021.
5. Jain, A. et al. Commentary: The Materials Project. A Materials Genome Approach to Accelerating Materials Innovation. APL Materials, 2013.
6. Curtarolo, S. et al. AFLOW: An Automatic Framework for High-throughput Materials Discovery. Computational Materials Science, 2012.
7. Ward, L. et al. Matminer: An Open Source Toolkit for Materials Data Mining. Computational Materials Science, 2018.
8. Raissi, M., Perdikaris, P., and Karniadakis, G. Physics-informed Neural Networks. Journal of Computational Physics, 2019.
9. Paris, P. and Erdogan, F. A Critical Analysis of Crack Propagation Laws. Journal of Basic Engineering, 1963.
10. Cox, D. R. Regression Models and Life-Tables. Journal of the Royal Statistical Society, 1972.
11. Katzman, J. L. et al. DeepSurv: Personalized Treatment Recommender System Using a Cox Proportional Hazards Deep Neural Network. BMC Medical Research Methodology, 2018.
12. Hull, J. Options, Futures, and Other Derivatives. Pearson.
13. McNeil, A., Frey, R., and Embrechts, P. Quantitative Risk Management. Princeton University Press.
14. Jorion, P. Value at Risk. McGraw-Hill.
15. Basel Committee on Banking Supervision. International Convergence of Capital Measurement and Capital Standards.
16. Federal Highway Administration. National Bridge Inventory Coding Guide.
17. Goodfellow, I. et al. Generative Adversarial Nets. NeurIPS, 2014.
18. Gulrajani, I. et al. Improved Training of Wasserstein GANs. NeurIPS, 2017.
19. Lundberg, S. and Lee, S. A Unified Approach to Interpreting Model Predictions. NeurIPS, 2017.
20. Friedman, J. Greedy Function Approximation: A Gradient Boosting Machine. Annals of Statistics, 2001.
21. Ke, G. et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS, 2017.
22. Chen, T. and Guestrin, C. XGBoost: A Scalable Tree Boosting System. KDD, 2016.
