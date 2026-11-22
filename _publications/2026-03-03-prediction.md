---
title: "From Data to Action: Benchmarking the Accuracy-Interpretability Trade-off of Machine Learning Algorithms for Crime Analysis"
collection: publications
category: predpol
status: 'Working paper'
date: 2026-03-03
paperurl: 'https://gaspardtissandier.github.io/files/Prediction_paper_final.pdf'
excerpt: 'Are complex machine-learning models worth their loss of interpretability for crime prediction? Benchmarking traditional, machine-learning and interpretable models on the prediction of five crime types in Newark, NJ, we find that interpretable models with only ten components perform nearly as well as the best boosting algorithms. We also document the "top-k trap", a distortion affecting threshold-dependent accuracy metrics.'
citation: 'Tissandier Gaspard and Gimenez-Santana Alejandro (2026). From Data to Action: Benchmarking the Accuracy-Interpretability Trade-off of Machine Learning Algorithms for Crime Analysis'
---

## Abstract

Over the past two decades, crime modeling has shifted from traditional statistical approaches toward increasingly complex machine learning systems, raising a central question: are gains in predictive accuracy sufficient to justify reduced interpretability? This paper benchmarks a range of models for predicting cell-month crime concentration across five crime types in Newark, New Jersey. We compare traditional approaches (moving averages, kernel density estimation), high-performing machine learning models (XGBoost), and explicitly interpretable methods (FasterRisk, SIRUS, Explainable Boosting Machines), using a common set of predictors including lagged crime, socioeconomic indicators, place-based characteristics, and weather variables. Models are evaluated using area-based classification metrics, with particular attention to sparse and highly concentrated outcomes typical of crime data. We find that the trade-off between accuracy and interpretability is limited. Interpretable models restricted to ten components achieve performance levels only marginally below more complex algorithms. For aggravated assault and homicide, the gap in AUC between the best-performing model and the least accurate interpretable alternative is approximately four percentage points. Sensitivity remains high across models, while traditional approaches show larger performance gaps. We also document the “top-k trap” affecting threshold-dependent metrics and argue for joint use of ROC and precision-recall curves. Overall, interpretable models provide competitive predictive performance while offering greater transparency and actionable insights for policy design.
