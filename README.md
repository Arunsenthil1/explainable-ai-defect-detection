
# An Explainable AI-Based Framework for Predictive Software Defect Detection and Code Quality Analysis

## 1. Project Overview

Software engineering teams must prioritize quality-assurance effort and isolate defect-prone code modules before release under compressed continuous delivery schedules. Machine learning (ML) and deep learning (DL) defect predictors outperform rigid static-complexity thresholds, yet most operate as opaque black boxes that output risk probabilities without explaining which code constructs or commit events triggered the warning.

This repository presents an **Explainable Artificial Intelligence (XAI) defect prediction and code quality framework** deployed inside **CodeGuardian AI**. It integrates **35 harmonized multimodal features**—spanning static Abstract Syntax Tree (AST) structure, repository process churn, and developer activity—with calibrated ML/DL classifiers, sub-20 ms **TreeSHAP** attributions, self-attention weights, and actionable **Composite Quality ($Q_{\text{exp}}$)**, **File Risk ($R_{\text{file}}$)**, **Repository Health ($H_{\text{repo}}$)**, and **Technical Debt Cost ($C_{\text{debt}}$)** metrics.

> **Research scope:** Public benchmark corpora (NASA PROMISE JM1/KC1, Eclipse JDT, Apache Commons) and the CodeGuardian industrial dataset are referenced from our IEEE evaluation study and are not redistributed inside this repository. The Python pipeline in `code/` supports running on user-supplied CSV datasets or via a self-contained 35-feature synthetic benchmark mode (`--demo`).

---

## 2. Project Objectives

- Parse multi-language source repositories (`C/C++`, `Java`, `Python`, `TypeScript`, and `Go`) and extract structural AST metrics alongside sliding 90-day Git commit churn and developer entropy indicators.
- Harmonize heterogeneous project schemas into a unified **35-dimensional multimodal feature space** using fold-only median imputation, $1.5\times$ IQR winsorization, `VIF < 10` collinearity pruning, and z-score standardization.
- Benchmark six predictive architectures (**Logistic Regression**, **SVM**, **Random Forest**, **Attention Neural Network**, **LightGBM**, and **XGBoost**) under **10-fold stratified cross-validation**.
- Compare post-hoc and intrinsic XAI attribution methods (**LIME**, **In-Model Attention**, and exact polynomial-time **TreeSHAP**) on explanation faithfulness ($r, \rho$) and per-file latency.
- Synthesize **Composite Quality ($Q_{\text{exp}}$)**, **File Risk ($R_{\text{file}}$)**, **Repository Health ($H_{\text{repo}}$)**, and **Technical Debt ($C_{\text{debt}}$)** formulas and validate real developer triage gains through a controlled within-subjects study ($N = 24$ engineers).

---

## 3. System Workflow

<img width="2559" height="1607" alt="workflow_diagram" src="https://github.com/user-attachments/assets/5531be4b-4cc2-45d2-8287-0abc150386c6" />


<img width="1311" height="1056" alt="architecture_pipeline" src="https://github.com/user-attachments/assets/39480eaf-1059-439a-b2c1-bdde87a14028" />


The framework executes across seven structured stages:

1. **Multi-Language Source & Git Ingestion:** Parses `C/C++`, `Java`, `Python`, `TypeScript`, and `Go` source trees into ASTs and traverses rolling 90-day commit diffs.
2. **35-Feature Multimodal Engineering:** Extracts static complexity ($v(G)$, Halstead, LOC, CK metrics), process churn, and developer activity into canonical vector $z_k$.
3. **Leakage-Free Fold Preprocessing:** Applies training-fold median imputation, $1.5\times$ IQR outlier capping, `VIF < 10` filtering, and z-score scaling.
4. **Six-Model Predictive Classification:** Trains Logistic Regression, RBF SVM, Random Forest, Attention Neural Net, LightGBM, and XGBoost with inverse class-frequency weighting under 10-fold stratified CV.
5. **Dual XAI Attribution Generation:** Computes exact $O(TLD^2)$ TreeSHAP attributions ($14.2\text{ ms}$), LIME surrogates ($412.5\text{ ms}$), and self-attention weights ($1.8\text{ ms}$).
6. **Composite Quality & Debt Scoring:** Evaluates $Q_{\text{exp}}(m)$, bounded $R_{\text{file}} \in [0, 100]$, repository health $H_{\text{repo}}$, and technical debt cost $C_{\text{debt}}$ (`$85.00/hr`).
7. **Interactive Triage & User Study Evaluation:** Surfaces local SHAP waterfall plots and highlighted AST/churn hotspots inside CodeGuardian AI (`N = 24` engineers, `30` triage tasks).

---

## 4. Dataset Description

### Summary of Evaluated Datasets (49,081 Total Modules)

| Dataset | Modules | Features | Defect Rate | Timeframe |
| :--- | :---: | :---: | :---: | :---: |
| **NASA JM1** | 10,885 | 21 | 19.3% | 2000–2005 |
| **NASA KC1** | 2,109 | 21 | 15.4% | 2001–2005 |
| **Eclipse JDT** | 8,432 | 32 | 14.8% | 2001–2007 |
| **Apache Commons** | 12,415 | 28 | 21.2% | 2005–2015 |
| **Industrial (CodeGuardian)** | 15,240 | 35 | 27.6% | 2023–2026 |

### Multimodal Feature Schema Taxonomy

| Feature Dimension | Representative Indicators | Primary Granularity |
| :--- | :--- | :--- |
| **Static AST** | Cyclomatic complexity $v(G)$, Halstead Volume, LOC, CK metrics (`WMC`, `CBO`, `RFC`, `DIT`, `LCOM`) | Method / Class / AST |
| **Process Churn** | Lines added/deleted (relative churn), commit frequency, file age, modification entropy | File / 90-Day Window |
| **Developer Activity** | Distinct authors, contributor ownership ratio, historical bug-fix edits | Module / Repository |

> The raw benchmark datasets are **not stored** in this repository. Public NASA PROMISE, Eclipse JDT, and Apache Commons corpora can be obtained from their respective archives under their governing dataset licenses.

---

## 5. Technologies Used

| Category | Technology |
| :--- | :--- |
| **Programming Language** | Python 3.x |
| **Numerical & Data Processing** | NumPy, Pandas, SciPy |
| **Machine Learning & Boosting** | Scikit-learn, XGBoost, LightGBM, PyTorch / Tabular Attention NN |
| **Explainable AI (XAI)** | TreeSHAP ($O(TLD^2)$), LIME ($K=1000$), In-Model Self-Attention |
| **Static Code Analysis** | Multi-language AST parsers (`C/C++`, `Java`, `Python`, `TypeScript`, `Go`) & Git log mining |
| **Visualization** | Matplotlib |
| **Interactive Triage Platform** | CodeGuardian AI (React 18 / TypeScript frontend, Spring Boot / FastAPI services) |
| **Version Control** | Git and GitHub |

---

## 6. Mathematical Formulation & Risk Indexing

### 6.1 Composite Explainable Quality Metric ($Q_{\text{exp}}$)

Each source module $m$ combines its calibrated defect probability $S(m) \in [0, 1]$ with Shapley values $\phi_i$ and normalized self-attention weights $a_i \in [0, 1]$ ($\alpha + \beta = 1$):

$$Q_{\text{exp}}(m) = \alpha \cdot S(m) + \beta \sum_{i=1}^{n} \omega_i \cdot g(\phi_i, a_i), \qquad g(\phi_i, a_i) = \frac{|\phi_i|}{1 + \exp(-a_i)}$$

### 6.2 File Risk Tiers ($R_{\text{file}}$), Repository Health ($H_{\text{repo}}$) & Debt ($C_{\text{debt}}$)

File risk combines normalized complexity ($w_C = 0.25$), security findings ($w_S = 0.25$), past defects ($w_B = 0.20$), code churn ($w_{ch} = 0.15$), line count ($w_L = 0.10$), and code smells ($w_I = 0.05$) into $R_{\text{file}} \in [0, 100]$:

| Severity Band | Score Range ($R_{\text{file}}$) | Triage & Debt Rate Weight |
| :--- | :---: | :--- |
| **LOW** | $< 25$ | Routine monitoring |
| **MEDIUM** | $25 \le R_{\text{file}} < 50$ | $1.0\times$ base remediation multiplier |
| **HIGH** | $50 \le R_{\text{file}} < 75$ | $2.0\times$ priority sprint remediation |
| **CRITICAL** | $\ge 75$ | $4.0\times$ immediate block / PR gate review |

Repository health aggregates five quality pillars, and technical debt is priced at the `$85.00/hr` engineering standard:

$$H_{\text{repo}} = 0.25 S_{\text{sec}} + 0.25(100 - B_{\text{risk}}) + 0.20 M_{\text{maint}} + 0.15 T_{\text{test}} + 0.15 D_{\text{doc}}$$

$$C_{\text{debt}} = (4.0 N_{\text{crit}} + 2.0 N_{\text{high}} + 1.0 N_{\text{med}} + 0.5 N_{\text{smells}}) \times \$85.00/\text{hr}$$

---

## 7. Evaluation Protocol

- **Cross-Validation:** Stratified **10-fold cross-validation** with fixed random seeds, inverse class-frequency weighting, and strictly fold-isolated imputation, $1.5\times$ IQR capping, `VIF < 10` pruning, and z-score standardization.
- **Faithfulness Verification:** Compared TreeSHAP, LIME ($K = 1000$ perturbations), and In-Model Attention using Pearson $r$, Spearman $\rho$, and per-file latency (`ms`).
- **Controlled User Study ($N = 24$):** Within-subjects experiment across `30` defect-triage exercises comparing conventional static linters (Control) against the CodeGuardian XAI waterfall and AST dashboard (Treatment), with counterbalanced task ordering and two-sided statistical testing ($p < 0.001$).

---

## 8. Experimental Results

### 8.1 Classifier Benchmarking Comparison (10-Fold Stratified CV)

| Model Architecture | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.748 | 0.702 | 0.671 | 0.686 | 0.784 |
| SVM (RBF Kernel) | 0.785 | 0.738 | 0.715 | 0.726 | 0.819 |
| Random Forest (300 trees) | 0.828 | 0.796 | 0.764 | 0.780 | 0.861 |
| Attention Neural Net | 0.841 | 0.805 | **0.822** | 0.813 | 0.879 |
| LightGBM | 0.852 | 0.821 | 0.795 | 0.808 | 0.884 |
| **Proposed XGBoost** | **0.864** | **0.835** | 0.814 | **0.824** | **0.892** |

### 8.2 Cross-Repository XGBoost Generalization

| Dataset | Accuracy | Precision | Recall | F1-Score | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| NASA JM1 | 0.854 | 0.824 | 0.792 | 0.808 | 0.886 |
| NASA KC1 | 0.861 | 0.831 | 0.804 | 0.817 | 0.890 |
| Eclipse JDT | 0.847 | 0.812 | 0.785 | 0.798 | 0.874 |
| Apache Commons | 0.868 | 0.840 | 0.819 | 0.829 | 0.898 |
| **Industrial (CodeGuardian)** | **0.872** | **0.849** | **0.831** | **0.840** | **0.905** |

### 8.3 XAI Faithfulness & Attribution Latency

| Explanation Method | Pearson $r$ | Spearman $\rho$ | Latency (ms/file) |
| :--- | :---: | :---: | :---: |
| LIME ($K = 1000$) | 0.684 | 0.652 | 412.5 |
| In-Model Attention | 0.795 | 0.771 | **1.8** |
| **TreeSHAP (Proposed)** | **0.832** | **0.819** | **14.2** ($29\times$ faster than LIME) |

### 8.4 Controlled Developer User Study ($N = 24$ Engineers, 30 Tasks)

| Evaluation Metric | Control (Linters) | Treatment (CodeGuardian XAI) | Statistical Significance |
| :--- | :---: | :---: | :---: |
| **Triage Decision Accuracy** | 68.2% | **86.7%** (`+18.5%`) | $p < 0.001$ |
| **Diagnostic Time per File** | 184.5 s | **107.0 s** (`-42%`) | $p < 0.001$ |
| **Perceived Clarity (1–5)** | 2.8 | **4.6** | $p < 0.001$ |
| **Model Trust Rating (1–5)** | 2.5 | **4.4** | $p < 0.001$ |
| **Refactoring Success Rate** | 54.1% | **82.3%** (`+28.2%`) | $p < 0.001$ |

### 8.5 State-of-the-Art Comparison on NASA JM1

| Approach | Technique | Accuracy | F1-Score | AUC-ROC |
| :--- | :--- | :---: | :---: | :---: |
| Lessmann et al. [7] | Static + Random Forest | 79.1% | 0.743 | 0.820 |
| Qiao et al. [8] | Opaque Deep Neural Net | 80.3% | 0.759 | 0.830 |
| Rahman & Devanbu [4] | Process + Boosted Trees | 82.5% | 0.775 | 0.850 |
| Attaallah & Sulbi [13] | Composite + LIME | 85.0% | 0.790 | 0.880 |
| **Proposed Framework** | **Multimodal + TreeSHAP** | **86.4%** | **0.824** | **0.892** |

### 8.6 Result Figures

<img width="1393" height="853" alt="model_comparison" src="https://github.com/user-attachments/assets/f31d0200-7ce0-4fa6-b60f-83b81a31598f" />


<img width="2770" height="1090" alt="cross_dataset_and_xai" src="https://github.com/user-attachments/assets/4647863b-bc44-42e9-8267-12c5a96b429b" />


<img width="1363" height="853" alt="shap_waterfall_module_a" src="https://github.com/user-attachments/assets/4c96e539-587b-4332-a20e-df7006e311d1" />


<img width="1385" height="740" alt="user_study_results" src="https://github.com/user-attachments/assets/f35109a9-5e56-4ef6-8ca5-74a116bd40a7" />


---

## 9. Repository Structure

```text
explainable-ai-defect-detection/
│
├── code/
│   └── xai_defect_framework.py
├── Outputs/
│   ├── workflow_diagram.png
│   ├── architecture_pipeline.png
│   ├── model_comparison.png
│   ├── cross_dataset_and_xai.png
│   ├── shap_waterfall_module_a.png
│   └── user_study_results.png
├── .gitignore
├── requirements.txt
└── README.md
```

### Quick Start

```bash
pip install -r requirements.txt
python code/xai_defect_framework.py --demo
# Or evaluate on your own harmonized CSV dataset:
python code/xai_defect_framework.py --csv path/to/harmonized_dataset.csv
```

---

## 10. Limitations & Future Scope

- Organizations with slow monolithic release schedules may require local recalibration of risk thresholds ($R_{\text{file}}$) before enforcing automated CI/CD build gates.
- Expected Calibration Error (ECE) reliability studies and single-modality feature ablations (static-only vs. churn-only vs. developer-only) are slated as immediate empirical extensions.
- Cross-project Just-In-Time (JIT) single-commit attribution stability and multi-sprint longitudinal field deployments require broader enterprise validation.
- Future work integrates Large Language Models (LLMs) with AST verification checks to automatically synthesize compilable refactoring patches for high-risk files.

---

## References

1. B. S. Panigrahi et al., *"Explainable AI frameworks using SHAP and LIME enhance interpretable defect classification in additive manufacturing,"* *Nondestruct. Test. Eval.*, Mar. 2026, doi: 10.1080/10589759.2026.2644404.
2. N. Nagappan, T. Ball, and A. Zeller, *"Mining metrics to predict component failures,"* in *Proc. 28th Int. Conf. Softw. Eng. (ICSE)*, May 2006, pp. 452–461.
3. T. J. McCabe, *"A complexity measure,"* *IEEE Trans. Softw. Eng.*, vol. SE-2, no. 4, pp. 308–320, Dec. 1976.
4. F. Rahman and P. Devanbu, *"How, and why, process metrics are better,"* in *Proc. 35th Int. Conf. Softw. Eng. (ICSE)*, May 2013, pp. 432–441.
5. M. V. Anand, *"Explainable AI for adaptive enterprise cybersecurity with secure cloud-native threat intelligence frameworks,"* *Int. J. Technol. Manag. Humanit.*, vol. 10, no. 4, pp. 346–360, Dec. 2024.
6. S. R. Chidamber and C. F. Kemerer, *"A metrics suite for object oriented design,"* *IEEE Trans. Softw. Eng.*, vol. 20, no. 6, pp. 476–493, Jun. 1994.
7. S. Lessmann, B. Baesens, C. Mues, and S. Pietsch, *"Benchmarking classification models for software defect prediction,"* *IEEE Trans. Softw. Eng.*, vol. 34, no. 4, pp. 485–496, Jul. 2008.
8. L. Qiao, X. Li, Q. Umer, and P. Guo, *"Deep learning based software defect prediction,"* *Neurocomputing*, vol. 385, pp. 100–110, Apr. 2020.
9. B. G. Gecer and A. K. Tarhan, *"Explainable AI framework for software defect prediction,"* *J. Softw. Evol. Process*, vol. 37, no. 4, Apr. 2025, Art. no. e70018.
10. S. M. Lundberg and S.-I. Lee, *"A unified approach to interpreting model predictions,"* in *Proc. NeurIPS*, 2017, pp. 4765–4774.
11. M. T. Ribeiro, S. Singh, and C. Guestrin, *"'Why should I trust you?': Explaining the predictions of any classifier,"* in *Proc. ACM SIGKDD*, 2016, pp. 1135–1144.
12. S. M. Lundberg et al., *"From local explanations to global understanding with explainable AI for trees,"* *Nature Mach. Intell.*, vol. 2, no. 1, pp. 56–67, Jan. 2020.
13. A. Attaallah and K. Al Sulbi, *"Explainable AI-driven metrics for transparent software quality prediction,"* *IEEE Access*, vol. 14, pp. 107875–107895, Jul. 2026.
14. C. Pornprasit and C. K. Tantithamthavorn, *"DeepLineDP: Towards a deep learning approach for line-level defect prediction,"* *IEEE Trans. Softw. Eng.*, vol. 49, no. 1, pp. 84–98, Jan. 2023.
15. M. Shepperd, D. Bowes, and T. Hall, *"Researcher bias: The use of machine learning in software defect prediction,"* *IEEE Trans. Softw. Eng.*, vol. 40, no. 6, pp. 603–616, Jun. 2014.

---

## Authors & Acknowledgment

- **P Sankar**, Dept. of Computer Science and Engineering, Saveetha Engineering College
- **Krishna moorthy J**, Dept. of Information Technology, Saveetha Engineering College
- **Arun S**, Dept. of Artificial Intelligence and Data Science, Saveetha Engineering College
- **Pandeeswaran N**, Dept. of Artificial Intelligence and Data Science, Saveetha Engineering College 
- **Arshath hussain I**,Dept. of Artificial Intelligence and Data Science, Saveetha Engineering College

*Supported by Saveetha Engineering College, Department of Artificial Intelligence and Data Science, Chennai, Tamil Nadu 602105, India.*
