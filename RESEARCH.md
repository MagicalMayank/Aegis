# AEGIS Research Foundation

> **Purpose:** Establish the domain taxonomy, drift theory, academic grounding, and commercial industry patterns guiding every architectural and modeling decision in **AEGIS** before implementation.

---

## 1. Financial Fraud Typology

Financial crime spans distinct attack vectors with fundamentally different entity structures, latency profiles, and label-delay characteristics. AEGIS models each typology explicitly in both synthetic data generation (`src/data/generators.py`) and feature engineering (`src/features/`).

| Typology | Attack Mechanism | Primary Observables & Signals | Label Delay | AEGIS Feature & Model Mapping |
| :--- | :--- | :--- | :--- | :--- |
| **Card-Present (CP) vs. Card-Not-Present (CNP)** | CP involves skimming, cloning, or lost/stolen physical cards at POS/ATM. CNP exploits compromised PAN/CVV/expiry online without physical card verification. | CP: Impossible travel velocity between POS terminals, unusual MCC/ZIP. CNP: AVS/CVV mismatch, headless browser/high-risk IP/VPN, shipping-billing distance, disposable email domains. | 15–45 days (chargeback cycle) | `velocity.py` (`txn_count_*`, geo-speed), `aggregation.py` (`email_domain_fraud_rate`, `ip_fraud_rate`), Tier-2 GBDTs |
| **Account Takeover (ATO)** | Adversary gains access to a legitimate customer account via credential stuffing, phishing, SIM-swap, or session hijacking and drains stored value or saved cards. | Sudden change in device fingerprint, OS/browser, IP subnet, login-to-checkout duration, shipping address mutation, immediate high-ticket purchase after dormancy. | Hours–14 days (customer dispute) | `behavioral.py` (`device_fingerprint_changes`, `hour_of_day_deviation`, `geographic_radius`), Sequence GRU/LSTM |
| **Synthetic Identity Fraud** | Blending real SSNs/national IDs with fabricated names, DOBs, and addresses ("Frankenstein IDs") to cultivate credit history ("bust-out") before maxing out lines. | Multiple identities sharing a small pool of phones, addresses, devices, or email patterns; synchronized repayment followed by sudden simultaneous max-out across merchants. | 60–180 days (bust-out) | `graph.py` (`shared_device_count`, `shared_card_count`, Louvain community detection, triangle count), GNN |
| **Money Mule Networks** | Complicit or unwitting intermediaries receive illicit transfers and rapidly layer/disburse them via P2P, crypto on-ramps, or cash-out merchants to obscure provenance. | High fan-in followed by immediate fan-out ("pass-through" ratio near 1.0), short holding time (`time_since_last_txn`), circular/star topologies, coordinated bursts. | 7–60 days (AML/SAR) | `graph.py` (betweenness centrality, PageRank, community detection), PaySim laundering benchmarks |
| **Merchant Fraud (Friendly & Triangulation)** | **Friendly fraud:** Legitimate cardholder disputes valid digital/delivered purchase ("chargeback fraud"). **Triangulation:** Fraudulent storefront takes real buyer payment, fulfills using a third party's stolen card. | Friendly: Repeat dispute ratio per account, digital goods/delivery confirmation vs. dispute history. Triangulation: Normal buyer shipping address paired with rotating high-risk payment cards/IPs at a shell merchant. | 30–90 days | `aggregation.py` (`merchant_fraud_rate_historical`, `card_fraud_rate_at_merchant`), entity graph links |
| **Application Fraud (Loan / Identity)** | Submitting forged income, employment, or stolen identity attributes at onboarding to obtain credit lines, BNPL accounts, or merchant acquiring privileges. | Burst applications from overlapping device/IP clusters, anomalous income-to-age ratios, copy-paste form cadence, mismatched identity tables. | 30–120 days (first-payment default) | `behavioral.py` (`account_age_days`), `graph.py` (ring centrality), IEEE-CIS identity table features |

---

## 2. Fraud Evolution & Concept Drift Taxonomy

In production banking, the joint distribution $P(X, y) = P(X) P(y \mid X)$ is non-stationary. Static models degrade silently when either feature distributions or fraud mechanics shift.

1. **Gradual Drift:** Fraudsters incrementally probe controls (e.g., card testing with \$1–\$5 authorizations slowly escalating to \$200–\$800 as evasion succeeds).
   - *Failure mode:* Monthly batch metrics mask early decay; threshold calibration drifts downward.
   - *AEGIS strategy:* Rolling 7d/30d PR-AUC, per-feature PSI (`> 0.25` alert), Wasserstein distance, and continuous sliding-window or triggered retraining.
2. **Sudden (Abrupt) Drift:** Immediate regime shift following a major merchant/processor data breach, leaked BIN range, or zero-day checkout exploit.
   - *Failure mode:* Historical training windows dominate batch learners, delaying adaptation by weeks.
   - *AEGIS strategy:* Stream change-point detectors (**ADWIN**, **DDM**, **EDDM**, **Page-Hinkley**, **HDDM**) operating on prediction error/score residuals to trigger emergency retraining within `< 24h`.
3. **Seasonal / Recurring Drift:** Predictable calendar shifts (Black Friday, holiday travel, tax-refund ID theft peaks, payday/month-end spikes).
   - *Failure mode:* Static velocity thresholds flood analysts with false positives during legitimate shopping peaks.
   - *AEGIS strategy:* Cyclical temporal features (`hour_of_day_deviation`, `day_of_week_deviation`), adaptive FPR-anchored thresholding, and seasonal synthetic simulation.
4. **Adversarial Drift:** Active adversaries probe the decision boundary (splitting amounts under review limits, rotating residential proxies, spoofing user agents, poisoning feedback loops).
   - *Failure mode:* Models over-rely on easily manipulated raw thresholds (e.g., exact `amount > $500`).
   - *AEGIS strategy:* Adversarial drift simulation (`simulate_adversarial_drift`), ensemble diversity (supervised GBDT + unsupervised Isolation Forest/Autoencoder), and graph/behavioral invariants harder to spoof.
5. **Covariate Shift ($P(X)$ changes, $P(y \mid X)$ stable):** Macro behavioral changes (e.g., sudden e-commerce surge during lockdowns, launch of a new mobile wallet or BNPL product).
   - *Failure mode:* High PSI triggers unnecessary alarms even when fraud mechanics remain consistent, or out-of-distribution legitimate traffic receives inflated scores.
   - *AEGIS strategy:* Separate feature-space drift monitors (PSI, KS, KL/JSD) from target-conditional performance monitors (PR-AUC, ECE calibration drift) and support importance-weighted/adaptive thresholding.
6. **Prior Probability Shift ($P(y)$ changes, $P(X \mid y)$ stable):** Fraud base rate spikes during economic downturns or drops after upstream 3DS2/MFA rollout.
   - *Failure mode:* Uncalibrated probabilities over/under-predict true risk, breaking expected-cost decision thresholds.
   - *AEGIS strategy:* Post-hoc probability calibration (Platt scaling / isotonic regression) monitored via Expected Calibration Error (`ECE < 0.05`) and Bayesian prior adjustment.

---

## 3. Reference Literature Synthesis

Each foundational research area informs concrete design invariants in AEGIS:

### 3.1 Detecting Concept Drift in Financial Data Streams
- **Core Problem:** Payment streams exhibit extreme class imbalance (`< 1%` fraud), delayed ground-truth labels (chargebacks arrive weeks later), and rapid non-stationarity.
- **Key Findings & Techniques:**
  - Relying solely on accuracy or delayed label-dependent error detectors fails under verification latency; hybrid monitoring must pair **unsupervised feature-distribution drift** (PSI, KS, Wasserstein) on immediate input streams with **delayed-label performance tracking**.
  - Sequential change detectors (ADWIN adaptive windowing, DDM/EDDM error-rate bounds, Page-Hinkley cumulative sum) identify sudden shifts orders of magnitude faster than fixed calendar retraining.
- **AEGIS Implementation:** Dual-layer drift architecture in `src/drift/detectors.py` combining statistical distribution tests (no labels required) with online stream detectors and rolling PR-AUC/ECE checks (as delayed labels arrive).

### 3.2 Adversarial Machine Learning in Fraud Detection
- **Core Problem:** Unlike natural noise, fraudsters actively optimize evasion perturbations (feature manipulation within cost constraints) and exploratory queries against deployed classifiers.
- **Key Findings & Techniques:**
  - Single-paradigm classifiers trained purely on discriminative splits are brittle along sharp decision boundaries (e.g., splitting a \$1,200 purchase into three \$400 transactions).
  - Combining supervised boundary learners with **density/reconstruction anomaly detectors** and **relational graph features** raises the attacker's evasion cost across multiple orthogonal axes.
- **AEGIS Implementation:** Level-0 stacking ensemble (`XGBoost + Isolation Forest + Autoencoder`) in `src/models/ensemble_stack.py` and an explicit adversarial red-team loop in `ConceptDriftSimulator.simulate_adversarial_drift()`.

### 3.3 Federated Learning for Financial Crime Prevention
- **Core Problem:** Money-laundering and cross-bank mule networks span multiple institutions that cannot pool raw PII/transaction logs due to GDPR, PCI-DSS, and banking secrecy laws.
- **Key Findings & Techniques:**
  - Cross-silo federated optimization (e.g., FedAvg / secure aggregation over shared entity risk embeddings or gradient updates) improves rare-pattern recall across institutions without centralizing raw customer records.
  - Strict feature-schema standardization and privacy-preserving entity hashing are prerequisites for multi-institution risk scoring.
- **AEGIS Implementation:** Privacy-conscious entity abstraction in `FeatureStore` (hashed entity keys, no raw PAN/PII stored in feature vectors) and modular trainer interfaces (`src/pipeline/train.py`) designed cleanly around separated data loaders and weight serialization.

### 3.4 Explainable AI for Regulatory Compliance in Banking
- **Core Problem:** Under GDPR Article 22 ("right to explanation"), US ECOA/FCRA adverse-action notice requirements, and internal model risk management (SR 11-7), black-box declines cannot be defended to regulators, customers, or fraud analysts.
- **Key Findings & Techniques:**
  - Post-hoc additive feature attributions (**TreeSHAP**) satisfy local accuracy and consistency properties while remaining fast enough for analyst triage.
  - Analysts and end-users require **human-readable causal summaries** and **actionable counterfactual recourse** (DiCE) rather than raw log-odds vectors.
- **AEGIS Implementation:** Dedicated `src/explain/` pipeline producing (1) exact TreeSHAP local force/waterfall vectors, (2) templated natural-language rationales referencing historical fraud precedents, and (3) genetic DiCE counterfactuals for the What-If Simulator.

---

## 4. Industry Practice Benchmarking (Extracted Techniques)

We distill 3–5 concrete engineering techniques from each leading commercial fraud platform:

### 4.1 Stripe Radar
- **Techniques Extracted:**
  1. **Hybrid ML + Rule Engine:** ML risk score (`0–99`) feeds deterministic business rules (`block if score > threshold AND ...`) for transparent policy control. → *AEGIS Settings cost-optimized cutoff + risk tier rules.*
  2. **Sub-second Real-Time Velocity Features:** Stateful counters across cards, emails, and devices updated inline on every authorization. → *AEGIS Redis-backed `FeatureStore` with sliding TTL windows.*
  3. **Network-Wide Shared Risk Signals:** Leveraging merchant/card overlap across the broader ecosystem rather than single-merchant history. → *AEGIS `aggregation.py` smoothed cross-entity fraud rates.*
  4. **Adaptive Business Thresholding:** Allowing merchants to tune false-positive vs. chargeback trade-offs dynamically. → *AEGIS configurable FP/FN cost matrix & threshold sweep.*

### 4.2 PayPal Risk & Graph Intelligence
- **Techniques Extracted:**
  1. **Heterogeneous Entity Graph Traversal:** Connecting accounts, cards, bank instruments, devices, and IPs to surface hidden rings. → *AEGIS `graph.py` (`user ↔ merchant ↔ device ↔ card`).*
  2. **Graph Centrality & Community Detection:** Identifying dense fraud rings and mule bridges via Louvain communities, PageRank, and triangle counts. → *AEGIS Fraud Ring Analyzer + graph features.*
  3. **Multi-Stage Cascaded Scoring:** Fast screening models for low-risk flow paired with deep relational/sequence scoring for escalated transactions. → *AEGIS Tier-2 fast GBDT + Tier-3/4 anomaly & graph stack.*

### 4.3 Featurespace (ARIC Risk Hub)
- **Techniques Extracted:**
  1. **Adaptive Behavioral Profiling:** Modeling each individual user's baseline habits (spend distribution, time-of-day, merchant diversity) rather than global population averages alone. → *AEGIS `amount_zscore_vs_user_history`, `hour_of_day_deviation`.*
  2. **Unsupervised Anomaly Scoring Alongside Supervised Models:** Detecting novel, previously unseen fraud patterns (zero-day attacks) via behavioral deviation. → *AEGIS Tier-3 Isolation Forest & Autoencoder inside the stacking ensemble.*
  3. **Real-Time Self-Learning Profiles:** Incrementally updating user behavioral state after every observed event. → *AEGIS `FeatureStore.compute_and_store()` + River online learner comparison.*

### 4.4 Feedzai (RiskOps & Drift Management)
- **Techniques Extracted:**
  1. **Continuous Drift Monitoring:** Tracking feature distribution stability (PSI/KS) and score calibration continuously in production. → *AEGIS `src/drift/detectors.py` + Model Monitor.*
  2. **Automated Champion/Challenger & Retraining Pipelines:** Running shadow challengers alongside the live champion and automating retraining triggers when drift breaches SLAs. → *AEGIS Celery retraining tasks + Model Monitor A/B panel.*
  3. **Explainable Alert Triage ("Whitebox" Narratives):** Translating model attributions into concise natural-language reason codes to cut analyst review time. → *AEGIS `natural_language.py` top-3 SHAP narratives.*
  4. **Cost-Sensitive Evaluation:** Measuring value in prevented fraud dollars minus operational review and false-decline friction. → *AEGIS net savings metric (`TP×$500 − FP×$15 − FN×$500`).*

### 4.5 Sift (Digital Trust & Safety)
- **Techniques Extracted:**
  1. **Entity Resolution & Device Fingerprinting:** Linking seemingly unrelated accounts via shared device signatures, IPs, and email domains. → *AEGIS `shared_device_count`, `shared_card_count`, `device_fingerprint_changes`.*
  2. **Full-Journey Behavioral Signals:** Capturing velocity and sequence anomalies across account age, payment swaps, and transaction cadence. → *AEGIS `account_age_days`, `payment_method_changes`, `time_since_last_txn`.*
  3. **Interactive Analyst Workflow & Feedback Loop:** Fast queue triage (Approve / Reject / Investigate), batch actions, and feeding analyst labels back into training. → *AEGIS Command Center & Transaction Explorer triage workflow.*

---

## 5. Summary of Design Invariants Derived from Research

1. **Never use random train/test splits:** Always enforce chronological splitting (`train → val → test`) and strictly causal feature computation.
2. **Never optimize or report accuracy:** Optimize PR-AUC, Precision@1% FPR, ECE calibration, and dollar-denominated expected cost.
3. **Assume drift is continuous:** Pair label-free distribution monitors (PSI/KS/Wasserstein) with stream detectors (ADWIN/DDM/Page-Hinkley) and automated adaptation.
4. **Defense in depth:** Combine supervised tree ensembles, unsupervised anomaly detectors, and relational graph signals so adversaries cannot evade a single boundary.
5. **Explainability is a first-class API contract:** Every prediction must be backed by TreeSHAP attributions, plain-English analyst reasoning, and counterfactual recourse.
