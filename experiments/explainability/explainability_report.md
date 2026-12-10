# Explainable Readmission Predictor
## Teammate B — Explainability Analysis

## 1. Experimental Methodology

The explainability analysis was performed using the final
LightGBM classification model supplied by Teammate A.
The model predicts the probability of hospital readmission
within 30 days using 30 input features.

The final classification threshold was 0.1199. It was selected
by maximizing F1 on out-of-fold probability predictions from
five-fold stratified cross-validation of the training data,
using random seed 42. The held-out test set was not used for
threshold selection. The selected threshold was rounded to
four decimal places and stored in `schema.json`. This procedure
was verified in `choose_cutoff()` in `src/train.py` and
confirmed by Teammate A.

The held-out test dataset contained 13,994 observations.
A sample of 30 observations was selected randomly without
replacement using NumPy's default random generator with
seed 42.

Both explanation methods were applied to the same model,
patients, original feature set and positive-class probability
output.

Raw patient inputs were transformed using the fitted
preprocessing pipeline. Predictions from raw pipeline inputs
and encoded model inputs were verified to be identical.

### LIME

LIME was implemented using LimeTabularExplainer in
classification mode. The final configuration used:

- 1,000 encoded training observations as reference data.
- All 30 input features.
- Kernel width of 2.0.
- 5,000 perturbation samples per explanation.
- Continuous feature discretization enabled.
- Random seed 42.
- Positive class 1 as the explanation target.

Categorical feature indices and encoded category mappings
were obtained from the final model artifacts.

Local fidelity was measured using the weighted R-squared
score returned by LIME. This measures the fit of the local
surrogate to the model's predictions, rather than the
classification accuracy of the underlying model.

### SHAP

SHAP was implemented using TreeExplainer with interventional
feature perturbation and probability output.

A background dataset containing 100 encoded training
observations was used.

The SHAP baseline was approximately 0.087238, corresponding
to an average reference prediction of 8.72%.

The reconstructed probability was calculated by adding
the SHAP baseline to the sum of all 30 feature contributions.

### Agreement Metrics

Features were ranked separately for LIME and SHAP using
absolute contribution magnitudes.

Top-three agreement was calculated as the number of shared
top-three features divided by three.

Directional agreement was calculated as the proportion of
comparable shared top-three features having matching signs.

Directional agreement was treated as undefined when no
comparable shared nonzero features existed.

LIME signed error was defined as the local surrogate
prediction minus the actual model probability.

Absolute prediction error was calculated using the absolute
value of this difference.

## 2. LIME Configuration Investigation

Before the final held-out evaluation, six LIME configurations
were investigated using training-derived observations.

The 1,000 encoded training observations were randomly
permuted using seed 42 and divided into a 900-observation
reference dataset and a 100-observation validation pool.

The first 10 validation observations were used for initial
configuration investigation. The next 20 were used for
confirmation. These two groups occupied disjoint source
row positions.

The held-out test dataset was not used to select the
explanation configuration.

This procedure represents training-derived explanation
validation rather than independent model validation.

### Initial Investigation

| Configuration | Features | Kernel | Samples | Discretization | Mean fidelity | MAE |
|---|---:|---:|---:|---|---:|---:|
| Baseline | 10 | Default | 5000 | Yes | 0.493032 | 0.012545 |
| All features | 30 | Default | 5000 | Yes | 0.498864 | 0.010853 |
| Narrow kernel | 30 | 2.0 | 5000 | Yes | 0.500372 | 0.010030 |
| Wide kernel | 30 | 6.0 | 5000 | Yes | 0.498728 | 0.011051 |
| More perturbations | 30 | Default | 10000 | Yes | 0.487290 | 0.011460 |
| No discretization | 30 | Default | 5000 | No | 0.389824 | 0.021414 |

A total of 60 explanations were generated during this stage.
The default kernel width was approximately 4.107919.

### Confirmation Results

| Configuration | Mean fidelity | Median fidelity | MAE |
|---|---:|---:|---:|
| Baseline | 0.496550 | 0.545475 | 0.012388 |
| All features | 0.501572 | 0.550723 | 0.012234 |
| Narrow kernel | 0.503346 | 0.550167 | 0.010787 |

An additional 60 explanations were generated during
confirmation.

The narrow-kernel configuration achieved the highest mean
fidelity and lowest mean absolute error in both stages.

Its confirmation MAE was approximately 12.9% lower than
the baseline MAE. However, the improvement in fidelity
was modest, and the resulting local fit remained imperfect.

The narrow-kernel configuration was therefore selected,
and the full 1,000-observation training reference was
restored for the final held-out evaluation.

## 3. Quantitative Evaluation on 30 Patients

| Metric | Mean | Median |
|---|---:|---:|
| Model probability | 0.082427 | 0.067469 |
| LIME local prediction | 0.087621 | 0.075972 |
| LIME fidelity | 0.479514 | 0.548704 |
| LIME signed error | 0.005194 | 0.005824 |
| LIME absolute error | 0.012142 | 0.010639 |
| SHAP baseline | 0.087238 | 0.087238 |
| SHAP reconstructed probability | 0.082427 | 0.067469 |
| SHAP reconstruction error | 5.623e-09 | 4.379e-09 |
| Top-three agreement | 0.333333 | 0.333333 |
| Directional agreement (n=26) | 1.000000 | 1.000000 |

LIME fidelity ranged from approximately 0.2657 to 0.5738,
with a sample standard deviation of 0.1171.

The mean absolute surrogate prediction error was approximately
1.21 percentage points. The largest observed error was
approximately 5.63 percentage points.

LIME overestimated the model probability for 20 patients
and underestimated it for 10 patients. Its mean signed error
was approximately +0.52 percentage points.

These results indicate that LIME can approximate individual
model probabilities reasonably closely in some cases while
still providing an imperfect representation of surrounding
model behavior.

All 30 SHAP explanations reconstructed the model probability
within the specified tolerance of 1e-6. The maximum observed
reconstruction error was approximately 1.82e-08.

This confirms numerical additivity for the evaluated
explanations. It does not establish clinical correctness
or causal validity.

### Feature Agreement

| Shared top-three features | Patients |
|---|---:|
| Zero | 4 |
| One | 22 |
| Two | 4 |
| Three | 0 |

The mean and median top-three agreement were both 33.33%.

Directional agreement was 100% among the 26 applicable
patients. The remaining four patients had undefined
directional agreement because their top-three feature
sets did not overlap.

All 30 comparable shared-feature occurrences had matching
directions. However, discharge disposition was shared in
all 26 applicable patients.

Consequently, the directional agreement result is strongly
influenced by one frequently shared feature and should not
be interpreted as complete agreement between the methods.

![LIME fidelity distribution](lime_fidelity_distribution.png)

## 4. Global and Local Feature Importance

Global feature importance was obtained from the LightGBM
model using gain-based importance.

Local feature importance was summarized using mean absolute
LIME weights, mean absolute SHAP values and top-three
feature frequencies across the 30 evaluated patients.

| Feature | Global gain (%) | LIME top-three count | SHAP top-three count |
|---|---:|---:|---:|
| Discharge disposition | 22.42 | 26 | 29 |
| Previous inpatient visits | 10.71 | 30 | 2 |
| Previous emergency visits | 1.88 | 24 | 1 |
| Primary diagnosis | 5.96 | 0 | 16 |
| Diabetes medication use | 1.67 | 10 | 5 |
| Insurance payer | 4.17 | 0 | 7 |
| Laboratory procedures | 7.70 | 0 | 7 |

Discharge disposition was the highest-ranked feature by
global gain and mean absolute SHAP contribution.

Previous inpatient visits ranked first by mean absolute
LIME weight and appeared in the LIME top three for all
30 patients.

Previous emergency visits appeared in 24 LIME top-three
rankings but only one SHAP top-three ranking.

The rank correlations across all 30 features were
approximately:

- Global gain versus mean absolute LIME: 0.551.
- Global gain versus mean absolute SHAP: 0.902.
- Mean absolute LIME versus mean absolute SHAP: 0.789.

These comparisons indicate stronger aggregate rank alignment
between global gain and SHAP in this experiment.

However, global gain measures the model's overall use of
features during tree construction, while local explanation
methods describe individual predictions using different
reference interpretations.

Neither global importance nor SHAP should be treated as
ground truth for evaluating LIME explanations.

![Global feature importance](global_feature_importance.png)

![Local feature frequencies](feature_frequency_comparison.png)

## 5. Representative Patient Cases

Three distinct cases were selected from the 30 evaluated
patients using reproducible selection criteria.

Case A maximized top-three agreement, with fidelity used
to break ties.

Case B had the lowest fidelity among remaining patients
with nonzero top-three agreement.

Case C minimized top-three agreement, with the largest
absolute surrogate error used to break ties.

| Metric | Case A | Case B | Case C |
|---|---:|---:|---:|
| Patient index | 11512 | 2553 | 10639 |
| Model probability | 11.974% | 10.389% | 5.596% |
| LIME probability | 14.525% | 10.924% | 11.222% |
| LIME fidelity | 0.573797 | 0.276787 | 0.292869 |
| Absolute error (percentage points) | 2.551 | 0.535 | 5.627 |
| Shared top-three features | 2 | 1 | 0 |
| Directional agreement | 100% | 100% | Undefined |

### Case A: Relatively High Fidelity and Agreement

Patient 11512 had the highest fidelity among patients
with the strongest observed top-three agreement.

LIME and SHAP both identified previous inpatient visits
and discharge disposition among their three leading
features, with matching contribution directions.

The model probability was slightly below the classification
threshold of 11.99%, while the LIME approximation was above
that threshold.

This demonstrates that even a relatively high-fidelity
surrogate can produce a materially different approximation
near a decision boundary.

The actual predicted class was obtained from the model,
not the LIME surrogate.

![Case A LIME](lime_high_fidelity_agreement.png)

![Case A SHAP](shap_high_fidelity_agreement.png)

### Case B: Low Fidelity

Patient 2553 had a local fidelity of approximately 0.2768.

The LIME probability differed from the model probability
by only approximately 0.54 percentage points.

Nevertheless, the low weighted R-squared indicates that
the surrogate poorly represented the model's behavior
across its sampled local neighborhood.

Discharge disposition was the only shared top-three
feature, with a matching positive direction.

This case demonstrates that a close prediction at one
observation does not guarantee a faithful local explanation.

![Case B LIME](lime_low_fidelity.png)

![Case B SHAP](shap_low_fidelity.png)

### Case C: Substantial Disagreement

Patient 10639 had no shared top-three features between
LIME and SHAP.

The LIME approximation exceeded the model probability by
approximately 5.63 percentage points, and local fidelity
was approximately 0.2929.

LIME emphasized previous inpatient visits, diabetes
medication use and previous emergency visits.

SHAP emphasized number of medications, medical specialty
and discharge disposition.

This patient had 50 recorded medications and an 11-day
hospital stay.

Directional agreement was undefined for the top-three
comparison. Additional feature-level inspection also
identified sign differences outside the shared top-three
comparison.

For example, the number of medications had a positive
LIME weight of +0.001414 but a negative SHAP
contribution of -0.016934.

Medication count was the largest absolute SHAP contribution
for this patient but did not appear among the three
leading LIME features.

This illustrates disagreement in both feature ranking
and contribution direction. The contribution magnitudes
should not be interpreted as directly equivalent because
the methods use different reference interpretations.

![Case C LIME](lime_substantial_disagreement.png)

![Case C SHAP](shap_substantial_disagreement.png)

## 6. Investigation of Explanation Disagreement

The training reference distributions revealed substantial
zero concentration in healthcare utilization features.

| Feature | Zero percentage | First quartile | Median | Third quartile |
|---|---:|---:|---:|---:|
| Previous inpatient visits | 87.6% | 0 | 0 | 0 |
| Previous emergency visits | 93.5% | 0 | 0 | 0 |
| Previous outpatient visits | 86.3% | 0 | 0 | 0 |

For these features, quartile-based discretization effectively
collapsed the observations into zero and nonzero intervals.

This can limit the granularity of LIME's local representation
and may contribute to repeated emphasis on utilization
features.

For example, previous inpatient visits appeared in all
30 LIME top-three rankings but only two SHAP top-three
rankings.

Further investigation across all 30 evaluated patients
revealed that the absolute LIME weights for previous
inpatient visits were remarkably similar.

Their mean absolute weight was 0.067461, with a
sample standard deviation of 0.000505 and a range
from 0.066269 to 0.068491. The coefficient
of variation was approximately 0.75%.

The weights were positive for 2 patients
and negative for 28 patients.

Combined with the 87.6% zero concentration and the
effective zero-versus-nonzero discretization, these
observations are consistent with LIME assigning a
nearly fixed contrast to this feature across patients.

This may help explain its repeated top-three appearance
and stability across random seeds, while potentially
limiting patient-specific differentiation.

However, the investigation does not establish that
discretization alone causes this behavior.

The medication count distribution had quartiles of 10,
14 and 19. Consequently, a patient with 50 medications
falls into a broad upper interval that also contains much
smaller medication counts.

This may reduce the ability of a discretized linear
surrogate to represent variation within that interval.

Other plausible contributors include nonlinear tree
interactions, the local linear approximation, independently
sampled perturbations and differences between LIME's local
reference and SHAP's background-based attribution.

These are evidence-supported hypotheses rather than
experimentally isolated causal mechanisms.

No model features were removed solely because the
explanation methods disagreed.

## 7. Random-Seed Stability

LIME was repeated using random seeds 0, 1, 2, 3 and 4
for each representative patient, producing 15 explanations.

| Metric | Case A | Case B | Case C |
|---|---:|---:|---:|
| Mean fidelity | 0.576395 | 0.274481 | 0.296729 |
| Fidelity standard deviation | 0.010602 | 0.009033 | 0.010394 |
| Mean surrogate probability | 0.144895 | 0.114312 | 0.114370 |
| Probability standard deviation | 0.002835 | 0.006603 | 0.005993 |
| Mean absolute error | 0.025155 | 0.010421 | 0.058414 |
| Mean pairwise top-three overlap | 1.000 | 1.000 | 0.733 |
| Mean pairwise top-five overlap | 0.880 | 1.000 | 0.840 |

Pairwise overlap was calculated across all ten unordered
pairs of seeds for each patient.

Cases A and B maintained identical top-three feature
membership across all five seeds.

Case C retained previous inpatient and emergency visits
in all five top-three rankings, while its third-ranked
feature membership varied.

The third top-three member was hospital stay in two runs,
medical specialty in two runs and diabetes medication use
in one run.

Feature-level sign changes were observed for 13, 13 and
12 features in Cases A, B and C respectively. No sign changes
were observed among features appearing in the top-five
rankings for their respective cases.

These results demonstrate that explanation stability and
fidelity are distinct properties. In particular, Case B
showed stable leading features despite consistently low
local fidelity.

Stable repeated rankings should not automatically be
interpreted as reliable or sufficiently patient-specific
explanations.

![Random-seed stability](lime_seed_stability.png)

## 8. Plain-Language Interpretation

A reusable plain-language function was implemented to
describe model predictions, classification thresholds,
important SHAP contributions, LIME approximation errors,
local fidelity and explanation agreement.

The function explicitly warns when the LIME approximation
falls on the opposite side of the classification threshold
from the actual model prediction.

It also explains undefined directional agreement and
communicates limited local fidelity without presenting
fidelity as clinical prediction accuracy.

For example, Patient 11512 had a model probability of
11.97%, below the 11.99% threshold. The LIME approximation
was 14.52%, above the threshold.

The explanation communicates that the actual classification
comes from the model and that the surrogate approximation
should not replace the model prediction.

All three representative plain-language examples were
generated and verified.

The complete examples are available in
[plain_language_examples.md](plain_language_examples.md).

## 9. Limitations

The final model achieved a held-out ROC-AUC of 0.6541,
PR-AUC of 0.1911, precision of 0.1855, recall of 0.3458
and F1 score of 0.2414.

These metrics indicate limited predictive performance.
Faithfully explaining the model does not establish that
its predictions are clinically reliable.

Additional limitations include:

- The evaluation contains only 30 randomly selected
  held-out observations.
- Only three evaluated observations were actual positive
  cases, limiting conclusions about positive-class behavior.
- LIME's local fidelity remained imperfect despite
  configuration investigation.
- Random perturbations may produce unrealistic combinations
  of patient characteristics.
- Continuous discretization can hide within-interval
  differences.
- LIME results depend on the random seed and reference data.
- SHAP contributions depend on the trained model and the
  selected 100-observation background.
- SHAP reconstruction verifies numerical additivity rather
  than clinical validity.
- LIME and SHAP use different reference interpretations.
- Directional agreement applies only to comparable shared
  leading features.
- Stability was investigated for three representative
  patients rather than the entire held-out population.
- The proposed reasons for disagreement were not isolated
  through controlled causal experiments.
- Neither explanation method establishes real-world
  causes of readmission.

The model and its explanations are educational decision
support demonstrations, not clinically validated tools
or medical advice.

## 10. Implementation and Reproducibility

The reusable explanation implementation is provided in
src/explain.py.

The standalone evaluation script is provided in
scripts/evaluate_explanations.py.

The standalone evaluation can be executed from the
repository root using:

    python -m scripts.evaluate_explanations

The production implementation was compared against the
original notebook evaluation for all 30 selected patients.

Patient-level numerical verification passed for all
30 patients.

Feature-level numerical verification passed for all
900 patient-feature combinations.

The standalone evaluation was executed in a separate
Python process and reproduced all nine compared numerical
CSV outputs within an absolute tolerance of 1e-8.

Shared feature membership was compared independently
of ordering.

The standalone script reproduces the main evaluation,
representative cases and random-seed stability analysis.
The notebook additionally documents the configuration
investigation, global importance analysis and visualizations.

The experiment metadata records model provenance,
patient indices, reference split indices, explanation
settings, metric definitions, random seeds and package
versions.

The recorded verification environment was Google Colab.

Following the final plain-language improvements, an independent
standalone execution reproduced all nine numerical CSV outputs
within an absolute tolerance of 1e-8.

All three representative patient explanations matched.
The standalone limitations export was subsequently corrected
and verified through targeted execution of the actual updated
export statement. The complete Markdown document matched the
original document.

The numerical implementation was unchanged by this export fix.
A complete standalone rerun after the export-only correction
was not performed.

Streamlit 1.68.0 was installed successfully without changing
the nine protected experimental dependency versions.

Integration testing identified outstanding compatibility
issues in the shared repository infrastructure:

- The artifact loader expects a legacy metadata.json file
  that is not supplied with the final model artifacts.
- Input validation is incompatible with the final feature
  schema and raises a KeyError for the min field.
- Initial Streamlit rendering is blocked by artifact loading.
- The existing smoke test suite returned two failures and
  three setup errors.

These integration issues require coordination with the
teammate responsible for application deployment. They do
not invalidate the independently reproduced numerical
explainability results.

Final application compatibility, deployment requirements
and integrated smoke test verification remain pending.

## 11. Conclusion

The evaluation demonstrates that LIME and SHAP provide
different but complementary descriptions of the final
readmission model.

SHAP consistently reconstructed the model's probability
output with negligible numerical error.

LIME provided interpretable local approximations, but
its mean fidelity of approximately 0.48 indicates important
limitations in representing the model's local behavior.

The methods shared approximately one of their three
leading features on average, despite matching directions
for comparable shared features.

The representative cases further demonstrate that
surrogate prediction accuracy, local fidelity, feature
agreement and random-seed stability measure different
aspects of explanation quality.

Therefore, the explanations should be presented together
with their quantitative reliability diagnostics and
limitations rather than interpreted as definitive clinical
or causal conclusions.
