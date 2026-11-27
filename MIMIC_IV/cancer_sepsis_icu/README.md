## Build the cancer-sepsis dataset

Run the complete pipeline:

python MIMIC_IV/cancer_sepsis_icu/run_cancer_sepsis_pipeline.py

This performs:

1. Build Sepsis-3 definitions
2. Build the cancer-sepsis ICU cohort
3. Extract first-24-hour longitudinal laboratory events
4. Create the 5 subject-level CV folds

The pipeline generates the cohort, laboratory-feature, and fold files required by the common
training framework.

No additional manual preprocessing is required before running the ML or time-series models.
Model-specific preprocessing is handled automatically by the existing training pipeline.
