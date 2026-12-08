# Metadata Inventory

This document describes the metadata fields, sources, missingness, and encoding used for nine-class skin-lesion classification.

## 1. Metadata fields

| Model field | MILK10k source column | ISIC2019 source column | Processing |
|---|---|---|---|
| age_years | age_approx | age_approx | Training-side mean imputation, standardization, and missingness indicator |
| sex | sex | sex | Categorical encoding with unknown/missing categories |
| anatomical_region | site | anatom_site_general | Categorical encoding with unknown/missing categories |
| skin_tone_class | skin_tone_class | Not provided | Official 0–5 coding with unknown/missing indicators |

E10 does not use diagnosis, pathological confirmation, thickness, source identity, or MONET concept scores as metadata inputs.

## 2. Missing data

The following counts use the frozen data and official metadata tables.

| Population | Count | Missing age | Missing sex | Missing site | Missing skin tone |
|---|---:|---:|---:|---:|---:|
| MILK development | 3,968 | 12 (0.302%) | 0 | 21 (0.529%) | 0 |
| Fixed holdout | 1,037 | 5 (0.482%) | 0 | 8 (0.771%) | 0 |
| ISIC training pool | 20,279 | 394 (1.943%) | 345 (1.701%) | 2,401 (11.840%) | 20,279 (100%) |

ISIC2019 does not provide the skin-tone field required by this protocol. All entries are marked missing; no skin-tone values are fabricated.

## 3. Encoding and missing-value handling

- Age is imputed using the training-side mean and standardized.
- Categorical fields such as sex and anatomical site use vocabularies fitted on the training side.
- Unknown and missing values have separate encodings or masks; cases are not dropped solely because a field is missing.
- Missing ISIC clinical images use a modality mask; dermoscopic images are not substituted as clinical images.

## 4. CV and refit

Each CV fold fits its metadata encoder using only that fold's training data to prevent validation leakage.

Final refit fits the metadata encoder again on the complete training data.

E08 and E10 are the metadata configurations in this experimental stage. E10 adds metadata to paired-image fusion, ISIC training data, and class-weighted loss.

## 5. Data limitations

The data lack usable official patient IDs, so patient-level separation cannot be claimed. The fixed holdout retains its historical membership.

This document contains field definitions and aggregate missingness statistics only; it does not contain case-level metadata, the encoder's internal vocabularies, or raw predictions.
