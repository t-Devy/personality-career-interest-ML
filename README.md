# Predicting Career Interest Through Personality


**Dataset:** Holland Code (RIASEC) Test Responses  
**Source:** Kaggle  
**Link:** https://www.kaggle.com/datasets/lucasgreenwell/holland-code-riasec-test-responses?resource=download  

_Dataset Accessed: August 13, 2026_  
_Project Completed: August 16, 2026_


## Summary: 
This project was carried out as an effort to show my continued 
interest in machine learning. The procedure involved cleaning 
a messy dataset, making methodological decisions about how to 
handle messy/missing data, and transforming data into
features and targets that models can learn from.

## Takeaways:

1. Regarding **Accuracy** and the **F1 Macro** scores. 
   2. Accuracy: When applying class weights the model is forced
   to make attempts to predict minority class labels, meaning,
   it can't just guess "social" career interest because it is
   the most prevalent label. Without class weighting the model
   could easily achieve at least 36% accuracy since
   this is the social label's prevalence. This results 
   in a low (~28%) prediction accuracy.
   3. F1 Macro: This score is more representative of how well the 
   model is doing with predictions across all 6 six classes. Considering
   a randomly guessing model would be near (1/6 or, 0.10-0.17). With 
   an F1 Macro of 0.24, it shows the model is learning a predictable
   relationship, but availability of `support` is impacting its
   ability to learn, alongside the inherently modest relationship
   between personality and career interest.
   4. Increasing accuracy and F1 scores would depend on using a 
   personality inventory with more items to support minority classes.
2. The strongest predictor for two models LR and GB was 
openness predicting artistic career interests (`coef`: 0.51, `importance`: 0.32), which is aligned
with vocational psychology literature. A learning point for 
Random Forest models regarding feature importance
is its tendency to handle features with 
more variance (emotional stability in this case), with higher priority
in making predictions.


# RESULTS

=============

### Dataset Shape: (84760, 93)

**Logistic Regression Model Accuracy: 27.59%**


| Class / Metric | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| **artistic** | 0.31 | 0.43 | 0.36 | 3,085 |
| **conventional** | 0.17 | 0.33 | 0.23 | 1,534 |
| **enterprising** | 0.11 | 0.22 | 0.14 | 1,056 |
| **investigative** | 0.36 | 0.13 | 0.20 | 4,421 |
| **realistic** | 0.09 | 0.27 | 0.13 | 742 |
| **social** | 0.49 | 0.30 | 0.37 | 6,114 |
|  |  |  |  |  |
| **accuracy** |  |  | 0.28 | 16,952 |
| **macro avg** | 0.26 | 0.28 | 0.24 | 16,952 |
| **weighted avg** | 0.36 | 0.28 | 0.29 | 16,952 |

`coef_df`:

| Class | Extraversion Score | Agreeableness Score | Conscientiousness Score | Emot. Stability Score | Openness Score |
| --- | --- | --- | --- | --- |----------------|
| **artistic** | -0.046228 | 0.101636 | -0.296469 | -0.184062 | 0.514862       |
| **conventional** | -0.129577 | -0.025240 | 0.298863 | -0.008575 | -0.353854      |
| **enterprising** | 0.304252 | -0.098841 | 0.024990 | 0.012514 | -0.117411      |
| **investigative** | -0.240077 | -0.044959 | -0.102768 | -0.003841 | 0.174890       |
| **realistic** | -0.122293 | -0.282164 | -0.081104 | 0.281993 | -0.150608      |
| **social** | 0.233923 | 0.349569 | 0.156488  | -0.098029 | -0.067879      |                                  
--------------------------------
**RF_CLF Accuracy: 25.67%**

`rf_classification_report`

| Class / Metric | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| **artistic** | 0.25 | 0.28 | 0.27 | 3,085 |
| **conventional** | 0.12 | 0.19 | 0.15 | 1,534 |
| **enterprising** | 0.08 | 0.13 | 0.10 | 1,056 |
| **investigative** | 0.30 | 0.25 | 0.27 | 4,421 |
| **realistic** | 0.07 | 0.12 | 0.09 | 742 |
| **social** | 0.43 | 0.30 | 0.36 | 6,114 |
|  |  |  |  |  |
| **accuracy** |  |  | 0.26 | 16,952 |
| **macro avg** | 0.21 | 0.21 | 0.20 | 16,952 |
| **weighted avg** | 0.30 | 0.26 | 0.27 | 16,952 |

`rf_import_df`:

| Feature | Importance |
| --- | --- |
| **emot_stability_score** | 0.272591 |
| **extraversion_score** | 0.211952 |
| **agreeableness_score** | 0.193478 |
| **conscientiousness_score** | 0.179725 |
| **openness_score** | 0.142255 |
-------------------------------
**GB_CLF Accuracy: 27.89%**

`gb_classification_report`

| Class / Metric | Precision | Recall | F1-Score | Support |
| --- | --- | --- | --- | --- |
| **artistic** | 0.31 | 0.44 | 0.36 | 3,085 |
| **conventional** | 0.17 | 0.29 | 0.22 | 1,534 |
| **enterprising** | 0.10 | 0.21 | 0.13 | 1,056 |
| **investigative** | 0.39 | 0.12 | 0.18 | 4,421 |
| **realistic** | 0.09 | 0.28 | 0.13 | 742 |
| **social** | 0.50 | 0.32 | 0.39 | 6,114 |
|  |  |  |  |  |
| **accuracy** |  |  | 0.28 | 16,952 |
| **macro avg** | 0.26 | 0.28 | 0.24 | 16,952 |
| **weighted avg** | 0.36 | 0.28 | 0.29 | 16,952 |

`gb_import_df`:

| Feature | Importance |
| --- | --- |
| **openness_score** | 0.318762 |
| **conscientiousness_score** | 0.199866 |
| **extraversion_score** | 0.192344 |
| **agreeableness_score** | 0.191810 |
| **emot_stability_score** | 0.097218 |

============================================

# Reflections

This project pushed my data preparation skills, and my 
exhaustion brought me the understanding that 80% of 
AI Engineering is data preparation, then training and evaluating
(the fun parts), are actually the remaining percent. Instead
of explaining in detail every aspect of the preparation, 
interested parties should examine the `machine-learning-101.py`
file. The procedure is chronological within the file. 

I am reinvigorated to push into further familiarity
with neural nets, and more manual training loop construction.
Additionally, I am excited to begin experimentation with
Hugging Face models and building evaluation harnesses. 

The learning curve of this "profession" can often seem
very steep, but I am determined to keep my head down and 
enjoy each step towards an understanding of the leading 
edge of human technology. 