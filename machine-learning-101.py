import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_sample_weight


file_path = 'C:\\Pycharm-Projects\\ML-practice-riasec\\data\\riasec-data.csv'

# with open(file_path, 'r', encoding='utf-8') as f:
#     print('Header: ', repr(f.readline()))
#     print('First Line: ', repr(f.readline()))


full_dataset = pd.read_csv(file_path, sep='\t', usecols=range(93))

pd.set_option("display.max_columns", None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 1000)


"""INSPECT FULL DATASET"""
# print(full_dataset.columns)
# print(full_dataset.info())

"""INSPECT UNIQUE AGES"""
# unique_ages = (sorted(full_dataset['age'].unique().tolist()))
# for i in range(0, len(unique_ages), 5):
#     print(*unique_ages[i:i+5])

"""CLEAN FULL DATASET AGES"""
age_cleaned = full_dataset[(full_dataset['age'] < 90) & (full_dataset['age'] >= 18)]
# cleaned_ages = (sorted(age_cleaned['age'].unique().tolist()))
# for i in range(0, len(age_cleaned), 5):
#     print(*cleaned_ages[i:i+5])
# print(age_cleaned.shape)

"""CHECK VOCAB FAKES"""
# print(age_cleaned.columns)
examine_vcl = age_cleaned[age_cleaned[['VCL6', 'VCL9', 'VCL12']].eq(1).any(axis=1)]
# print(examine_vcl.shape)

"""DROP VOCAB FAKES"""
age_vocab_clean = age_cleaned.drop(examine_vcl.index)
# print(age_vocab_clean.shape)

"""FIND EMPTY TIPI ROWS"""
TIPI_cols = ['TIPI1', 'TIPI2', 'TIPI3', 'TIPI4', 'TIPI5',
             'TIPI6','TIPI7', 'TIPI8', 'TIPI9', 'TIPI10']
empty_TIPI_mask = (age_vocab_clean[TIPI_cols] == 0).any(axis=1)
# print(age_vocab_clean[empty_TIPI_mask].shape)

"""DROP EMPTY TIPI ROWS: Count: 1111"""
tipi_dropped = age_vocab_clean.drop(age_vocab_clean[empty_TIPI_mask].index)

"""COPY CLEAN DATASET - COUNT: 84760"""
clean_df = tipi_dropped.copy()
print(clean_df.shape)

"""CHECK NULLS"""
# print(clean_df.isna().sum())

# Dropping all rows with any fake-word check — costs <1% of 85K+ rows, so strict is free
# Nulls confined to country/major (irrelevant to RIASEC features) — rows kept
# Age 18–90: plausible working-or-retired adults; excludes data-entry errors


"""SLICE RIASEC ONLY"""
riasec = clean_df.loc[:, 'R1':'C8'].copy()
# print(riasec.head())
# print(riasec.shape)

#---------------------------------------------

"""HIGHEST RIASEC CALC"""
r_group = riasec.loc[:, 'R1':'R8']
i_group = riasec.loc[:, 'I1':'I8']
a_group = riasec.loc[:, 'A1':'A8']
s_group = riasec.loc[:, 'S1':'S8']
e_group = riasec.loc[:, 'E1':'E8']
c_group = riasec.loc[:, 'C1':'C8']

totals = pd.DataFrame({
    'realistic': r_group.sum(axis=1),
    'investigative': i_group.sum(axis=1),
    'artistic': a_group.sum(axis=1),
    'social': s_group.sum(axis=1),
    'enterprising': e_group.sum(axis=1),
    'conventional': c_group.sum(axis=1),
})

clean_df['top_interest'] = totals.idxmax(axis=1)
clean_df['top_score'] = totals.max(axis=1)

# print(clean_df.head())

#------------------------------------------------

"""CHECK VALUE BALANCE"""
# print(clean_df['top_interest'].value_counts())


"""TOP INTEREST VALUE COUNT WITH ALL ROWS

(84760, 93)
top_interest
social           30569
investigative    22108
artistic         15423
conventional      7669
enterprising      5279
realistic         3712

"""

"""REVERSING TIPI SCORES

Items 1 & 6 [6 reversed] - Extraversion
Items 2 & 7 [2 reversed] - Agreeableness
Items 3 & 8 [8 reversed] - Conscientiousness
Items 4 & 9 [4 reversed] - Emotional Stability
Items 5 & 10 [10 reversed] - Openness to Experience 

"""

cleaned_reversed_df = clean_df.copy()

cleaned_reversed_df['TIPI6_rev'] = 8 - cleaned_reversed_df['TIPI6']
cleaned_reversed_df['TIPI2_rev'] = 8 - cleaned_reversed_df['TIPI2']
cleaned_reversed_df['TIPI8_rev'] = 8 - cleaned_reversed_df['TIPI8']
cleaned_reversed_df['TIPI4_rev'] = 8 - cleaned_reversed_df['TIPI4']
cleaned_reversed_df['TIPI10_rev'] = 8 - cleaned_reversed_df['TIPI10']

traits_prepped = cleaned_reversed_df.copy()

traits_prepped['extraversion_score'] = (traits_prepped['TIPI1'] + traits_prepped['TIPI6_rev']) / 2
traits_prepped['agreeableness_score'] = (traits_prepped['TIPI2_rev'] + traits_prepped['TIPI7']) / 2
traits_prepped['conscientiousness_score'] = (traits_prepped['TIPI3'] + traits_prepped['TIPI8_rev']) / 2
traits_prepped['emot_stability_score'] = (traits_prepped['TIPI4_rev'] + traits_prepped['TIPI9']) / 2
traits_prepped['openness_score'] = (traits_prepped['TIPI5'] + traits_prepped['TIPI10_rev']) / 2

# print(traits_prepped.head())

"""RANGE CHECK"""
cols_to_check = ['extraversion_score', 'agreeableness_score', 'conscientiousness_score','emot_stability_score', 'openness_score']
mask = ((traits_prepped[cols_to_check] < 1) | (traits_prepped[cols_to_check] > 7)).any(axis=1)

# if traits_prepped[mask].empty:
#     print('None')
# else:
#     print(traits_prepped[mask])

# print(traits_prepped.head())

"""CREATE FEATURES AND TARGET"""
X = traits_prepped[['extraversion_score', 'agreeableness_score', 'conscientiousness_score',
                   'emot_stability_score', 'openness_score']]

y = traits_prepped['top_interest']

"""DATA SPLIT"""

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


"""BUILD MODEL"""
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(class_weight='balanced'))
])


"""FIT MODEL"""
pipeline.fit(X_train, y_train)

"""PREDICTIONS"""
predictions = pipeline.predict(X_test)

"""CHECK ACCURACY"""
final_acc = accuracy_score(y_test, predictions)
print(f'LinearRegression Model Accuracy: {final_acc:.2%}')
print(classification_report(y_test, predictions))

"""
FIRST RUN:

(84760, 93)
Model Accuracy: 40.66%

        precision    recall  f1-score   support

     artistic       0.39      0.15      0.22      3085
 conventional       0.37      0.02      0.04      1534
 enterprising       0.00      0.00      0.00      1056
investigative       0.36      0.36      0.36      4421
    realistic       0.00      0.00      0.00       742
       social       0.43      0.79      0.55      6114

     accuracy                           0.41     16952
    macro avg       0.26      0.22      0.20     16952
 weighted avg       0.35      0.41      0.34     16952
 
 Warning: 0/0 warning. Meaning, some labels did not get any predictions. This could 
 be caused by the model lazily learning that it can get correct
 predictions by labeling with most prevalent label e.g. (social)
 
 Fix: run with class_weight='balanced' in the logistic regression params
 
 SECOND RUN:
 
(84760, 93)
Model Accuracy: 27.59%
               precision    recall  f1-score   support

     artistic       0.31      0.43      0.36      3085
 conventional       0.17      0.33      0.23      1534
 enterprising       0.11      0.22      0.14      1056
investigative       0.36      0.13      0.20      4421
    realistic       0.09      0.27      0.13       742
       social       0.49      0.30      0.37      6114

     accuracy                           0.28     16952
    macro avg       0.26      0.28      0.24     16952
 weighted avg       0.36      0.28      0.29     16952

"""

"""CHECK COEFFICIENTS"""
feature_names = X_train.columns

coef_df = pd.DataFrame(pipeline.named_steps['model'].coef_, columns=feature_names, index=pipeline.named_steps['model'].classes_)
print(coef_df)

print('--------------------------------')

"""

               extraversion_score  agreeableness_score  conscientiousness_score  emot_stability_score  openness_score
artistic                -0.046228             0.101636                -0.296469             -0.184062        0.514862
conventional            -0.129577            -0.025240                 0.298863             -0.008575       -0.353854
enterprising             0.304252            -0.098841                 0.024990              0.012514       -0.117411
investigative           -0.240077            -0.044959                -0.102768             -0.003841        0.174890
realistic               -0.122293            -0.282164                -0.081104              0.281993       -0.150608
social                   0.233923             0.349569                 0.156488             -0.098029       -0.067879



"""

"""RUNNING ALTERNATIVE MODELS"""

"""RANDOM FOREST CLASSIFIER"""

rf_clf = Pipeline([
    ('scaler', StandardScaler()),
    ('rf_model', RandomForestClassifier(class_weight='balanced'))
])

rf_clf.fit(X_train, y_train)
rf_predictions = rf_clf.predict(X_test)

rf_acc = accuracy_score(y_test, rf_predictions)
print(f'RF_CLF Accuracy: {rf_acc:.2%}')
print(classification_report(y_test, rf_predictions))

rf_import_df = pd.DataFrame({
    'Feature': rf_clf.named_steps['scaler'].get_feature_names_out(),
    'Importance': rf_clf.named_steps['rf_model'].feature_importances_

}).sort_values(by='Importance', ascending=False)

print(rf_import_df)


print('-------------------------------')

"""GRADIENT BOOST CLASSIFIER"""

manual_weights = compute_sample_weight(class_weight='balanced', y=y_train)

gb_clf = Pipeline([
    ('scaler', StandardScaler()),
    ('gb_model', GradientBoostingClassifier(n_estimators=100, random_state=42))
])

gb_clf.fit(X_train, y_train, gb_model__sample_weight=manual_weights)
gb_predictions = gb_clf.predict(X_test)

gb_acc = accuracy_score(y_test, gb_predictions)
print(f'GB_CLF Accuracy: {gb_acc:.2%}')
print(classification_report(y_test, gb_predictions))

gb_import_df = pd.DataFrame({
    'Feature': gb_clf.named_steps['scaler'].get_feature_names_out(),
    'Importance': gb_clf.named_steps['gb_model'].feature_importances_
    }).sort_values(by='Importance', ascending=False)

print(gb_import_df)

"""
FINAL MODEL OUTPUTS - COMPARISON 

(84760, 93)

Model Accuracy: 27.59%
               precision    recall  f1-score   support

     artistic       0.31      0.43      0.36      3085
 conventional       0.17      0.33      0.23      1534
 enterprising       0.11      0.22      0.14      1056
investigative       0.36      0.13      0.20      4421
    realistic       0.09      0.27      0.13       742
       social       0.49      0.30      0.37      6114

     accuracy                           0.28     16952
    macro avg       0.26      0.28      0.24     16952
 weighted avg       0.36      0.28      0.29     16952

               extraversion_score  agreeableness_score  conscientiousness_score  emot_stability_score  openness_score
artistic                -0.046228             0.101636                -0.296469             -0.184062        0.514862
conventional            -0.129577            -0.025240                 0.298863             -0.008575       -0.353854
enterprising             0.304252            -0.098841                 0.024990              0.012514       -0.117411
investigative           -0.240077            -0.044959                -0.102768             -0.003841        0.174890
realistic               -0.122293            -0.282164                -0.081104              0.281993       -0.150608
social                   0.233923             0.349569                 0.156488             -0.098029       -0.067879
--------------------------------
RF_CLF Accuracy: 25.67%
               precision    recall  f1-score   support

     artistic       0.25      0.28      0.27      3085
 conventional       0.12      0.19      0.15      1534
 enterprising       0.08      0.13      0.10      1056
investigative       0.30      0.25      0.27      4421
    realistic       0.07      0.12      0.09       742
       social       0.43      0.30      0.36      6114

     accuracy                           0.26     16952
    macro avg       0.21      0.21      0.20     16952
 weighted avg       0.30      0.26      0.27     16952

                   Feature  Importance
3     emot_stability_score    0.272591
0       extraversion_score    0.211952
1      agreeableness_score    0.193478
2  conscientiousness_score    0.179725
4           openness_score    0.142255
-------------------------------
GB_CLF Accuracy: 27.89%
               precision    recall  f1-score   support

     artistic       0.31      0.44      0.36      3085
 conventional       0.17      0.29      0.22      1534
 enterprising       0.10      0.21      0.13      1056
investigative       0.39      0.12      0.18      4421
    realistic       0.09      0.28      0.13       742
       social       0.50      0.32      0.39      6114

     accuracy                           0.28     16952
    macro avg       0.26      0.28      0.24     16952
 weighted avg       0.36      0.28      0.29     16952

                   Feature  Importance
4           openness_score    0.318762
2  conscientiousness_score    0.199866
0       extraversion_score    0.192344
1      agreeableness_score    0.191810
3     emot_stability_score    0.097218


"""

