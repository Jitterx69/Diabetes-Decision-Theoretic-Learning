| architecture   | params                                                       |   average_precision |
|:---------------|:-------------------------------------------------------------|--------------------:|
| xgb            | {'learning_rate': 0.03, 'max_depth': 3, 'n_estimators': 150} |            0.401611 |
| xgb            | {'learning_rate': 0.03, 'max_depth': 3, 'n_estimators': 300} |            0.402373 |
| xgb            | {'learning_rate': 0.03, 'max_depth': 5, 'n_estimators': 150} |            0.402256 |
| xgb            | {'learning_rate': 0.03, 'max_depth': 5, 'n_estimators': 300} |            0.402539 |
| xgb            | {'learning_rate': 0.05, 'max_depth': 3, 'n_estimators': 150} |            0.401859 |
| xgb            | {'learning_rate': 0.05, 'max_depth': 3, 'n_estimators': 300} |            0.402762 |
| xgb            | {'learning_rate': 0.05, 'max_depth': 5, 'n_estimators': 150} |            0.402596 |
| xgb            | {'learning_rate': 0.05, 'max_depth': 5, 'n_estimators': 300} |            0.402072 |
| lr             | {'C': 0.25}                                                  |            0.375291 |
| lr             | {'C': 1}                                                     |            0.375291 |
| lr             | {'C': 4}                                                     |            0.375291 |
| lgb            | {'learning_rate': 0.03, 'num_leaves': 15}                    |            0.402987 |
| lgb            | {'learning_rate': 0.03, 'num_leaves': 31}                    |            0.402517 |
| lgb            | {'learning_rate': 0.05, 'num_leaves': 15}                    |            0.40237  |
| lgb            | {'learning_rate': 0.05, 'num_leaves': 31}                    |            0.401377 |
