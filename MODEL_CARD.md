# Model Card: Customer Churn Prediction

## 1. What the model does

The model predicts which Malligai Fibernet customers are likely to discontinue their broadband service, helping the customer support team identify and assist at-risk customers. It is intended to support retention outreach; people should review the predictions and decide what action, if any, is appropriate.

## 2. Data

The model uses 600 cleaned customer records containing information about subscription plans, monthly fees, internet speed, outages, support calls, payment history and customer tenure. The original data had 621 rows; 158 of the cleaned customers (26.3%) had churned, and 31 average-speed values were missing. Evaluation used 450 training rows and 150 test rows, including 40 churners. Normal prediction features exclude customer identifiers, area, area type and `final_bill_raised`. The latter may only be known after cancellation.

## 3. Results (a table)

The held-out test results were:

| Model | Accuracy | Precision | Recall | F1 | Confusion matrix (TN, FP, FN, TP) |
|---|---:|---:|---:|---:|---|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 | (110, 0, 40, 0) |
| Logistic regression | 0.800 | 0.750 | 0.375 | 0.500 | (105, 5, 25, 15) |
| Balanced logistic regression | 0.680 | 0.429 | 0.600 | 0.500 | (78, 32, 16, 24) |
| Decision tree | 0.747 | 0.571 | 0.200 | 0.296 | (104, 6, 32, 8) |

Balanced logistic regression's training-only five-fold F1 was 0.527 ± 0.055. I would recommend balanced logistic regression because it identifies 60% of customers who churn and reduces missed churners from 25 to 16, despite having lower accuracy. Although it requires more customer support calls, the estimated cost is lower because losing a customer is much more expensive than making a ₹50 call.

| Illustrative comparison | Baseline | Logistic regression | Balanced logistic regression | Decision tree |
|---|---:|---:|---:|---:|
| Estimated total cost | ₹335,520 | ₹210,700 | ₹137,008 | ₹269,116 |

These illustrative totals assume a ₹50 call for every predicted churner and ₹8,388 lost annual revenue for every false negative. They are not forecasts; they do not account for intervention success, margin, timing, discounting or other costs.

The separate `final_bill_raised` leakage experiment scored 0.993 accuracy, 1.000 precision, 0.975 recall and 0.987 F1. This feature may only become available after cancellation, causing data leakage and misleading performance results. The experiment is not a valid pre-churn result and should not be used to claim production performance.

## 4. Fairness check

Although Rural and Urban customers have similar actual churn rates, the model identifies a lower proportion of actual churners in Rural areas, with a recall of 50% compared to 68.2% in Urban areas. This raises a fairness concern because Rural customers may receive less retention support. The company should investigate possible bias in the data, monitor model performance across both groups, and collect more representative customer data to improve fairness.

| Area type (audit only; not a model feature) | Test customers | Actual churn | Predicted churn | Recall |
|---|---:|---:|---:|---:|
| Rural | 68 | 26.5% | 36.8% | 0.500 |
| Urban | 82 | 26.8% | 37.8% | 0.682 |

Excluding area type does not by itself establish fairness, since other signals may correlate with location.

## 5. Limitations and safe use

The model is limited by its small dataset of 600 customers and has not been validated using future customer data. It also shows different recall rates between Rural and Urban customers, and its predictions may not always be accurate. The model should not automatically disconnect services, increase customer charges, or deny support based on predicted churn risk. It should only assist the customer retention team, with final decisions made by humans. The cost comparison is illustrative, and the leakage experiment is unsuitable for real pre-cancellation prediction.
