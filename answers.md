GitHub: https://github.com/AryanGosain/amlb-hw4
Commit: 12f8fc60f66dee108feedd9000f1dc6f3bf80906

## 1. Ranking and calibration

AUC counts how often a holder ranks above a nonholder, with half credit for ties. A strictly increasing transformation preserves that order. I would use earlier listings to convert cosines to buying probabilities, then measure the Brier score, the average squared difference between each probability and the outcome. Brier penalises probabilities that are too high or too low even when AUC rewards the ordering. Summing the probabilities estimates the buyer count. When buyers are rare, predicting a tiny probability for everyone can earn a low Brier score while producing a useless call list.

## 2. Construction objective

For recency-weighted ownership and its row-normalised TF–IDF version, I separately minimise $\|X-UV^T\|_F^2$ at rank 14. I then minimise $\|PB-A\|_F^2$, where P contains unit binary manager factors and A contains TF–IDF cosines. Unit-penalty kernel ridge predicts the centred stock targets from SIC and filing text. An absent holding in a filed, tradable quarter is a zero. Missing reports and quarters before listing carry no weight. Investors share one IPO appetite axis. Padding equalises stock lengths without affecting scores. Fourteen taste axes can merge two specialist mandates.

## 3. Identical stocks

Yes. Giving every stock the appetite direction scored 0.785 on August Test 1. Every listing got the same investor ranking. Managers holding more securities new to the reporting panel tended to hold the next IPOs. Test 2 scored exactly 0.500. Each investor contributes the same cosine on either side of every crossed comparison, so all comparisons tie. A high Test 1 score can identify whom to call about new issues generally while saying little about which business fits a particular buyer.

## 4. Two other decisions

For a follow-on offering, I would shortlist investors who score high on the new-listing appetite axis and whose taste fits the issuer. Before booking meetings, I would check whether those investors placed orders in similar follow-ons at the proposed discount. A CFO choosing peers for shareholder communications could compare the 14 stock taste coordinates to find companies that attract similar investors. I would check their business mix and past earnings-call questions before using them as peers.

## 5. What a holding reveals

A fund can hold shares because its benchmark requires them. An investor can also place a serious IPO order and receive no allocation, leaving no position to report. I would test the call list against indications of interest collected before allocation, using investors who actually received an invitation. Comparing the indication, order size and final allocation would show where reported ownership missed genuine demand.

## 6. Widespread adoption

If banks rank the same investors first, those investors get more calls and can ration meetings or bargain harder on price. Companies may ask banks to approach overlooked buyers to diversify the shareholder base. Banks could still gain an edge from fresher indications of interest and better relationships. If a model learns from allocations its own call list helped create, it can mistake repeated invitations for investor preference and keep overlooking willing buyers.
