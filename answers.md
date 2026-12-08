GitHub: https://github.com/AryanGosain/amlb-hw4
Commit: 12f8fc60f66dee108feedd9000f1dc6f3bf80906

## 1. Ranking and calibration

AUC counts how often a holder outranks a nonholder, with half credit for ties. Any strictly increasing transformation of the cosines preserves every comparison. I would also calibrate scores on earlier listings and compute the Brier score, the mean squared error of the predicted probabilities. It penalises a confident wrong call more than a close one. With very few buyers, forecasting a tiny probability for everyone can earn a low Brier score even when the top of the call list is useless.

## 2. Construction objective

For recency-weighted ownership and its row-normalised TF–IDF version, I separately minimise $\|X-UV^T\|_F^2$ at rank 14. I then minimise $\|PB-A\|_F^2$, where P contains unit binary manager factors and A contains TF–IDF cosines. Unit-penalty kernel ridge predicts the centred stock targets from SIC and filing text. An absent holding in a filed, tradable quarter is a zero. Missing reports and quarters before listing carry no weight. Two coordinates handle appetite and length, leaving 14 taste axes that can merge distinct specialist mandates.

## 3. Identical stocks

Yes. Giving every stock the appetite direction scored 0.785 on August Test 1. Every listing got the same investor ranking. Managers holding more securities new to the reporting panel tended to hold the next IPOs. Test 2 scored exactly 0.500. Each investor contributes the same cosine on either side of every crossed comparison, so all comparisons tie. A high Test 1 score can identify whom to call about new issues generally while saying little about which business fits a particular buyer.

## 4. Two other decisions

A pension plan hiring a second manager could use manager similarity to flag mandates that duplicate its existing exposure. I would check overlap across the full portfolios over several years and compare drawdowns. A CFO choosing peers for shareholder communications could compare the 14 taste coordinates to identify companies whose investors may ask similar questions. Before adopting a peer, I would compare its business mix and the questions analysts actually asked on earnings calls.

## 5. What a holding reveals

A fund can hold shares because its benchmark requires them. An investor can also place a serious IPO order and receive no allocation, leaving no position to report. I would test the call list against indications of interest collected before allocation, using investors who actually received an invitation. Comparing the indication, order size and final allocation would show where reported ownership missed genuine demand.

## 6. Widespread adoption

If banks rank the same investors first, those investors get more calls and can ration meetings or bargain harder on price. Companies may ask banks to approach overlooked buyers to diversify the shareholder base. Banks could still gain an edge from fresher indications of interest and better relationships. If a model learns from allocations its own call list helped create, it can mistake repeated invitations for investor preference and keep overlooking willing buyers.
