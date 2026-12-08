# Who should be in the room?

Past IPO ownership tells me whom to call first. Filing text and industry help me decide which of those investors might prefer this particular business.

## What was public

I kept holdings and filing records public by 2 March 2026. For an established stock, I used annual reports available by that date. For every IPO, including the 2025 listings, I required the issuer filing and acceptance dates to precede listing. Only a new 2026 issuer's own features can advance past 2 March. I read SIC from the dated EDGAR header. The parquet records accessions, dates and source URLs for 331 issuer filings and 782 manager reports.

I extracted up to 1,050 words from each usable business passage. I masked the issuer's name, short forms, declared aliases and ticker. I ran BAAI/bge-base-en-v1.5 locally at revision `70e8c52057794ed37381f7da00a03097927500a7`. I averaged normalised CLS embeddings from up to three evenly spaced 224-token windows, then normalised the average. All 197 stocks have a dated passage. The offline rebuild reads the saved embeddings.

## How I assigned the 16 coordinates

I averaged binary ownership over quarters when the manager filed and the stock traded. Each quarter gets half the weight of the next. A reported position counts even if its dollar value rounds to zero. I took a rank-14 SVD, multiplied both factor tables by the square roots of the retained singular values, and normalised their rows. The 100 established stocks and 33 IPOs from 2025 with any reported ownership use these stock directions. A manager with no observed holdings gets the mean taste direction, normalised.

Rare holdings helped match IPOs. I therefore made a second rank-14 SVD after weighting stocks by inverse manager frequency and normalising portfolio rows. I used least squares to express its manager–stock cosines in the original manager coordinates. To predict a cold stock's direction, I centred these stock targets and used kernel ridge with penalty one. Half the kernel is the fraction of matching one-, two- and four-digit SIC prefixes. Half is filing-vector cosine after centring on observed stocks and normalising. Only stocks with public holdings train this map.

The handout fixes 16 dimensions. I kept 14 for taste and reserved two to control cosine geometry. A manager's 15th coordinate is its centred percentile rank in the number of past IPOs it held at their first quarter-end, scaled to ±0.75. Its taste coordinates fill the remaining length. Before there is any IPO history, I rank the number of share securities in its full 13F that were absent from the prior portfolios of managers reporting in both quarters. With only one quarter I use the inverse ranking of its established-stock portfolio share. These historical proxies use dated 13Fs, never December manager totals.

The 20 unheld 2025 IPOs and all 44 new IPOs get 0.8 times their predicted taste direction, capped at unit length before scaling. Their appetite coordinate is 0.6. The last coordinate completes a unit vector and is zero for every manager. Observed stocks use zero for both extra coordinates.

## Evidence

I froze all inputs on 15 August 2025, using public March and June reports. I measured IPO holdings at the first quarter-end on or after listing among filers, requiring at least three holders. For existing stocks I scored June nonholders against December ownership within popularity quartiles. I applied the three-new-holder rule. A common share-ratio screen flagged no splits and can miss mergers. The course selected the stock and manager universe in December.

| Model | Investor AUC | IPO matching | New holdings AUC |
|---|---:|---:|---:|
| Binary SVD and SIC fallback | 0.628 | 0.600 | 0.636 |
| Log-value SVD | 0.628 | 0.583 | 0.587 |
| TF–IDF SVD | 0.633 | 0.649 | 0.604 |
| Implicit ALS | 0.631 | 0.621 | 0.622 |
| Selected | 0.810 | 0.640 | 0.636 |

The middle halves were 0.786–0.870 across 22 listings, 0.500–0.833 across 230 listing pairs and 0.517–0.778 across 149 investors. With the improved appetite and taste factors, SIC alone scored 0.651 on matching in the strict freeze. Eight IPOs had already listed, and my August data had eligible issuer filings for only 12 of the 22. On the 14 still to come, I kept the August fit fixed and supplied each issuer's prelisting filing. Text plus SIC scored 0.837/0.697 versus 0.814/0.603 for SIC. That timing matches the assignment. Paired 95% intervals for the gains were 0.013 to 0.035 and −0.032 to 0.245, respectively. The investor-ranking gain was clearer.
