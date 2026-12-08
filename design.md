# Who should be in the room?

Investors differ in their appetite for new listings. Cosine ignores length, so I tilt each investor towards or away from a shared new-listing axis. I learn investor taste from holdings, then map a new listing's pre-IPO filing text and industry code (SIC) into that same space.

## Data and cutoffs

I used holdings, manager reports and established stocks’ annual reports public by 2 March 2026. For every IPO, including the 2025 listings, both the filing and acceptance dates had to precede listing. Only a 2026 issuer's own information can advance past 2 March. SIC comes from dated EDGAR headers. The parquet records dates, accessions and URLs for 331 issuer filings and 782 manager reports.

I masked the issuer's name, short forms, declared aliases and ticker in up to 1,050 words from each usable business passage. I ran BAAI/bge-base-en-v1.5 locally at revision `70e8c52057794ed37381f7da00a03097927500a7`. I averaged the normalised summary vectors from up to three evenly spaced 224-token windows and normalised the result. All 197 stocks have a dated passage. The offline rebuild reads the saved vectors.

## Stocks with holdings and their investors

I averaged whether each investor held the stock across quarters when it filed and the stock traded. Each quarter gets half the weight of the next. A reported holding counts even if its value rounds to zero. A rank-14 SVD summarises shared ownership. I split each pattern’s weight equally between stocks and investors, then normalised their vectors. This gives taste directions to investors, 100 established stocks and 33 IPOs from 2025 with holdings. An investor with no holdings takes the average investor direction.

## Listings without holdings

I gave more weight to stocks with fewer holders, normalised each portfolio and ran a second rank-14 SVD. I used least squares to approximate its investor–stock scores in the original taste coordinates. Subtracting the average stock profile highlights what distinguishes each stock's buyers.

Two clues predict that difference with equal weight. Industry similarity is the fraction of matching one-, two- and four-digit SIC prefixes. For text similarity, I subtract the average filing vector of stocks with holdings, then compare directions by cosine. Only stocks with holdings train this rule. A penalty of one limits large fitted weights.

## Why 16 coordinates

Of the required 16 coordinates, 14 capture taste. For the 15th, I rank managers by past IPOs held at their first quarter-end and scale the ranks to ±0.75. I rescale taste so appetite changes the investor's angle. Without IPO history, I rank managers by the number of share securities in their full 13Fs that no manager reporting both quarters held the previous quarter. With only one quarter, a smaller established-stock share earns a higher rank.

The 20 unheld 2025 IPOs and all 44 new IPOs get 0.8 times their predicted taste vector after I cap its size at one. Each gets 0.6 on the shared appetite axis. The last coordinate keeps stocks equally scaled. Managers have zero there, so it adds nothing to the dot product. Observed stocks have zero in both extra coordinates.

## Evidence

I froze inputs on 15 August 2025 using public March and June reports. IPOs needed at least three holders among filers at the first quarter-end on or after listing. For each investor, I ranked stocks absent in June against ownership in December. I compared stocks within popularity quartiles and required at least three new holders per stock. A share-ratio check flagged no splits and can miss mergers. The course chose stocks and managers in December. Eight IPOs had already listed by the cutoff, and only 12 of the 22 had eligible filings.

The selected model's middle half spanned 0.786–0.870 across 22 listings, 0.500–0.833 across 230 listing pairs and 0.517–0.778 across 149 investors.

| Model | Investor AUC | IPO matching | New holdings AUC |
|---|---:|---:|---:|
| Binary SVD and SIC fallback | 0.628 | 0.600 | 0.636 |
| Log-value SVD | 0.628 | 0.583 | 0.587 |
| TF–IDF SVD | 0.633 | 0.649 | 0.604 |
| Implicit ALS | 0.631 | 0.621 | 0.622 |
| Selected | 0.810 | 0.640 | 0.636 |

In the strict August test, SIC alone scored 0.651 on IPO matching versus 0.640 with text, using the same investor and taste factors. For the 14 upcoming listings, adding prelisting text to SIC with the August model fixed raised investor AUC from 0.814 to 0.837 and IPO matching from 0.603 to 0.697. The paired 95% intervals for those gains were 0.013 to 0.035 for ranking and −0.032 to 0.245 for matching, so only the ranking gain was clearly positive.
