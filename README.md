# Balancing Accuracy and Fairness in E-Commerce Recommendations

Online stores use recommender systems to decide which products each shopper sees. These systems learn from past clicks and purchases, so they keep pushing products that are already popular. A handful of big brands end up with most of the attention, and smaller brands rarely get shown.

This project asks two questions:

1. **How much accuracy does a recommender lose when it spreads exposure more fairly across brands?**
2. **Which shoppers gain, and which ones lose, when it does?**

## Key results

- **Attention is extremely concentrated.** 15 brands hold half of all branded attention (out of 3,439), and the Gini index of brand attention is **0.936**. Small brands make up about 44% of the products but get only about 20% of the attention.
- **Accurate models are biased towards big brands.** Our best model (ALS + LightGBM) gives small brands only **2.4%** of recommendation slots.
- **Fairness is cheap, up to a point.** At λ = 0.5, small brands get **5× more visibility (2.4% → 12.0%)** for an accuracy loss of **under 3%**. At λ = 0.1–0.2, accuracy actually improves slightly, and the bootstrap confirms the gain is real. Past λ = 0.6, accuracy drops sharply.
- **Algorithm choice matters.** Item-kNN is nearly as accurate as the best model but gives small brands **6×** more slots and shows **5×** more brands.
- **The standard recommender underserves some shoppers.** Before any fairness adjustment, shoppers who prefer small brands get recommendations less than half as accurate as shoppers who prefer big brands.

| Model | NDCG@10 | Recall@10 | Small-brand share | Brands shown |
|---|---|---|---|---|
| **ALS + LightGBM** | **0.0670** | 0.0792 | 2.4% | 467 |
| Item-kNN | 0.0664 | 0.0773 | **14.3%** | **2,436** |
| ALS + Logistic Regression | 0.0641 | 0.0756 | 2.3% | 270 |
| ALS | 0.0591 | 0.0695 | 4.2% | 252 |
| Popularity (baseline) | 0.0487 | 0.0617 | 0.0% | 9 |

| λ (fairness weight) | NDCG change | Small-brand share |
|---|---|---|
| 0.0 | baseline | 2.4% |
| 0.1 – 0.3 | +0.2% to +0.3% | up to 5.0% |
| 0.4 – 0.5 | −0.4% to −2.9% | up to 12.0% |
| 0.6 – 1.0 | −12.7% to −83.9% | up to 54.7% |

## Data

We use the October 2019 file from the [eCommerce behavior data from multi-category store](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) dataset on Kaggle (Kechinov, 2020; data from REES46 Open CDP). Each row is one shopper action (a view, cart addition, or purchase) with the time, product, category, brand, price, and an anonymous user ID.

After removing duplicates and bot-like users, the data has **41.9M events** from **3.0M shoppers** on **166K products**.

The data isn't included in this repo because of its size (about 5 GB as CSV). The notebook downloads it for you.

## Method

1. **Clean.** Remove duplicate events and users whose activity looks automated (more than 40 events in a minute, or very heavy browsing with no purchases).
2. **Score.** Collapse each shopper's actions on a product into one interest score:
   `score = 1 × views + 3 × carts + 5 × purchases`
3. **Split by time.** Train on October 1–21 and test on October 22–31, so models always predict behaviour they haven't seen. Test answers only count products the shopper hadn't touched before.
4. **Recommend.** Train and compare five recommenders:
   - **Popularity:** the most popular unseen products (baseline)
   - **Item-kNN:** "people who interacted with this also interacted with…" (cosine similarity)
   - **ALS:** implicit-feedback matrix factorization
   - **ALS + Logistic Regression:** ALS proposes 100 candidates, logistic regression re-ranks them
   - **ALS + LightGBM:** ALS proposes 100 candidates, a LambdaRank model re-ranks them using popularity, price, category match, and brand loyalty features
5. **Re-rank for fairness.** Take the best model's top 100 candidates per shopper and re-order them with:

   `final score = (1 − λ) × model score + λ × brand bonus`

   The brand bonus is close to 1 for tiny brands and 0 for the most popular brand (log scale). λ = 0 means no change; λ = 1 means ranking purely by brand size. This is a post-processing step, so the model is trained once and every λ is tested on the same candidates.
6. **Test.** Measure accuracy (NDCG@10, Recall@10) and fairness (brand Gini, small-brand share, brands shown). Use paired bootstrap confidence intervals to check whether changes are real, and regression to see which shoppers gain or lose.

## How to run

The project runs in a single notebook, built for **Google Colab**.

1. Open `fair_recommendations.ipynb` in Colab.
2. Choose a runtime with plenty of RAM (High-RAM, or a GPU runtime such as L4 for the extra memory; the code itself runs on CPU).
3. Get a Kaggle API token from *Kaggle → Settings → API*, and add it where the notebook asks for it. **Don't commit your token.**
4. Run the cells from top to bottom.

The slow steps save their output to Google Drive (`MyDrive/fair_recs` by default), so if Colab disconnects you can rerun from the top and finished steps are skipped. All tables and figures are written to `MyDrive/fair_recs/results`.

All settings (time split, event weights, sample sizes, model parameters, λ values) are in one **Settings** cell near the top.

### Main libraries

`polars`, `numpy`, `pandas`, `scipy`, `implicit`, `lightgbm`, `scikit-learn`, `statsmodels`, `matplotlib`


## Limitations

- **Feedback loop in the data.** The test data shows how shoppers reacted to what the store already displayed, which was mostly big brands. Offline evaluation is therefore tilted against small brands, so the true cost of fairness is probably lower than what we measured.
- **One store, one month.** The results describe this store's market, which is electronics-heavy, and may differ elsewhere.
- **Sampling.** Evaluation uses 100,000 sampled shoppers, and the ranking models are trained on a separate sample. The same evaluation shoppers are used for every model and every λ.
- **Unbranded products** (about a quarter of the catalogue) are kept for recommendations but excluded from fairness metrics and given no bonus.
- **No ad data.** The dataset doesn't say which clicks came from sponsored placements, so paid and organic attention can't be separated.

## Future work

- Personalize λ per shopper, giving more small-brand exposure to shoppers who want it
- Build fairness into training itself (in-processing) and compare with re-ranking
- Try other bonus shapes, such as a simple small-brand / big-brand bonus
- Evaluate on more months of data

## References

- M. Kechinov, "eCommerce behavior data from multi-category store," Kaggle Dataset (data from REES46 Open CDP), 2020.
- Y. Hu, Y. Koren, and C. Volinsky, "Collaborative Filtering for Implicit Feedback Datasets," ICDM, 2008.
- S. C. Geyik, S. Ambler, and K. Kenthapadi, "Fairness-Aware Ranking in Search & Recommendation Systems with Application to LinkedIn Talent Search," KDD, 2019.
- R. Mehrotra, J. McInerney, H. Bouchard, M. Lalmas, and F. Diaz, "Towards a Fair Marketplace: Counterfactual Evaluation of the Trade-off between Relevance, Fairness & Satisfaction in Recommendation Systems," CIKM, 2018.
