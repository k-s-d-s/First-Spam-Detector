# Mini Spam Message Detector

A beginner-friendly Machine Learning script built in Google Colab to understand how basic text classification works under the hood using Python and `scikit-learn`.

## How It Works
1. **Training Data:** Uses a small list of sample messages labeled as `"Spam"` or `"Normal"`.
2. **Text Vectorization (`CountVectorizer`):** Converts raw text messages into numerical word-count vectors that a model can process.
3. **Classification (`MultinomialNB`):** Trains a Multinomial Naive Bayes model to classify new, unseen messages.
4. **Probability Inspection (`predict_proba`):** Displays the model's exact confidence split between `Normal` and `Spam` for each prediction.

## Sample Output
| Message | Prediction | Probabilities (`Normal` / `Spam`) |
| :--- | :--- | :--- |
| `"Free cash bonus waiting for you, click here!"` | Spam | `0.14` / `0.86` |
| `"Are you coming to the lab session today?"` | Spam *(tie)* | `0.50` / `0.50` |
| `"hey, can i get free notes for exam?"` | Normal | `0.80` / `0.20` |

## Key Takeaways
* **Models can't read text directly** — converting words into numbers is always the first step.
* **Tiny datasets create blind spots** — unseen words like *"lab"* and *"session"* are ignored by `CountVectorizer`, causing an exact `0.50 / 0.50` coin flip that `predict()` broke toward Spam.
* **Data matters as much as the algorithm** — inspecting probabilities makes it clear why real-world spam filters require large, diverse training datasets.

## How to Run
1. Open `My_First_Spam_Detector.ipynb` directly in **Google Colab** (no local setup required).
2. Click **Runtime** → **Run all**.
3. Try adding your own messages to the training list and `test_messages` to see how the probabilities shift!

## Next Steps
- [ ] Add more training examples to balance unseen vocabulary
- [ ] Test with a real public SMS spam dataset (CSV)
- [ ] Add an interactive `input()` prompt to test custom messages live
