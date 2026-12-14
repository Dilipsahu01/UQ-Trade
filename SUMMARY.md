# UQ-Trade — Plain-English Summary for Non-Technical Readers

This document presents the motivation, methodology, and findings of the **UQ-Trade** study in plain, non-technical language. It translates the technical experiments into practical terms—such as how a **₹100 investment** would have performed under each approach—and explains what the results mean for real-world decision-making.

---

## 1. The Core Idea

Most artificial intelligence (AI) models for financial markets try to guess *tomorrow's price* or *whether the market will go up or down*. However, a single prediction without any sense of confidence is risky: a model might be equally vocal on a calm, predictable day and on a chaotic crash day.

The **UQ-Trade** project tests whether teaching an AI to **measure its own uncertainty**—and adjusting investment decisions based on that uncertainty—leads to safer and more profitable trading on two very different markets:
1. **Nifty 50** (India's benchmark stock market index, ~9 years of out-of-sample testing).
2. **Bitcoin** (a highly volatile cryptocurrency, ~4.5 years of out-of-sample testing).

---

## 2. How the System Works (Without the Jargon)

To ensure a fair and realistic test, the study followed strict real-world rules:
- **No peeking into the future**: Every prediction for tomorrow used only prices and patterns already known up to today's market close.
- **Data cleaning**: Early Nifty 50 records (2010–2012) had missing trading volume, so volume was excluded entirely to avoid feeding corrupted zeros into the models.
- **Trading fees included**: Every simulated buy or sell paid a realistic **0.1% transaction fee**.
- **Two trading styles tested (with flexible Buy, Sell-to-Cash, and Partial Sizing)**:
  - **Buy-or-Wait (Long-Only)**: The system can **Buy** (invest full ₹100, or invest in parts under bet sizing), **Sell back to cash** (exit at any time), or **Wait** in cash—with no limit on how often it trades.
  - **Buy-or-Short (Long + Short)**: Adds **Short-Selling**, allowing the system to actively bet against the market when it expects a drop. *(Testing showed that shorting consistently hurt returns on both Nifty 50 and Bitcoin because both markets rise over the long run.)*

Four AI setups were compared against simply **Buying and Holding**, representing two distinct ways of thinking about risk:
1. **Plain AI (`Plain_LSTM`)**: A standard sequence model that only predicts tomorrow's return, with no uncertainty score. It acts as the baseline.
2. **Architecture A — End-to-End Risk-Aware Neural Networks** *(the AI learns risk directly while training)*:
   - **Single Self-Doubting AI (`A1_MC`)**: One network trained to predict both return and market noise, then asked the same question 100 times with slight internal randomness to measure its own hesitation. Chosen as a fast, single-model uncertainty method.
   - **5-AI Committee (`A2_Ens`)**: Five independently trained networks started from different random initializations. Chosen because a committee of independent models captures genuine disagreement better than a single model, making it the strongest reference for model uncertainty.
3. **Architecture B — Denoised Wave-Cleaner + Statistical Safety Layer** *(separates noise-cleaning from risk estimation)*:
   - **Wave-Cleaner AI (`B_VMD_GPR`)**: First splits messy daily prices into 5 smoother frequency waves (VMD), predicts with an LSTM, and then adds a statistical Gaussian Process layer on top to build confidence bands. Chosen to test whether cleaning market noise first helps on choppy financial data. *(An adaptive extension, `B2_VMD_HGP`, allows the statistical layer's daily market-noise estimate to change from day to day.)*

In short, **Architecture A** learns risk *inside* the neural network on raw technical signals, whereas **Architecture B** *denoises* the data first and attaches a separate Bayesian risk layer afterward.

---

## 3. What Happens to a ₹100 Investment?

All figures below show how **₹100** would have grown (after deducting trading fees) and the **worst drop** experienced from any peak along the way.

### A. Nifty 50 (Indian Stock Market)

| Approach | Trading Mode | ₹100 Grew To | Net Profit | Worst Drop from a Peak |
|---|---|---:|---:|---:|
| **Buy & Hold** | Always invested | **₹265** | +₹165 | -38% |
| **Plain AI** | Buy or Wait | **₹190** | +₹90 | -37% |
| **Single Self-Doubting AI** *(with bet sizing)* | Buy or Wait | **₹167** | +₹67 | -27% |
| **5-AI Team** *(with bet sizing)* | Buy or Wait | **₹250** | **+₹150** | **-24%** *(much safer)* |
| **Wave-Cleaner AI** | Buy or Wait | **₹246** | **+₹146** | **-14%** *(smoothest ride)* |
| **5-AI Team** *(with bet sizing)* | Buy + Short | **₹195** | +₹95 | -32% |
| **Plain AI** | Buy + Short | **₹129** | +₹29 | -39% |

**What this means for Nifty 50:**
- Simply buying and holding Nifty 50 produced the highest final amount (**₹265**), but an investor had to endure a painful **38% crash**.
- The **5-AI Team with bet sizing** earned nearly as much (**₹250**) while cutting the worst crash down to **24%**.
- The **Wave-Cleaner AI** earned **₹246** while keeping the worst drop to just **14%**—making it the calmest ride of all.
- **Shorting (betting on market drops) hurt every model**, because the stock market tends to rise over the long run.

---

### B. Bitcoin (Cryptocurrency)

| Approach | Trading Mode | ₹100 Grew To | Net Profit / Loss | Worst Drop from a Peak |
|---|---|---:|---:|---:|
| **Buy & Hold** | Always invested | **₹202** | +₹102 | -62% |
| **Plain AI** | Buy or Wait | **₹172** | +₹72 | -53% |
| **Single Self-Doubting AI** *(with bet sizing)* | Buy or Wait | **₹148** | +₹48 | -67% |
| **5-AI Team** *(with bet sizing)* | Buy or Wait | **₹209** | **+₹109** | -61% |
| **Wave-Cleaner AI** | Buy or Wait | **₹73** | **-₹27 (Loss)** | -59% |
| **5-AI Team** *(with bet sizing)* | Buy + Short | **₹209** | **+₹109** | -61% |
| **Wave-Cleaner AI** | Buy + Short | **₹14** | **-₹86 (Heavy Loss)** | -94% |

**What this means for Bitcoin:**
- Bitcoin is far wilder than the stock market. The **5-AI Team with bet sizing** was the only approach to beat Buy & Hold (**₹209 vs. ₹202**).
- The **Wave-Cleaner AI failed badly on Bitcoin**, losing money in Buy-or-Wait mode (**₹73**) and losing almost everything when allowed to short (**₹14**), because sudden crypto crashes and spikes confuse the wave filter.

---

## 4. "Internal" vs. "External" Uncertainty Explained

A major goal of the study was to separate two different kinds of risk, similar to driving a car in bad weather:

1. **Internal Uncertainty (*Model Confusion*)**:
   - This reflects whether **the AI itself is unsure** because today's market pattern looks unfamiliar.
   - It is measured by checking how much the five AI models disagree with one another.
2. **External Uncertainty (*Market Storm*)**:
   - This reflects whether **the market itself is chaotic and unpredictable**—for example, during a sudden panic, news shock, or crash.
   - Even an experienced analyst cannot reliably predict day-to-day swings in the middle of a market storm.

---

## 5. Answers to the Six Research Questions

1. **Does adding uncertainty beat a Plain AI?**
   - **Yes, when using a 5-AI Team**: It earned higher profits and suffered smaller crashes than the Plain AI on both Nifty 50 and Bitcoin.
   - **No, for a Single Self-Doubting AI**: One model relying on its own randomness was too unstable and trailed the Plain AI.
   - *(Important caveat: Because daily financial prices are very noisy, statistical tests cannot rule out that part of this advantage came from favorable market luck.)*

2. **Which model is most honest about tomorrow's risk?**
   - **The 5-AI Team** is the most reliable. When it predicts a 95% safety range for tomorrow's price move, the actual market lands inside that range roughly **95% of the time** on both Nifty 50 and Bitcoin.

3. **Does shrinking bets or sitting out on risky days help?**
   - **Shrinking bet sizes smoothly on risky days = Yes.** It consistently improved returns and reduced crashes on both markets.
   - **Sitting out completely = Usually No** for 1-day predictions, because staying in cash causes the system to miss normal upward market days. *(However, when predicting 5 days ahead on Nifty 50, sitting out uncertain days actually improved results.)*

4. **Which matters more: Internal Uncertainty (AI Confusion) or External Uncertainty (Market Storm)?**
   - **External Uncertainty (Market Storm) matters far more.**
   - When the market is calm, the AI signals perform well and experience small drops—even if the five AI models disagree with one another. When the market is in a storm, performance drops sharply. Therefore, rules that shrink bets during market storms work much better than rules that simply block AI disagreement.

5. **Does a stock index (Nifty 50) behave differently from Bitcoin?**
   - **Yes, completely differently.** Nifty 50 is calmer and slightly predictable, allowing smooth trend-following models to thrive. Bitcoin is more than twice as volatile and behaves nearly like a coin flip from one day to the next; on Bitcoin, the only winning edge came from staying mostly invested while reducing bet sizes during extreme volatility.

6. **What happens when predicting 5 days ahead instead of 1 day ahead?**
   - Tested on Nifty 50, predicting 5 days ahead made **sitting out uncertain days much more effective**—turning ₹100 into **₹215** (for the Single Self-Doubting AI with a confidence filter) compared to **₹196** for the Plain AI, while also cutting the worst drop from **39% down to 31%**.

---

## 6. Key Takeaway & Design Note

For a non-technical reader, the overarching lesson of the study is straightforward:
> **Do not short rising markets like Nifty 50 or Bitcoin using daily AI signals. Instead, rely on a committee of AI models, stay in a Buy-or-Wait mode (buying in full or in parts, or exiting to cash freely), and automatically reduce position sizes whenever market volatility spikes.**

*(Note on future extensions: In the current setup, the AI predicts return and risk, and a clean mathematical rule converts that into the ₹100 allocation. An alternative "Part 2" design—training a Reinforcement Learning agent to learn Buy/Sell/Wait rules directly from profit—cannot improve directional accuracy and risks memorizing past noise, so a simple volatility-scaled sizing rule remains more reliable.)*
