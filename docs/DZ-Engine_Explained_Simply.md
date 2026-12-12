---
title: "DZ-Engine, Explained Simply"
subtitle: "What this project does, in plain words"
geometry: margin=2.2cm
fontsize: 12pt
---

# The big idea

Imagine a shop that sells a toy. For weeks, lots of people want the toy at **Rs 100**, and they buy every one the shop puts out. Then suddenly the price jumps to Rs 120.

Some of those buyers missed out. If the price ever drops back to Rs 100, they'll probably jump in again and push it back up.

That price where lots of buyers are waiting is called a **demand zone**. A price where lots of sellers are waiting is a **supply zone**.

**DZ-Engine is a computer program that hunts for these zones in 503 big Indian company shares (stocks).** When a price comes back to a zone, it decides whether that's a good moment to buy (or sell).

# How it works, step by step

**1. Collect the prices.**
It downloads price history for 503 stocks: every 15 minutes, every hour, and every day. It also grabs extra clues: the overall Indian market (NIFTY), a "fear meter" called **India VIX**, and things like oil prices and the US dollar.

**2. Find the zones.**
It looks for a pattern on the price chart:

- a few **small, quiet candles** (the price resting, like a ball sitting still), followed by
- one or two **big, fast candles** shooting away (the ball getting kicked).

The quiet spot just before the kick is the zone. It checks the same stock on a **big timeframe** (like weekly) and a **small timeframe** (like hourly). It only cares when the two zones line up, like two maps agreeing on where the treasure is.

**3. Check if the trade is worth it.**
Before saying yes, it asks lots of questions:

- Is the whole market going up or down? (Don't swim against the current.)
- Is this stock stronger than the market?
- Is it cheap enough to trade? Every trade costs a small fee (0.20%), and tiny trades get eaten up by fees.
- Are most stocks doing well right now, or is everything falling?
- Is the "fear meter" (VIX) calm or scary?

**4. Ask a robot judge.**
A small machine-learning model has studied hundreds of past trades. It looks at the clues and says something like *"I think this has a 55% chance of working."* It also says how **sure** it is. If it's unsure, the program bets less.

**5. Plan the trade.**
Every trade has three prices:

| Price | What it means |
|------|------------------------|
| **Entry** | Where we buy (the edge of the zone) |
| **Stop** | Where we give up if we're wrong (a small, planned loss) |
| **Target** | Where we take profit (usually 2 to 2.5 times the planned loss) |

So if a trade risks Rs 1,000, it aims to win about Rs 2,000 to Rs 2,500. That means you can be **wrong about half the time and still make money**.

**6. Decide how much to bet.**
The program starts with Rs 3,00,000. It risks only about **0.4% of the money (around Rs 1,200) on each trade**. If the account starts losing, it automatically bets **smaller**, like a goalkeeper playing safer after letting in a goal. It never borrows money, and it never holds more than 2 trades from the same industry at once.

**7. Show it on a website.**
A website on your computer has three pages:

- **Home:** a summary of results.
- **Desk:** live charts with zones drawn on them, plus a list of today's best setups.
- **Research Lab:** charts of how all the versions performed, with a simulator where you can change the starting money.

# Ten versions, each a bit smarter

The team built the engine in **10 steps (iterations)**. Each step added one new idea, borrowed from finance research papers:

| Step | New idea (in kid words) |
|--|----------------------------|
| 0 | The starting version. |
| 0b | Stop cheating: never peek at future prices. |
| 1 | Hide the stop just past "round numbers" like Rs 500, where lots of people put their stops. Skip trades where fees are too big. |
| 2 | Skip stocks that are hard to trade. Prefer stocks beating the market. |
| 3 | Aim for bigger profits when the market is trending nicely. |
| 4 | Bet less when the market is wild or crashing. |
| 5 | Add the robot judge. |
| 6 | Bet a bit more when lots of people traded during the "kick". |
| 7 | Add a second strategy (**RMZ**) that buys strong, steady leader stocks near their yearly highs. |
| 8 | Use the fear meter. Take some profit early and protect the rest. |
| 9 | Make the robot judge honest about how sure it is. |
| 10 | Grow bets as the money grows, and shrink them after losses. |

# Did it work?

Tested on 2023 to 2026 (data the program **didn't learn from**):

- Version 0 made about **Rs 33,000**. Version 10 made about **Rs 1,56,000** on the same Rs 3,00,000.
- It won about **56 out of 100 trades**.
- Its worst dip from a high point was only about **3%**.

**But the honest part:** from October to December 2026, the market fell, and the engine **lost money** (about Rs 4,700 on 13 trades). No strategy wins all the time. The team showed this loss openly instead of hiding it.

# Why "no peeking" matters so much

It's easy to build a program that looks amazing on old data by accidentally letting it see the future, like doing a quiz with the answer key open. This project uses strict rules against that:

- Every clue only uses information from **yesterday or earlier**.
- The robot judge is only tested on years it **never studied**.
- An independent check ("audit") re-ran everything to confirm nothing leaked.

# One-sentence summary

**DZ-Engine finds price spots where big buyers or sellers are waiting, asks a careful robot whether the trade is worth it, bets small and safe, and honestly reports both its wins and its losses.**
