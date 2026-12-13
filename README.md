# NewsScope PK

**Type a topic. See how Pakistan's press covered it.**

NewsScope PK is a small agentic workflow (an LLM-powered pipeline) that searches 28 Pakistani TV channels, newspapers and state news agencies for a topic, keeps only what is on topic and inside the last three days, and shows the result in a web page:

- **Timeline**: newest first, with an Urdu headline, an Urdu summary and a link to the original page.
- **Compare**: where two or more outlets covered the same event, the angle each one took.
- **Outlets**: every outlet on the list, including the ones that returned nothing.
- **Filtered out**: every item the workflow removed, with the reason, so nothing disappears silently.
- A closing **Urdu note** that states the exact date range of the run.

The news is in Urdu. The interface is in English.

> **Workflow, not an autonomous agent.** The order of steps is fixed in code (search, filter, extract, compare). The model does language work and a few small decisions, and its output is checked by Python. This keeps the cost predictable and the results testable.

## How it works

```mermaid
flowchart LR
  T[Topic from the web page] --> P[Plan<br/>Gemini: search words + scope]
  P --> S[Search<br/>Tavily, 28 outlets]
  S --> F[Filter<br/>Python: date, topic words, list pages]
  F --> E[Extract<br/>Gemini + Python checks]
  E --> C[Compare<br/>Gemini group + verifier]
  C --> J[JSON]
  J --> U[Web page<br/>Flask + HTML]
```

The workflow is built as a [LangGraph](https://github.com/langchain-ai/langgraph) `StateGraph` with four nodes: `search → filter → extract → compare`. The work is split on purpose:

| Step | Who does it | Why |
|---|---|---|
| Dates, date window, filtering, ordering | Plain Python | Deterministic. An LLM should not decide what counts as "last 3 days". |
| Urdu headline and summary | Gemini 3.5 Flash-Lite | Translation and summarising. |
| Checking the LLM output | Python validators | Rejects garbled text, mixed scripts, wrong numbers, repeated lines and wrong attribution. |
| Grouping the same event across outlets | Gemini, then a second Gemini call | The second call removes articles that do not belong in a group. |
| The comparison conclusion | Plain Python | Built from the verified groups, so the model cannot invent a verdict. |

Other design choices:

- Only a fixed list of Pakistani domains is searched.
- Every story links to its source. The page says "AI summary", never "verified" or "fact-checked".
- Results are cached, and outlets that return nothing for a topic on two runs in a row are searched less, to save Tavily credits.
- At most 40 stories are read by the AI per run (newest first). The rest appear under "Filtered out".

## Run it in Google Colab

You need two free keys: a [Gemini API key](https://aistudio.google.com/apikey) and a [Tavily API key](https://tavily.com).

1. Open `NewsScope_PK.ipynb` in Colab.
2. In Colab, open the key icon (Secrets) and add your Gemini key as `GOOGLE_API_KEY` (the name `GEMINI_API_KEY` also works) and your Tavily key as `TAVILY_API_KEY`. Turn on notebook access for both.
3. Run the three cells in order. Cell 3 prints a link. Open it in the same browser where you are signed in to Google, type a topic and press Search.

A search takes about 2 to 4 minutes. Keep the Colab cell running while you use the page.

## Files

| File | What it is |
|---|---|
| `newsscope_agent.py` | The workflow (LangGraph), the validators and the Flask server |
| `newsscope_ui.html` | The web page: HTML, CSS and JavaScript in one file |
| `NewsScope_PK.ipynb` | The three Colab cells that run everything |
| `sample_news_results.json` | A real output file from one run, to show the data format |
| `requirements.txt` | Python packages |

## Settings

At the top of `newsscope_agent.py`:

| Name | Default | Meaning |
|---|---|---|
| `DAYS_WINDOW` | 3 | Days covered, counting today (Pakistan time) |
| `EXTRA_QUERIES` | 1 | Extra search words searched per outlet, besides the topic |
| `MAX_READ` | 40 | Most stories the AI reads in one run |
| `SHOW_PARTIAL` | False | Show stories that only mention the topic in passing |
| `KEEP_UNDATED` | False | Keep stories whose date could not be found |

A normal run uses about 47 Tavily searches (about 1 credit each). The free plan allows 1,000 credits a month, so roughly 20 runs.

## Known limits

- **Search coverage varies.** Tavily's index is incomplete and changes between runs. Several outlets often return nothing, and a story can be missing for that reason.
- **Dates are the weakest data.** Many pages have no date or a wrong one. The workflow uses the date in the link when it can, marks approximate dates, and drops stories with no usable date. The order of stories within one day is not reliable.
- **The AI can still be subtly wrong.** The validators catch many errors but not all. Check important stories against the linked original.
- **The comparison needs at least two outlets** covering the same event. Many topics produce no comparison.
- **It is not live news.** It is a three-day window, run on demand.
- The web page is served from your Colab session and works only while the cell is running.

## Notes for interviews

- *Why a graph?* Each stage has its own input and output, so I could test and change one without touching the others. State flows through a typed dictionary.
- *Why not let the LLM do everything?* Dates, filtering and ordering are rules, so they are code. The LLM does only language work, and its output is checked.
- *How do you know it is correct?* Every removed item is logged with a reason. I read that list after each change, found a wrongly dropped story, and fixed the cause (Arabic and Urdu letter variants in keyword matching).
- *What would you do next?* Save results between days, add a cricket topic mode, and measure how many relevant stories are missed against a hand-made list.

## License

MIT. See `LICENSE`.
