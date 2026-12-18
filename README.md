> [!NOTE]
> This README was written with AI assistance, for documentation purposes only. The design of the system (the agent ensemble, the vote, the math checks, the reviewer agent and its tools, the evaluation against the purchase ledger) and its implementation are my own work, with Claude Code (Opus 5.5 medium effort) as coding support. LLMs were used to save time writing these docs. I know these days a single emoji or a neat bullet list makes people think "a bot wrote this." Relax, it doesn't bite. The project, part of the code architecture and the decisions are mine. Read it and don´t summarize it with another LLM 😅
>
>  LA UI fue vibecodeada, pero sigue siendo testeada y forzada contra adversidades :). No considero que haya que tener seriedad, cuidados y formalismo en cosas que no lo requieren. Está en nosotros saber discernir que cosas requieren mucha supervisión y cuidados, y qué cosas no tanto. Siempre fue así, y ahora no cambia. No me concentré en vibecodear una interfaz bella, sino en que funcione y tenga la menor cantidad de bugs posibles. Me enfoco en la funcionalidad y en que quienes carguen los datos tengan una agradable experiencia al hacerlo.
> Por otro lado, sigo evaluando y tratando de mejorar la confianza de los valores extraidos. La idea es minimizar los falsos positivos y tratar de lograr mas independencia entre las respuestas de los "agentes" para asegurarme una buena votación.
>
> 
# Invoice Parser: Multi-Agent LLM System

A system I built to read supplier invoices (PDF) and extract their fiscal data automatically. Six LLM agents read each invoice in parallel, code checks the math and runs a vote, and a reviewer agent fixes the invoices that come out almost right. The admin team only has to look at the fields the system is not sure about.

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-agents%20%2B%20tools-1C3C3C)
![Local LLM](https://img.shields.io/badge/LLM-Qwen4%2035B%20(local)-6E40C9)
![OpenRouter](https://img.shields.io/badge/testing-OpenRouter-94A3B8)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

> [!NOTE]
> This repository is a project showcase. The source code is private. The system is in use at an Argentine company and processes its real supplier invoices every month. In the examples and screenshots, all the data is fictitious (invoice numbers, amounts, tax IDs, customers and suppliers). Only YPF's name and logo are real.

## Contents

- [Where it runs](#where-it-runs)
- [Results](#results)
- [The problem](#the-problem)
- [How it works](#how-it-works)
- [What the admin team sees](#what-the-admin-team-sees)
- [Where the data lives](#where-the-data-lives)
- [Step by step](#step-by-step)
- [Example: a YPF debit note](#example-a-ypf-debit-note)
- [Design decisions](#design-decisions)
- [Tech stack](#tech-stack)
- [Evolution](#evolution)

## Where it runs

### Locally, on one desktop PC

I built it to run entirely on my own machine, with no cloud services:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 5080, 16 GB VRAM |
| CPU | AMD Ryzen 7 9800X3D, 8 cores / 16 threads |
| RAM | 64 GB |
| Model | Qwen4-35B-A3B (Mixture of Experts: 35B parameters, about 3B active per token), 4-bit quantized (Q4_K_M GGUF) |
| Serving | llama.cpp behind llama-swap, with an OpenAI-compatible API |

Running locally means the invoices never leave the company and each invoice costs "almost nothing" to process.

### Now testing: cloud models through OpenRouter (v10)

In the next version the model is a setting. Since every agent talks to an OpenAI-compatible API, the same pipeline can run on the local server or on [OpenRouter](https://openrouter.ai), and each agent can use a different model:

| Name in config | Model | Runs on |
|---|---|---|
| `qwen4-local` | Qwen4-35B-A3B | this PC |
| `qwen4` | Qwen4-35B-A3B (same model, for a fair local vs. cloud comparison) | OpenRouter |
| `qwen3.8-flash`, `gemini-flash`, `gemini-flash-lite`, `deepseek-flash`, `gpt-luna` | Qwen 3.8 Flash, Gemini 3.8 Flash and 3.5 Flash-Lite, DeepSeek V4.1 Flash, GPT-6 Luna | OpenRouter |

Every request tells OpenRouter to use only providers that don't store or train on the data (`data_collection: deny`). I'm comparing accuracy (against the same purchase ledger), cost per invoice and speed against the local setup. I also want to see if mixing different models across the six agents gives a better vote than one model at different temperatures or different system_prompts

## Results

I evaluated the system field by field against the company's official purchase ledger (what the accountant actually booked): 158 real invoices and 2,370 fields from two different months.

| | Before the reviewer (v8) | With the reviewer (v9) |
|---|---|---|
| Fields extracted correctly | 95.7 % | 96.4 % |
| Accuracy of 🟢 green (auto-approved) fields | 98.8 % | 98.9 % |
| Invoices all 🟢 green and correct, nobody has to touch them | 65 of 158 | **101 of 158 (+55 %)** |
| Fields a person has to check (🟡 yellow or 🔴 red) | 372 | **235 (-37 %)** |
| Wrong fields marked 🟢 green | 24 | 24 (no increase) |

What matters for accounting is knowing which answers to trust. When the system marks a field green it is right 98.9 % of the time, and the person reviewing knows exactly which fields to look at.

## The problem

The accounts-payable team types every supplier invoice into the accounting system by hand: invoice number, date, supplier tax ID (CUIT), net amounts for each VAT rate, VAT, tax perceptions, other taxes and total. Every supplier uses a different layout, some PDFs are scanned images, and a single wrong digit breaks the books.

LLMs read messy documents well, but they sometimes make up numbers or misinterpret invoice fields. A system that trusts a single model's answer is no better than uploading a PDF to a chatbot. So this one never does: several agents read the same invoice independently, deterministic code checks the math, and a vote decides each field. The voted fields, each with a confidence score, then go to a reviewer agent, which only handles invoices with fewer than two issues and mostly high-confidence fields. Invoices that don't meet that bar are flagged for human review. 

## How it works

<p align="center">
  <img src="images/how_it_works.svg" alt="How an invoice goes through the system" width="760">
</p>

The AI only reads; every decision about what to trust is made by code.

The whole flow is one LangGraph graph. This is the function that builds it, straight from the code.

```python
def build_graph():
    """The whole graph for one invoice. The reviewer's nodes live in rechequeo.py; here they are only wired up."""
    graph = StateGraph(EstadoFactura)

    # Nodes
    graph.add_node("Leer PDF", leer_pdf)
    for agent_name in config.AGENTS_CONFIG:
        graph.add_node(agent_name, crear_nodo_agente(agent_name))
    graph.add_node("Verificador", verificador_matematico)
    graph.add_node("Preparar rechequeo", preparar_rechequeo)  # preliminary vote and what needs a second look
    graph.add_node("Micro-agente", revisar_problema)  # one per problem, in parallel
    graph.add_node("Juntar", juntar)  # applies what was accepted and re-checks the math

    # Edges
    graph.add_edge(START, "Leer PDF")
    graph.add_conditional_edges("Leer PDF", repartir_a_agentes, list(config.AGENTS_CONFIG))  # Send to every agent
    for agent_name in config.AGENTS_CONFIG:
        graph.add_edge(agent_name, "Verificador")
    graph.add_edge("Verificador", "Preparar rechequeo")

    # Nothing to review goes straight to Juntar. Otherwise, one Send to the micro-agent per problem
    graph.add_conditional_edges("Preparar rechequeo", repartir_problemas, ["Micro-agente", "Juntar"])
    graph.add_edge("Micro-agente", "Juntar")
    graph.add_edge("Juntar", END)

    return graph.compile()
```

## What the admin team sees

The "review app" opens in a fisrt menu where the employees can upload the invoices pdfs. Then the invoices are processed immediately and they appear as list. Invoices with more doubtful fields come first, and the counters show how many fields are 🔴 red and 🟡 yellow (both of them are doubtful values that have to be checked) and how many the reviewer agent already fixed (green ring).

![Invoice list for a month](images/app_list.png)

Opening an invoice shows the PDF on the left and the extracted fields on the right. Fields with a plain white background and no dot are 🟢 green: the system is very sure about them, so the admin team doesn't need to look at them. Only the 🟡 yellow and 🔴 red fields stand out, and those are the ones to check. This is the YPF debit note from the example below: the fields with a light green background and a green ring are the ones the reviewer agent fixed, so there is nothing left to check except choosing the accounting category.

![Invoice review screen](images/app_invoice.png)

Hovering over the "?" of a field shows what the reviewer changed and why, in its own words:

![The reviewer's reason for a change](images/app_reviewer_reason.png)

For comparison, this is the same invoice before the reviewer agent existed (v8), the way the admin team used to see it:

![The same invoice before the reviewer agent, with red and yellow fields](images/app_invoice_before.png)

- Fields with no dot (supplier, tax ID, number, date, type, currency, net total and total) are 🟢 green: the six agents agreed and the math checked out, so nobody needs to look at them.
- 🔴 "No gravado" (non-taxable) has a red dot: the agents were split, half said 214,870.55 and half said nothing.
- 🟡 The zeros and "Otros impuestos" (other taxes) have yellow dots: the agents agreed, but no math check could prove them.
- At the top, the app warns that the total doesn't add up, because the same amount was counted twice.

The person had to compare each yellow and red field with the PDF and either press ✓ to confirm it or type the right value; the invoice can't be marked as reviewed until every one of them is done. That was 11 fields for this invoice. With the reviewer agent, it's none.

## Where the data lives

Each month has its own folder, like the admin team's paper folders. Inside it, the data moves through five CSV files, each one written by a different part of the system:

```mermaid
flowchart LR
    AG["6 agents"] --> R[("resultados.csv<br/>every answer")]
    R --> V["vote"]
    V --> C[("consolidado.csv<br/>one answer per invoice")]
    C --> REV["reviewer agent<br/>fixes the almost-right ones"]
    REV --> CC[("consolidado_corregido.csv<br/>with the reviewer's fixes")]
    CC --> RV[("revisiones.csv<br/>corrections")]
    APP["review app"] <--> RV
    RV --> F[("final.csv<br/>for the accountant")]

    classDef db fill:#FFF8E1,stroke:#C79100,color:#1a1a1a
    class R,C,CC,RV,F db
```

| File | One row per | Written by | What it holds |
|---|---|---|---|
| `resultados.csv` | agent and invoice | the agents | The raw answer of each agent (6 rows per invoice). The reviewer's changes are saved here too, as one extra row. Rows are only added, never edited. |
| `consolidado.csv` | invoice | the vote | The winning value for each field from the six agents and the math checks, with its confidence and its color. Also saved as a color-coded `.xlsx` to look at in Excel. |
| `consolidado_corregido.csv` | invoice | the reviewer | The same rows with the reviewer's fixes applied, plus what each field said before and why it changed. Comparing the two files shows exactly what the reviewer did. |
| `revisiones.csv` | invoice | the review app | A copy of the corrected consolidated data where the admin team enters corrections. The original value is never overwritten (see below). |
| `final.csv` | reviewed invoice | the export step | Only invoices marked as reviewed, with the corrected values, in the format the accounting software imports. |

In `revisiones.csv` every field has three columns, so a correction never erases what the system said:

| `total` | `total_estado` | `total_dataentry` |
|---|---|---|
| 77726,54 (what the system read) | auto-aprobar 🟢 | empty, nobody changed it |
| 15200,00 | revisar 🟡 | 15250,00 (what the person typed) |

`final.csv` takes the typed value when there is one, and the system's value otherwise. Since both are kept, the corrections also show where the system fails, which I use to improve it.

There are also a few files shared by all months:

| File | What it's for |
|---|---|
| `facturas_procesadas.csv` | A fingerprint (hash) of every PDF already processed, so the same invoice is never loaded twice, even if someone drops it in another month. |
| `imputaciones_proveedores.csv` | The company's official supplier list. It gives the supplier name from the tax ID and suggests the accounting category for each invoice. |
| `rechequeo_conversaciones.jsonl` | The full conversation of the reviewer agent for each invoice, so every change it made can be audited. |

I used CSV files instead of a database on purpose: the admin team can open them in Excel, rows are only appended, and a file lock prevents two programs from writing at the same time.

## Step by step

### 1. Read the PDF

pdfplumber extracts the text. If the PDF is a scanned image, it goes through docTR OCR instead. The system also decodes the QR code and the barcode printed by ARCA (Argentina's tax agency), which contain the supplier's tax ID, the invoice type and the total. I treat them as a guide and not as the truth: sometimes the QR belongs to another document, so it can confirm a value but never fill one in.

### 2. Six agents in parallel

LangGraph sends each invoice to six LangChain agents at the same time. They use two different prompts and three temperatures, so their answers vary a little, like an ensemble in classical machine learning:

| | Temperature 0.0 | 0.1 | 0.2 |
|---|---|---|---|
| Prompt A | Agent 1 | Agent 2 | Agent 3 |
| Prompt B | Agent 4 | Agent 5 | Agent 6 |

Each agent has to answer by filling a fixed form (structured output with a Pydantic schema), so there is no free-text JSON to clean up. Amounts come back as text, exactly as printed (`"29.553,53"`). When the LLM converted the Argentine number format itself it made mistakes like `29.55353`, so that conversion is done by tested code.

### 3. Check the math

For each answer, code checks the invoice's own arithmetic. Each rule only confirms the fields it involves, so one bad field doesn't invalidate the rest:

| Rule | Fields it confirms |
|---|---|
| VAT of each rate = net amount × rate (21 %, 10.5 %, 27 %) | that net amount and that VAT |
| Net total = sum of net amounts + non-taxable amount | net total, non-taxable |
| Total = net + VAT + perceptions + other taxes (and equals the QR total, if confirmed) | total, perceptions, other taxes |

### 4. Vote

Every field ends up with one of three colors:

| | Meaning |
|---|---|
| 🟢 Green | Approved automatically, nobody needs to look at it |
| 🟡 Yellow | A person should check it |
| 🔴 Red | A person should check it more seriously (? |

Amounts and text fields get their color in different ways.

#### Amounts: a weighted score

Every value that at least one agent gave is a candidate, and each candidate gets a score (capped at 1):

```
score = 0.84 × (agents that gave this value / 6)
      + 0.16 × (agents that gave it AND whose math check passed / 6)
      + 1.00 × (it matches the total printed in the QR code)   [only for the total]
```

The winner is chosen in two steps. First, only values that passed the math check for at least one agent can win. Among those, the one with the highest score wins, and the QR is only used to confirm it. I added that first step after calibrating: choosing by score alone let 4 agents that agreed on a value that didn't add up beat 2 agents whose math was right, and that produced 5 wrong amounts in a month.

The score of the winner gives the color:

| Score | Color | Case | Calculation |
|---|---|---|---|
| 0.85 or more | 🟢 | All 6 agree, math passes for 1 | `(0.84 × 6/6) + (0.16 × 1/6) = 0.867` |
| | | All 6 agree, math passes for all 6 | `(0.84 × 6/6) + (0.16 × 6/6) = 1.000` |
| 0.70 to 0.85 | 🟡 | All 6 agree, no math passes | `(0.84 × 6/6) + (0.16 × 0/6) = 0.840` |
| | | 5 of 6 agree, no math passes | `(0.84 × 5/6) + (0.16 × 0/6) = 0.700` |
| | | 5 of 6 agree, math passes for all 5 | `(0.84 × 5/6) + (0.16 × 5/6) = 0.833` |
| Below 0.70 | 🔴 | Split: best case is 4 of 6, math passes for all 4 | `(0.84 × 4/6) + (0.16 × 4/6) = 0.667` |
| Total only | 🟢 | Matches the QR code, 1 agent, no math passes | `(0.84 × 1/6) + (0.16 × 0/6) + 1.00 = 1.140` |
| | | Matches the QR code, all 6 agree, all math passes | `(0.84 × 6/6) + (0.16 × 6/6) + 1.00 = 2.000` |

So agreement is what weighs the most, but agreement alone is not enough for green: the numbers have to add up for at least one agent.

#### Not every check proves the same thing

Some math checks are much stronger evidence than others, so two groups of fields have their own rule:

| Fields | Special rule | Why |
|---|---|---|
| Net amount and VAT of each rate | If 2 or more agents give the same value and net × rate = VAT passes for them, the field goes straight to 🟢 (score 1), whatever the other agents said. It doesn't apply if another agent passes with a different value. | It's very unlikely that a net amount times 21 % gives exactly the VAT by chance. |
| Tax perceptions and other taxes | Their math check weighs 0.02 instead of 0.16: all 6 agents must agree and the total must add up for at least 3 of them. | The total still adds up if one perception is put in another's place, so passing that check proves less. |

#### Text fields: agreement only

Supplier, tax ID, invoice number, date, type and currency have no math to check, so their color is the share of agents that agree: 6 of 6 is 🟢, 5 of 6 (0.83) is 🟡, and 4 of 6 or fewer is 🔴. Empty answers don't vote, but they lower the confidence. Tax IDs are normalized before voting, and the ones with a wrong check digit don't vote.

If the QR code was read, it works as a check: when the voted value matches the QR, the field is 🟢; when it doesn't, it can be 🟡 at most. The QR never fills in a field that no agent read, because sometimes it belongs to another document.

#### Rules learned from real errors

- `0 × 21 % = 0` always passes the check, so a zero net amount and VAT only count as checked if the whole invoice adds up. (An electricity bill had a 27 % VAT that all the agents skipped, and the zeros looked fine.)
- "Not on the invoice" is not the same as "unreadable". If an agent writes `-`, it's a real 0 and it votes. If it returns something that can't be read as an amount, that agent doesn't vote on that field.
- An agent that writes the company's own name or tax ID as the supplier (it happens when the supplier's name is only in a logo) loses its vote on that field.

#### Calibration

The weights (0.84, 0.16, 0.02) and the thresholds (0.85 and 0.70) were calibrated against the purchase ledger of real months. A script replays the stored answers of the agents with different weights and measures the result, so trying a new set of weights takes a couple of minutes instead of running the agents again.

### 5. Reviewer agent

Many invoices come out almost right, with one or two fields in yellow because of a simple mistake: an amount counted twice, a subtotal taken as the net amount, or a header that is only an image. Those used to go to a person anyway. Now a reviewer agent tries to fix them first.

1. Code groups the doubtful fields into "problems" (fields that share a math rule go together, because the rule doesn't say which of them is wrong). It also finds the supplier without AI, using the ARCA barcode or the supplier list. If there are more than two problems, the invoice goes to a person as it is.
2. The reviewer, a LangChain agent, receives the invoice text with line numbers, what each agent said and which rule failed. It investigates with four tools. The tools are plain code, so the AI never does the arithmetic:

   | Tool | What it does |
   |---|---|
   | `buscar_en_texto` (search text) | Finds an amount written in any format (`598,36` or `598.36`), or keywords, and returns the lines where it appears |
   | `buscar_combinacion` (find combination) | Finds 1, 2 or 3 amounts on the invoice that add up to the difference the math check reported |
   | `sumar_lineas` (sum lines) | Adds up all the amounts between two lines |
   | `validar` (validate) | Tries new values for its own fields (green fields are locked) and says which math rules now pass |

   It has to finish with a proposal (the values, the invoice lines that prove them, and a one-sentence reason for the person) or with "no changes", in at most 3 turns.
3. Code checks the proof: the cited lines must exist in the invoice, each amount must appear in one of them, and the math has to pass. If not, the reason is sent back to the agent so it can try again.
4. Code re-checks the whole invoice. A changed field only turns green if it is a correction, meaning a value one of the six agents had already given, or removing an amount that was extra. A new value nobody had proposed stays yellow for a person to confirm.

The reviewer can't change a green field or work on an invoice with many problems. That's why the number of wrong green fields didn't go up.

### 6. Review app and export

The admin team uses a Streamlit app organized by month. Each invoice opens with the PDF on the left and the fields on the right, colored by confidence. They only have to look at 🟡 yellow and 🔴 red fields. The app re-checks the math as they type and only lets them mark the invoice as reviewed when everything adds up. Fields fixed by the reviewer have a green ring, and hovering over them shows the previous value and the reason. Reviewed invoices are exported to `final.csv`, which the accounting software imports.

## Example: a YPF debit note

A real case from production: a debit note from YPF (Argentina's largest energy company) for a gas subsidy fund. The invoice number, the amounts and the customer were replaced with fictitious data; everything else happened exactly like this. This is the text read from the PDF:

```text
  1: NOTA DE DÉBITO 1002-00048152
  4: FECHA: 20/02/2026 HORA: 14:46:52
  5: YPF S.A.
  6: CUIT: 30-54668997-9
 10: SRES. METALANDES SRL IVA Responsable inscripto - 00 CUIT: 30-71589632-6
 18: CODIGO DESCRIPCION CANTIDAD UM RIESGO VALOR IMPORTE
 20: 2000417733 Fondo Fiduciario 18.938,000 11,3460213 214.870,55
 21: IMPORTE NETO: 214.870,55
 25: IVA INSCRIPTO: 0,00
 27: IVA PERCEPCION: 0,00
 28: IMPORTE ING. BRUTOS: 0,00
 31: TOTAL: ARS 214.870,55
```

All six agents read 214,870.55 correctly, but they put it in two places at once:

| Field | What the agents said | Result | Color |
|---|---|---|---|
| Net total | 6 of 6: 214,870.55 | 214,870.55 | 🟢 |
| Total (matches the QR) | 6 of 6: 214,870.55 | 214,870.55 | 🟢 |
| Non-taxable | 3 of 6: 214,870.55, 3 of 6: empty | 214,870.55 | 🔴 |
| Other taxes | 6 of 6: 214,870.55 | 214,870.55 | 🟡 |

The math check flagged it:

> total 214,870.55 ≠ 429,741.10 = net_total 214,870.55 + other_taxes 214,870.55. The sum has 214,870.55 too much: an amount may be counted twice.

Only two fields were in doubt, so the invoice went to the reviewer. This was its reasoning (translated from Spanish):

> The "Fondo Fiduciario" on line 20 is the net amount of the invoice; there is no separate value for other taxes. The extractors copied it into `otros_impuestos`, duplicating the total.

```mermaid
sequenceDiagram
    participant S as System
    participant R as Reviewer agent
    participant T as validate tool

    S->>R: Invoice text, the votes, and the error: 214,870.55 too much
    R->>T: Try non-taxable = 214,870.55 and other taxes = empty
    T-->>R: Both rules pass, and the total matches the QR
    R->>S: Proposal, with lines 20 and 21 as proof
    S->>S: Proof checked, whole invoice re-checked, fields turn green
```

Both values had already been given by some of the six agents, so they count as corrections and the fields turned 🟢 green. The invoice went from two fields to check to none, it matches the purchase ledger exactly, and the review took 2 model calls, about 6,900 tokens and 9 seconds on the local GPU. The person reviewing it sees the reason in the app.

## Design decisions

- **Several agents instead of one call.** When the agents disagree, that is a sign of doubt; when they agree and the math checks out, the value can be trusted.
- **The AI reads, code decides.** Arithmetic, number format conversion, tax ID check digits, the proof check and the final colors are all regular code with unit tests.
- **Structured output** instead of asking the model for JSON in the prompt and cleaning up the text.
- **Each math rule only confirms its own fields**, so one wrong field doesn't throw away an otherwise correct answer.
- **The QR code confirms values but never fills them in**, because sometimes it belongs to another document.
- **A reviewer with a small, limited job**: at most two problems, three turns, no touching green fields, proof required.
- **Every change is measured** against the real purchase ledger, and the vote weights are calibrated by replaying stored answers.
- **Local first, but not tied to one provider.** The same code can switch to cloud models (only providers that don't keep the data) to compare accuracy, cost and speed.

## Tech stack

| Area | Tools |
|---|---|
| Orchestration | LangGraph (state graph, parallel agents with `Send`) |
| Agents and tools | LangChain `create_agent`, `@tool`, structured output with Pydantic |
| Model | Qwen4-35B-A3B running locally (llama.cpp + llama-swap, RTX 5080); testing OpenRouter (Qwen, Gemini, DeepSeek, GPT) |
| Documents | pdfplumber, docTR OCR (PyTorch), ARCA QR and barcode decoding |
| Data | pandas, openpyxl (color-coded Excel), CSV in Argentine number format |
| Interface | Streamlit, used by several people over the office network |
| Quality | pytest (12 test suites), ruff, Playwright end-to-end tests, evaluation and calibration scripts against the purchase ledger |
| Operations | A folder watcher that processes each invoice as soon as it arrives, duplicate detection by hash, file locks |

## Evolution

| Version | What changed |
|---|---|
| v1 to v4 | First prototype: 8 cloud agents (Groq LLaMA and multimodal Gemini), OCR only when needed, a math validator. Everything in one 1,200-line script. |
| v5 and v6 | Switched to a local model. Split the code into modules with one job each. Structured output, field-by-field voting, the review app and the export for the accountant. |
| v7 | Automatic processing: each invoice is processed as soon as it's dropped in the folder, and the app shows it as "processing". |
| v8 | Organized by month, like the admin team's own folders. Several people can work at once, each in their own month. |
| v9 | Reviewer agent with tools, and supplier lookup from the ARCA barcode. 55 % more invoices need no human review. |
| v10 (testing) | A different model per agent, local or in the cloud through OpenRouter, to compare them against the local Qwen. |

## About

I designed and built the whole system: the architecture, the agents, the math checks and the vote, the evaluation, and the review app, for a real accounts-payable workflow. The source code is private, but I'm happy to walk through it in an interview.

## License

© 2026 Bonvecchiato SRL. Released under the [PolyForm Noncommercial License 1.0.0](LICENSE.md): you may view, study and use this work for **noncommercial** purposes only. Any commercial use requires a separate license from Bonvecchiato SRL.
