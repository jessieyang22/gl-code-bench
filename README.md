# gl-code-bench

How far can vendor history take GL coding on real accounts payable lines, and where does it stop?

This is a small, reproducible benchmark built on 908,318 real invoice lines that the City and County of San Francisco paid between July 2024 and December 2026. The task is the one an AP clerk does on every invoice. Given the vendor, the department that got the invoice, and the PO number (or none), pick the GL account the line was booked to.

## Why this exists

[Clerked](https://clerked.ai) (YC F25, San Francisco, founders Evan Meyer and Sunjeet Chugh) builds AI clerks that work inside the ERP to read AP invoices, three-way match them, code each line, and resolve exceptions ([YC profile](https://www.ycombinator.com/companies/clerked)). Their site reports customer coding accuracy figures between 95.2% and 98.2%. Public AP data with real GL labels is rare, so a fixed public test set is useful for checking what a "dumb" baseline gets before any AI touches the invoice. This repo is that baseline and test set. It is independent work and does not use or test Clerked's product.

## Data

- Source: [SF Controller, Vendor Payments (Vouchers)](https://data.sfgov.org/d/n9pm-xkyq), DataSF dataset `n9pm-xkyq`, licensed under the [Open Data Commons PDDL](http://opendatacommons.org/licenses/pddl/1.0/) (public domain). The Controller removes payments to employees and individuals before publishing.
- Pulled December 13, 2026 for fiscal years 2025, 2026, and 2027 to date (1,255,385 rows). `python3 src/fetch.py 2025 2026 2027` downloads it again. Raw CSVs are not committed.
- Each row is one voucher line with vendor, department, PO number (or "Direct Payments"), and the full chart of accounts (character, object, sub-object).
- Scope. Only lines with a positive amount in the three vendor-invoice expense characters are kept (materials and supplies, non-personnel services, capital outlay). Refunds, aid payments, tax remittances, and debt service are not invoices and are dropped. This leaves 233 GL accounts (sub-objects) in training.
- Split. Train on FY2025 and FY2026 (July 2024 to June 2026, 757,844 lines). Test on FY2027 to date (July 2026 onward, 150,474 lines). Every method sees only training rows.

## Methods

| # | Method | What it uses |
|---|---|---|
| 1 | Global majority | Nothing |
| 2 | Department majority | Department |
| 3 | Vendor majority | Normalized vendor name, backs off to department |
| 4 | Vendor + department majority | Backs off to vendor, then department |
| 5 | PO history first | Same PO seen in training, else method 4 |
| 6 | Method 5 + name model | Adds a char n-gram logistic model on vendor name and department for vendors never seen before |

Each prediction carries a confidence (the share of that key's training lines that went to the winning account, or the model probability). That supports a routing test. Auto-post the most confident lines first and stop where running accuracy falls below a target.

## Results (FY2027 test, 150,474 invoice lines)

| Method | Line accuracy | Dollar accuracy |
|---|---|---|
| 1 Global majority | 15.5% | 2.3% |
| 2 Department majority | 32.6% | 10.5% |
| 3 Vendor majority | 70.8% | 81.3% |
| 4 Vendor + department | 76.9% | 87.2% |
| 5 PO history, then 4 | 77.1% | 88.1% |
| 6 Method 5 + name model | 77.1% | 88.2% |

At the coarser object level (one level up the chart of accounts), method 6 gets 85.6% of lines and 93.6% of dollars.

**The ceiling.** Even an oracle that knew FY2027's own majority account for each vendor and department pair would get only 81.2% of lines right. In training data the same ceiling is 78.2%, and adding program and fund to the key lifts it only to 80.6%. About one line in five cannot be coded from the header at all. You have to read the line.

**Where it breaks, by segment (method 6)**

| Segment | Share of lines | Line accuracy | Dollar accuracy |
|---|---|---|---|
| PO line, PO seen before | 4.0% | 95.8% | 98.9% |
| Non-PO, vendor always used 1 account | 2.8% | 97.6% | 99.0% |
| Non-PO, vendor used 2+ accounts | 5.1% | 85.8% | 95.6% |
| PO line, new PO, known vendor | 87.5% | 75.5% | 87.3% |
| Non-PO, new vendor | 0.2% | 56.9% | 21.3% |
| PO line, new PO, new vendor | 0.4% | 22.3% | 19.4% |

New vendors are rare (0.6% of lines). The volume problem is known vendors who sell many kinds of things.

**The biggest misses are one pattern.** Seven of the eight largest confusion pairs are lines predicted as "Other Hosp, Clinics & Lab Supply" (544990) that were really medical supplies, pharmaceuticals, minor medical equipment, office supplies, safety supplies, other materials, or sales and use tax. A broad medical distributor's lines split across many accounts, and vendor history can only ever pick one. Sales and use tax lines (552115) alone are 2,760 test lines and 6.6% of all misses. They sit on the same voucher as the item lines and need line-level reading to separate.

**Routing.** Sorting by confidence, the baseline can auto-post 53.8% of lines (62.9% of dollars) and still be 97% accurate. At 95% it can auto-post 64.1% of lines. No slice of meaningful size reaches 99%. The other lines are the exceptions an AI clerk has to read.

**Robustness.** On an older split (train FY2025, test FY2026, 370,827 lines) method 5 gets 74.1% of lines and 84.9% of dollars, so the result is stable across years. Including all payment lines (refunds, aid, tax) drops method 5 to 75.0% of lines and 60.0% of dollars.

Full numbers are in `results/results.json`.

## How a coding agent could use this

- As a floor. Any AI coder on similar data should beat 77% of lines and 88% of dollars, since that is what a lookup table gets.
- As a split. The 81% oracle ceiling marks the lines where reading the invoice is the only way to code it. Scoring an agent only on those lines shows what the AI adds beyond history.
- As a routing check. The 97% at 53.8% coverage curve is a target for how much a clerk should auto-post before handing lines to a person.

## Run it

```bash
pip install -r requirements.txt
python3 src/fetch.py 2025 2026 2027   # about 1.26M rows from DataSF
python3 src/bench.py                  # about 4 minutes, writes results/results.json
python3 -m pytest -q tests
```

## Limits

- The data has no invoice text, line descriptions, or amounts per item beyond the paid amount, so this measures header-only coding. A real AI clerk reads more than this, which is the point of the ceiling.
- The scope filter keeps lines whose true account falls in three expense characters. That narrows the label space slightly in the baseline's favor.
- One public-sector buyer. A city's chart of accounts is wider and more granular than most midsize companies', so accuracy levels will differ elsewhere. The shape (history caps out, the tail is line-level) is what should carry over.
- FY2027 is partial (July through early December 2026).
