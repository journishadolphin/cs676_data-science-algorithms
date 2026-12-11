# Project 3 — AlertLens: Clustering Production Alerts to Cut Alert Noise

**CS676 Algorithms for Data Science · Pace University · Fall 2026 · Journisha Dolphin**

> **Status: proposal (Submission 1).** Initial work is in `baseline_clustering.py` and `results/`.
> The final submission is due Dec 18, 2026.

---

## 1. Description

On-call engineers receive far more alerts than they can read. Most of that volume is
the same few problems repeating: one failing disk, one bad deploy, or one flaky network
link can produce hundreds of near-identical messages that differ only in a node name,
an ID, or a timestamp. The engineer has to work out by hand that 300 alerts are really
one incident.

**AlertLens** takes a stream of raw, unlabelled log and alert messages and:

1. **groups** them into recurring problem types with unsupervised clustering;
2. **ranks** the groups by volume and severity, so the noisiest problem is at the top;
3. **explains** each group in plain English with an LLM: what the problem is, how often
   it fires, and a suggested first troubleshooting step.

The result is a short triage view, "these 2,000 alerts are 40 problems, and here are
the 5 that matter", in place of a wall of raw text.

### Why I chose this project

I work as a Site Reliability Engineer, and much of my day is production incident
triage across Splunk and Dynatrace alerts. Reducing alert noise is a real problem I
deal with. The project also builds directly on this course. Homework 5 implemented
K-means from scratch and showed that one run can land on a bad answer, and that
inertia plus restarts is how you detect it. Projects 1 and 2 covered putting LLMs to
work in an application. This project combines both on real-world data.

All data used is **public** (see below). No employer data is used.

## 2. Objectives

1. **Represent** unstructured log messages as numeric features. First, mask the parts
   that vary between occurrences of the same problem (numbers, hex addresses, IPs,
   block IDs, file paths). Then vectorize the result.
2. **Cluster** the messages with K-means, and choose *k* with care: an elbow plot,
   silhouette score, and multiple random restarts (`n_init`).
3. **Validate** the clusters against ground truth. Loghub publishes the true log
   template for every line, so the clusters can be scored with purity and adjusted
   Rand index (ARI). The templates are used for scoring only, never for fitting.
4. **Compare** representations: TF-IDF vs. sentence embeddings, and K-means vs. one
   alternative (agglomerative clustering or DBSCAN).
5. **Summarize** each cluster with an LLM: a name, a one-line explanation, a severity
   reading, and a suggested first step.
6. **Present** it all in a small Streamlit app: upload a log file and get the ranked
   problem list.

## 3. Data

[Loghub](https://github.com/logpai/loghub) is a public collection of system logs
widely used in log-analysis research. I start with its labelled 2,000-line samples:

| Dataset | System | Lines | True templates | Notes |
| --- | --- | --- | --- | --- |
| **BGL** | BlueGene/L supercomputer | 2,000 | 120 | Mix of INFO / FATAL / ERROR; includes alert labels |
| **HDFS** | Hadoop distributed file system | 2,000 | 14 | Very regular; an easy sanity check |

If time allows, I will add a third system (e.g. OpenStack or Thunderbird) to test how
well the pipeline generalizes.

## 4. Planned approach and technologies

```
raw log lines
   └─► masking (regex: numbers, hex, IPs, block ids, file paths)
         └─► vectorize (TF-IDF  |  sentence-transformers embeddings)
               └─► K-means, k chosen by elbow + silhouette, n_init restarts
                     └─► rank clusters (volume × severity)
                           └─► LLM summary per cluster (representative samples in, summary out)
                                 └─► Streamlit triage view
```

| Piece | Tools |
| --- | --- |
| Data handling | Python, pandas, regex |
| Features | scikit-learn `TfidfVectorizer`; `sentence-transformers` (e.g. all-MiniLM-L6-v2) |
| Clustering | scikit-learn `KMeans` (checked against my own numpy K-means from Homework 5), plus one alternative algorithm |
| Evaluation | silhouette, purity, adjusted Rand index; inertia/elbow |
| Summaries | OpenAI-compatible LLM API (same setup as Projects 1 and 2) |
| Interface | Streamlit |

## 5. Initial work (done)

`baseline_clustering.py` already runs the pipeline up to the clustering stage. It
masks the variable tokens, builds TF-IDF vectors, sweeps K-means over a range of *k*
with 10 restarts each, and scores every *k* against the true templates.

```bash
pip install -r requirements.txt
python baseline_clustering.py                      # BGL sweep
python baseline_clustering.py --dataset HDFS --k-max 30
python baseline_clustering.py --k 60               # print the clusters for one k
```

**First results** (full tables in `results/*.csv`, plots in `results/*.png`):

| Dataset | k | Silhouette | Purity | ARI |
| --- | --- | --- | --- | --- |
| HDFS | 10 | 0.982 | 0.996 | **0.996** |
| BGL | 20 | 0.819 | 0.836 | 0.973 |
| BGL | 50 | 0.899 | 0.930 | **0.993** |
| BGL | 140 | 0.962 | 0.991 | 0.991 |

What this already shows:

- **HDFS is nearly solved by the baseline.** Ten clusters recover its 14 templates
  almost perfectly. It is a useful sanity check but not a challenge.
- **On BGL, silhouette alone picks *k* too high.** Silhouette keeps rising all the way
  to *k* = 140, but agreement with the true templates (ARI) peaks near *k* = 50. A
  triage tool that returns 140 "problems" for 2,000 lines has not reduced much noise.
  Choosing *k* is therefore the central question of the project, the same lesson as
  Homework 5.
- **Masking matters.** The same BGL failure ("ciod: Error loading … invalid or missing
  program image") is split across several clusters because each message contains a
  different file path. Masking paths is the first improvement to make.

## 6. Plan to the final submission (Dec 18)

| When | Work |
| --- | --- |
| Dec 11–12 | Proposal + baseline (this). Add path masking; re-run sweeps. |
| Dec 13–14 | Sentence-embedding features; compare with TF-IDF; add one alternative clustering algorithm. Settle a rule for choosing *k*. |
| Dec 15–16 | Cluster ranking (volume × severity) and LLM summaries for each cluster. |
| Dec 17 | Streamlit app; run on a third Loghub system. |
| Dec 18 | Final README: results, conclusions, reflection. Submit. |

## 7. Expected outcomes

- A working, reproducible pipeline and Streamlit app that turns a raw log file into a
  ranked list of problem clusters with plain-English summaries.
- A quantitative comparison (purity / ARI / silhouette) of TF-IDF vs. embeddings and
  of K-means vs. one alternative, on at least two Loghub systems.
- A **noise-reduction figure**: N raw lines → k actionable problem groups.
- A written reflection on choosing *k* without labels, sensitivity to initialization,
  and where LLM summaries help or mislead.

**Success criteria:** ARI ≥ 0.95 on BGL at a *k* chosen *without* using the true
templates, and LLM summaries that correctly name the problem for the top 10 clusters
(checked by hand).

## 8. Risks

- **Choosing *k* without labels may not land near the best *k*.** Fallback: report the
  gap honestly and let the app adjust *k* with a slider.
- **LLM summaries may invent causes.** Mitigation: show the summary next to raw sample
  lines from the cluster, and ask the model to say "unknown" when the samples don't
  support a cause.
- **Embeddings may not beat TF-IDF on templated logs.** That is a valid result, and it
  will be reported either way.

## Repository layout

```
Project3/
├── README.md                  <- this proposal (becomes the final report)
├── baseline_clustering.py     <- initial work: masking + TF-IDF + K-means sweep
├── requirements.txt
├── data/                      <- Loghub BGL and HDFS 2k samples (structured CSV)
└── results/                   <- k-sweep tables and plots
```
