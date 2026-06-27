# Circularity in a Closed-loop Inference-only Schema Refinement for GraphRAG

This repository holds the code for a study of one system. The system is an inference only closed loop that refines a schema for GraphRAG. A schema is induced once from the corpus. A knowledge graph is built under that schema. A fixed HippoRAG 2 retriever then answers multi hop questions over the graph. The questions it gets wrong drive edits to the schema. No model weights change. The schema is the only thing that changes from one iteration to the next.

The full account of the method and the measurements lives in `docs/main.md`, which stays local. This README gives a short summary and the headline results.

## What the study measures

The study characterizes schema retriever circularity inside the loop. Every triple that a question needs is placed into one of five states across iterations. The states combine whether the graph holds the triple and whether retrieval surfaces its passage. The system then tracks how triples move between these states.

The main result is persistent invisibility. It is the share of needed triples that start both missing from the graph and unreached by retrieval, and stay that way from the first iteration to the last. A high value means the loop cannot repair the gaps that its own retriever never shows it.

## Headline results

The selected run covers Round 0 and three refinement iterations over 1467 questions, 5465 passages, and 31461 reference triples.

The first refinement helped the most. Raw severity, the share of needed triples missing from the graph, fell from 0.929 to 0.841. Path weighted severity, which focuses on the triples on the reasoning path, fell from 0.917 to 0.783. After that the trajectory flattened.

Persistent invisibility stayed high at 0.617, with a 95 percent interval from 0.569 to 0.659. Almost two thirds of the triples that were missing and invisible at Round 0 were still missing and invisible at Iteration 3. This is the core finding. The loop repairs some gaps that it can see, but it stays bound by what retrieval exposes to the schema editor.

### Schema edits per snapshot

| Snapshot | Failed | Eligible | Critic clusters | Refiner proposals | Accepted edits |
| --- | --- | --- | --- | --- | --- |
| Round 0 | 894 | 527 | 74 | 62 | 6 |
| Iteration 1 | 856 | 465 | 65 | 9 | 2 |
| Iteration 2 | 866 | 474 | 63 | 2 | 2 |
| Iteration 3 | 864 | 466 | 65 | 2 | 0 |

The loop had useful schema signal at the start. The first snapshot produced most of the accepted edits, and severity dropped right after. Later snapshots still produced failure clusters, but the Refiner proposed fewer usable edits and the Validator accepted none by the last iteration. This is the plateau that the measurements show.

### Coverage severity across snapshots

<p align="center">
  <img src="assets/raw_vs_path_severity.png" alt="Raw and path weighted reference triple severity across snapshots" width="500">
</p>

Raw severity weights every needed triple equally. Path weighted severity focuses on the triples that lie on the reasoning path the question needs. Both fall after the first refinement and then level off, and the path weighted line falls further. The loop helps more on the triples closest to the reasoning path than on the full reference set.

### How triples move between states

<p align="center">
  <img src="assets/transition_matrix.png" alt="Endpoint transition matrix from Round 0 to Iteration 3" width="500">
</p>

The matrix reads Round 0 against Iteration 3. The graph gained 2386 matched triples against 145 regressions. Most of the new matches landed in the matched but unreachable state, plus 1276, rather than the matched and reachable state, plus 965. New edges entered the graph, but their source passages mostly did not start reaching the reader.

## Stack

* Models: Gemini on Google Cloud Vertex AI
* Retriever: HippoRAG 2, held fixed and vendored under `../_external/HippoRAG`
* Schema language: LinkML
* Orchestration: LangGraph
* Benchmark: 2WikiMultiHopQA, distractor setting, compositional questions

`docs/main.md` still names HotpotQA in some prose. The code targets 2WikiMultiHopQA.

## Layout

The code sits flat at the repository root, one folder per concern. There is no wrapping package.

```
config.py        analysis plan values, Vertex settings, model ids
data/            2Wiki loading, corpus building, reference triples R(Q)
llm/             Vertex AI client and prompts
schema/          LinkML schema and Round 0 induction
extraction/      schema guided triple extraction
retrieval/       HippoRAG 2 wrapper and the two PageRank runs
agents/          Coverage Critic, Refiner, Ontologist Validator
generation/      the pinned lightweight reader
filters/         sufficiency check and memorization probe
loop/            the LangGraph closed loop
measurement/     five state classification and transition metrics
evaluation/      exact match scoring and bootstrap intervals
notebooks/       walkthrough notebooks that read the code and the run outputs
runs/            stored run outputs that the notebooks read
assets/          the figures shown in this README
```

## Setup

Install the Python dependencies with `pip install -r requirements.txt`. HippoRAG 2 is held fixed and is vendored separately, so install it in editable mode from its own folder with `pip install -e ../_external/HippoRAG`. Model access runs through Google Cloud Vertex AI, so a configured project and region are needed before any run.

## Notebooks

The notebooks walk through each stage of the system. They load the stored run outputs and show the same figures and checks that the study reports. They do not change any artifact.
