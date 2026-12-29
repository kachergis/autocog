# Model and experiment similarity: draft text

Draft for co-authors. Figure and section numbers are placeholders (X, SX). Teams are numbered as in Figure 6. All numbers use the corrected Study 2 session assignments.

## Main text

> **AutoCog reached a model close to those of two research teams through different experiments.** We compared the final models and the experiments of AutoCog's Study 2 run with those of the five research teams (Figure X). After fitting every model to the pooled choices from all 354 experiments, the predictions of Diminishing Returns WADD were closest to the final models of Team 4 (root-mean-square difference in predicted choice proportion, 0.05) and Team 1 (0.07), and further from those of Teams 3, 2 and 5 (0.12, 0.20 and 0.29). AutoCog's ten experiments differed more from one another, and from other teams' experiments, than those of any research team in terms of which final models they separated. This held when we thinned the teams' experiments to the size of AutoCog's (Figure X C). It reflects a single AutoCog run and does not show that its experiments were more informative (SI Section SX).

## Figure caption

> **Figure X. Similarity of models and experiments between AutoCog and five research teams.** (**A**) Models placed by the difference between their predicted choice proportions across all 354 experiments, after fitting each to the pooled choices. Arrows show AutoCog's revisions from its two seeds, Take-the-Best (TTB) and Tallying, to its two final models. Its three intermediate models lie beneath Diminishing Returns WADD. (**B**) Experiments placed by which of the six final models they separate. Numbers give AutoCog's cycle. (**C**) Mean distance between a team's own experiments (left) and from each experiment to the nearest one run by another research team (right), in the space of B. Filled markers compare experiments of equal size, with the research teams' option pairs thinned at random to match AutoCog's 6 to 10 pairs per experiment. Lines show the central 95% of 1,000 random thinnings. Open markers show the full designs. Scale bars give distances in the units of each map. The maps are two-dimensional approximations (78% and 77% of the variance; Kruskal stress 0.22 and 0.20), and the text reports the original distances.

## Supplementary Information

### SX.1 Data and models

We analysed the 354 experiments with data from AutoCog's Study 2 run (10 experiments, 218 sessions, 20,544 choices) and from the five research teams (344 experiments, 761 sessions, 71,946 choices). All used the cardinal-cue task. AutoCog's sessions follow the corrected experiment assignments. The models were the six final models, one per team, and AutoCog's two seeds and intermediate models.

We fitted each model by maximum likelihood to the pooled choices, starting from 100 random draws within the declared parameter ranges and refining the best two with Nelder–Mead. Parameters given as a discrete set were averaged over. The final models of Teams 2 and 5 have no free parameters and were used as submitted.

This analysis describes similarity. Figure 6 reports the registered test of predictive performance on held-out choices.

### SX.2 Distance between models

The distance between two models is the root-mean-square difference in their predicted probability of choosing option B. We averaged squared differences over option pairs within an experiment, then over experiments within a team, then over teams, so that every team counts equally.

**Table SX. Distance between final models, and fit to the pooled choices.**

| | AutoCog | Team 1 | Team 2 | Team 3 | Team 4 | Team 5 | NLL per choice |
|---|---|---|---|---|---|---|---|
| AutoCog | – | 0.07 | 0.20 | 0.12 | 0.05 | 0.29 | 0.592 |
| Team 1 | 0.07 | – | 0.21 | 0.15 | 0.08 | 0.29 | 0.610 |
| Team 2 | 0.20 | 0.21 | – | 0.20 | 0.19 | 0.42 | 0.675 |
| Team 3 | 0.12 | 0.15 | 0.20 | – | 0.13 | 0.28 | 0.615 |
| Team 4 | 0.05 | 0.08 | 0.19 | 0.13 | – | 0.31 | 0.597 |
| Team 5 | 0.29 | 0.29 | 0.42 | 0.28 | 0.31 | – | 3.239 |

NLL, negative log likelihood (chance, 0.693; lower is better). Team 5's model makes near-deterministic predictions without a lapse rate. Adding a fitted lapse rate brings its NLL to 0.613.

Three points qualify the map of models:

- **Fitting brings models together.** Models fitted to the same choices tend to agree. When we instead averaged predictions over each model's declared parameter ranges, AutoCog's model was still closest to Team 1's (0.10), but its distance to Team 4's rose to 0.21. The two sets of distances correlated across the 13 models (Mantel *r* = 0.73, *p* = 0.001).
- **The pooled fit does not separate AutoCog's WADD variants.** WADD, the first replacement for Take-the-Best, had an NLL of 0.5923 and Diminishing Returns WADD 0.5918. Their predictions differed by 0.02. The evidence for diminishing returns comes from the preregistered study, not from this analysis.
- **Fits are in-sample** and include the choices from AutoCog's own experiments.

### SX.3 Distance between experiments

We describe an experiment by how well it separates each pair of final models: the mean absolute difference in their predicted choice proportions over its option pairs. Six final models give 15 such values. The distance between two experiments is the Euclidean distance between these profiles. We used one model per team so that no team's intermediate models shape the space.

For each team we report the mean distance between its own experiments and the mean distance from each experiment to the nearest experiment of another research team. AutoCog's experiments never serve as the neighbour, so every team is compared with human-designed experiments.

**Control for experiment size.** AutoCog's experiments had 6 to 10 distinct option pairs, against a median of 32 to 96 for the research teams. A profile averaged over few pairs is noisier, which alone would push small experiments apart. We therefore thinned every research-team experiment at random to a size drawn from AutoCog's experiments and recomputed both measures, 1,000 times.

**Table SY. Experiment distances at matched size, mean [central 95% of thinnings].**

| | Experiments | Within team | To nearest other team |
|---|---|---|---|
| AutoCog | 10 | 0.41 | 0.17 [0.15, 0.18] |
| Team 1 | 10 | 0.20 [0.16, 0.25] | 0.06 [0.05, 0.07] |
| Team 2 | 9 | 0.21 [0.17, 0.27] | 0.06 [0.05, 0.07] |
| Team 3 | 7 | 0.28 [0.22, 0.34] | 0.11 [0.09, 0.13] |
| Team 4 | 81 | 0.21 [0.19, 0.22] | 0.06 [0.06, 0.07] |
| Team 5 | 237 | 0.20 [0.19, 0.21] | 0.07 [0.07, 0.08] |

The intervals reflect the random thinning only. They do not describe uncertainty about which experiments a team, or another AutoCog run, would have designed.

**Choice of models.** AutoCog had the highest value on both measures under every definition of the space we tried (300 thinnings each). Its margin in spread over Team 3 was uncertain in two of them.

| Models defining the space | AutoCog within | Highest research team within | AutoCog nearest | Highest research team nearest |
|---|---|---|---|---|
| Six final models (main text) | 0.41 | 0.28 [0.23, 0.34] | 0.17 | 0.11 [0.09, 0.14] |
| Research teams' final models only | 0.36 | 0.25 [0.20, 0.31] | 0.14 | 0.10 [0.08, 0.12] |
| Final models without Team 5's | 0.22 | 0.18 [0.14, 0.23] | 0.09 | 0.06 [0.05, 0.07] |
| Final models plus AutoCog's seeds | 0.60 | 0.42 [0.35, 0.48] | 0.32 | 0.21 [0.19, 0.24] |
| Six final models, designs with 4–5 experts only | 0.41 | 0.28 [0.13, 0.44] | 0.21 | 0.11 [0.07, 0.15] |

Team 3 is the highest research team in every row.

### SX.4 A comparison that uses no model

The distances above depend on the models chosen. We repeated the comparison using only the trials each experiment showed (Figure SX).

We represent a trial by its cues, each described by its validity, the rating difference between the options and their mean rating, with ratings divided by the top of the scale. We add every pair of cues, which records whether they agree or conflict. A Gaussian kernel (width 0.5) compares two trials and is unchanged when the options swap sides. The distance between experiments is the maximum mean discrepancy between their sets of trials.

Following Dubova et al. (2026), we also scored each experiment on **diversity**, the mean distance between its own trials, and **representativeness**, the mean log similarity of its trials to randomly generated ones. Both are expressed relative to random designs with the same number of experts and pairs and the same rating scale, then ranked across experiments. The ranking also includes the 783 experiments from the recovery runs in Section SX.5.

- **AutoCog's trials were about as varied as random ones** (mean diversity rank 0.61, 95% CI 0.39–0.84; random designs 0.58) and as representative (0.50, 0.26–0.75; random 0.57). The research teams' mean diversity ranks ranged from 0.19 to 0.60.
- **Its experiments were still furthest from the research teams'** (0.17, against 0.08–0.13 at matched size). Its lead in spread was small (0.35, against 0.20–0.32).

AutoCog's experiments therefore stand apart mainly in which models they separate, and much less in how varied their trials are.

> **Figure SX. Experiments compared by the trials they show.** (**A**) Mean diversity and representativeness ranks of each team's experiments. Lines show 95% confidence intervals across experiments and dashed lines the mean of matched random designs. (**B**) Experiments placed by the similarity of their trials (83% of the variance; Kruskal stress 0.17). (**C**) As Figure X C, in the space of B.

### SX.5 Models and experiments from other LLMs

We placed the output of 37 runs with five LLMs in the same two spaces (Figure SY). Thirty-six were recovery runs, in which AutoCog searched for a synthetic target model (single cue, anti-majority or take-the-worst). The other was the Study 1 run on human data. None used the research teams' data or the cardinal-cue task: all their experiments had binary cues. The comparison therefore asks how far models and experiments built for one task resemble those built for another. It does not rank the LLMs.

**Models.** We fitted the two final models of each run (74 in all) to the pooled choices from the 354 experiments.

**Table SZ. Models from the 37 runs, fitted to the pooled choices.**

| LLM | Runs | Models | Distance to nearest team's final model | NLL per choice | Worse than chance | Free parameters |
|---|---|---|---|---|---|---|
| Gemini 3.1 Pro | 10 | 20 | 0.14 | 0.643 | 3 | 4.5 |
| Opus 5 | 6 | 12 | 0.22 | 0.719 | 7 | 10 |
| GPT-5.6 | 9 | 18 | 0.21 | 0.699 | 11 | 19.5 |
| DeepSeek V4 Pro | 6 | 12 | 0.19 | 0.773 | 8 | 23.5 |
| GLM-5.3 | 6 | 12 | 0.21 | 0.726 | 8 | 10 |

Distance, NLL and free parameters are medians. The six final models include AutoCog's, which was also built with Gemini 3.1 Pro.

- **Half of the models (37 of 74) predicted the choices worse than chance** (NLL above 0.693).
- **Eight came within 0.10 of a team's final model**, seven from Gemini 3.1 Pro and one from DeepSeek V4 Pro. The best-fitting one had an NLL of 0.591, against 0.592 for Diminishing Returns WADD.
- **These fits were less thorough** than those in Section SX.1: 30 random draws, then one Nelder–Mead refinement of at most 300 iterations. Their NLLs are upper bounds, and models with many parameters may be understated most. Across the 74 models, NLL correlated only weakly with the number of free parameters (Spearman *ρ* = 0.22, *p* = 0.057).

**Experiments.** The runs proposed 783 experiments. In the space of six final models, each was at least 0.11 from the nearest research-team experiment (median 0.30; by LLM, 0.27 to 0.37). For comparison, a research team's experiments were on average 0.03 to 0.12 from the nearest one of another research team. These distances use full designs without matching for size, and the runs' designs were smaller (median 7 to 24 option pairs, by LLM).

AutoCog's Study 2 experiments were closer to the runs' than the research teams' were: for 757 of the 783, the nearest experiment of any team was one of AutoCog's. One experiment from its fourth cycle accounted for 540 of these. The options in all eight of its pairs had equal rating totals, so equal weighting predicts indifference throughout.

The difference in cue format probably explains much of the separation, but we did not test this.

> **Figure SY. Models and experiments from runs with five LLMs.** (**A**) The two final models of each run, beside the final models of AutoCog's Study 2 run and the five research teams, placed as in Figure X A (60% of the variance; Kruskal stress 0.34). (**B**) The 783 experiments the runs proposed, beside the 354 experiments of Study 2 and the research teams, placed as in Figure X B (93% of the variance; Kruskal stress 0.08). Colour shows the LLM and shape the run's target. The model map is a loose approximation, and the text reports the original distances.
