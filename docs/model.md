# Resource-aware composition of robot skills

This project separates an exact model of physical skill composition from its finite-data approximation. A handoff state space is an **interface object**; a skill's stochastic transition-and-cost kernel is a **Kleisli morphism**. Choosing implementations using estimated kernels is an empirical design procedure, not a proof that the simulator satisfies the approximation.

## States, resources, and failure

Let $X,Y,Z$ be standard Borel spaces of sufficient execution states. State includes relevant object and robot physics, controller state, observation history, task pointer, and native counters. When necessary, include history itself. The resource monoid is

$$
\mathcal R=\mathbb N_0\times\mathbb R_{\ge0},\qquad
(t,c)+(t',c')=(t+t',c+c').
$$

$T$ counts control transitions; $C$ accumulates the evaluator's native robot-contact force metric. It is not energy, damage, or a safety certificate. Raw physics initialization steps are accounted separately.

A fixed implementation and execution rule define

$$
K:X\longrightarrow\mathcal P\bigl(\mathcal R\times(\{\bot\}\sqcup Y)\bigr).
$$

Here $\bot$ denotes absorbing failure. Resources lie **outside** the success/failure alternative: failure after 100 steps must retain those 100 steps. General kernels need probability measures, not only finitely supported distributions; empirical kernels happen to have finite support.

## Composition and its laws

Given $L:Y\to\mathcal P(\mathcal R\times(\{\bot\}\sqcup Z))$, composition passes the actual successful handoff to $L$, adds costs, and stops on failure. For finite empirical supports and successful $z$,

$$
(L\star K)(c,z\mid x)
=\sum_y\;\sum_{a+b=c}K(a,y\mid x)L(b,z\mid y).
$$

The sum over **all resource splits** is essential. The failure mass is

$$
(L\star K)(c,\bot\mid x)=K(c,\bot\mid x)
+\sum_y\;\sum_{a+b=c}K(a,y\mid x)L(b,\bot\mid y).
$$

For continuous resources or states, replace these sums by kernel integration and pushforward under $(a,b)\mapsto a+b$. The identity is $\eta_X(x)=\delta_{(0,x)}$. Associativity follows because both parenthesizations integrate the same successful paths, retain the same first-failure costs, and use associative addition; nonnegative kernel integrals permit Tonelli's theorem. This gives the resource-and-absorbing-failure probability monad. Commutative cost addition does not make skill order interchangeable.

## Functionality, orders, and selection

For initial distribution $\mu$, acceptable terminal set $G$, and resource budget $r=(D,C_{\max})$, define the same-execution joint probability

$$
q_K(r;\mu,G)=\Pr_{\mu,K}\{Y\in G,\ T\le D,\ C\le C_{\max}\}.
$$

Failures remain in the denominator. Separate success rates, mean times, or marginal resource quantiles cannot replace this joint event.

A functionality is $f=(G,p)$, ordered by

$$
(G_1,p_1)\preceq_F(G_2,p_2)
\iff G_2\subseteq G_1\ \text{and}\ p_1\le p_2.
$$

Stronger requirements allow fewer terminal states or demand higher probability. Resources have the componentwise order. Consequently $d_K(f,r)=\mathbf1\{q_K(r;\mu,G)\ge p\}$ is antitone in functionality requirements and monotone in resources, for fixed $K,\mu$, and execution rules. Changing the rollout timeout with the query changes $K$ and needs separate treatment.

A catalogue query maximizes estimated $q_\pi(r)$ over fixed implementation tuples, optionally abstaining below $p$. Its minimal feasible resource antichain differs from Pareto-pruning candidate models. Choosing a different tuple for a different budget is not an online state-dependent router; moving a maximization inside a conditional expectation would define a stronger adaptive policy class.

## Why averages are insufficient

Consider handoffs $H=\{0,1\}$. Candidate $A_0$ always emits 0; $A_1$ always emits 1. Both succeed with identical costs. Skill $B$ succeeds exactly at 0. Its native success rate under a uniform reference distribution is $1/2$, yet $A_0\to B$ succeeds with probability 1 and $A_1\to B$ with probability 0. The same native summary supports different compositions. This refutes universal composition from such averages, not the validity of monotone co-design relations generally.

An exact coarse interface $\phi(H)$ requires joint lumpability: for every candidate, relevant histories with the same interface value must induce the same downstream outcome, cost, and next-interface law. The measured geometric features do not establish this condition.

## A sufficient contract and its limit

Suppose event $E$ means that $A$ succeeds, produces an admissible handoff, and costs at most $r_A$, with $\Pr(E)\ge p_A$. Suppose **every** reachable sufficient prefix state/history on $E$ gives conditional probability at least $p_B$ of downstream success within $r_B$. Then

$$
\Pr(\text{success},\ a+b\preceq r_A+r_B)
\ge\mathbb E[\mathbf1_E\Pr(B\text{ succeeds within }r_B\mid\text{prefix})]
\ge p_Ap_B.
$$

No independence assumption is required. The uniform conditional premise is crucial. Clopper–Pearson bounds on pooled class-average counts, especially with clustered observations, do not prove it and are not uniform statewise certificates.

## What the implemented K1 model does

K1 pools upstream joint prefix samples and downstream joint success/incremental-cost samples from measured chain handoffs. It forms their empirical product convolution without conditioning on the individual handoff. Native M0 instead uses standalone component samples. Multi-class variants condition on coarse bins, with whole-candidate pooled fallback when support is insufficient. These are empirical assumptions, not exact full-state kernels.

WP10A predicted 49 tuples using 31 historically measured pairs; 18 were unmeasured, and seven tuples received new validation. This does not establish calibration savings or universal accuracy. Queries reuse trajectories for both component models and full-chain tables. Pruning checks use all empirical CDF support breakpoints, not merely a coarse query grid; tied implementations must remain represented. Exact empirical arithmetic cannot eliminate sampling error or distribution mismatch.

Provenance: study-relative `outputs/wp8_formal_model_20261207_v2/WP8_CORE_ARGUMENT_ZH.md`, `work/wp9_component_solver_20261207_v1/solver_core.py`, and `work/wp10a_pooled_catalogue_20261207_v1/pooled_analysis.py`. Exported records are indexed in [data/SOURCES.json](../data/SOURCES.json). See also [presentation clarifications](presentation_notes.md).
