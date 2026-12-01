"""One-time fix for the mis-attributed citations found by verify_citations.py.

Every replacement below was checked against the live arXiv API and the
publisher page. Facts:

  arXiv:2002.06278  "Algorithmic Recourse: from Counterfactual Explanations to
                    Interventions"  -> Karimi, Scholkopf, Valera.  FAccT '21.
                    (arXiv submitted Feb 2020; conference year is 2021.)
  arXiv:2211.11892  "Equality of Effort via Algorithmic Recourse"
                    -> Raimondi, Lawrence, Chockler (2022).
  arXiv:2309.04211  "Counterfactual Explanations via Locally-guided Sequential
                    Algorithmic Recourse" -> Small, Clark, McWilliams, Ambler,
                    Sokol, Chan, Salim, Santos-Rodriguez.
  arXiv:2106.11849  "Algorithmic Recourse in Partially and Fully Confounded
                    Settings Through Bounding Counterfactual Effects"
                    -> von Kuegelgen, Agarwal, Zeitler, Mastouri, Scholkopf.
  arXiv:2010.10596  "Counterfactual Explanations and Algorithmic Recourses for
                    Machine Learning: A Review" -> Karagiannis, Kafentzis, Kar,
                    Liang.  This is the paper our docs meant when they said
                    "Karagiannis"; it was attached to the wrong arXiv ID.
  arXiv:2403.17452  is a mechanical-engineering paper about a robot hand.
                    The intended papers are Causal Chambers (2404.11341) and
                    CausalRivers (2503.17452).

Run: python3 research/_fix_citations.py
"""
from __future__ import annotations

import glob
import os

HERE = os.path.dirname(os.path.abspath(__file__))

# (old, new) pairs applied verbatim to every research markdown file.
REPLACEMENTS = [
    # ---- the FAccT paper: wrong authors and wrong conference year ----------
    (
        '**Karagiannis, Kafle, Kar, Liang, "Algorithmic Recourse: from Counterfactual Explanations to\n'
        'Interventions", FAccT 2020, arXiv:2002.06278.**\n'
        'https://arxiv.org/abs/2002.06278\n',
        '**Karimi, Scholkopf & Valera, "Algorithmic Recourse: from Counterfactual Explanations to\n'
        'Interventions", FAccT \'21, arXiv:2002.06278.**\n'
        'https://arxiv.org/abs/2002.06278\n'
        '\n'
        'The companion survey by Karagiannis, Kafentzis, Kar & Liang is a different paper:\n'
        '"Counterfactual Explanations and Algorithmic Recourses for Machine Learning: A Review",\n'
        'ACM Computing Surveys, https://arxiv.org/abs/2010.10596\n',
    ),
    (
        '**Karagiannis et al., FAccT 2020** (arXiv:2002.06278)',
        '**Karimi, Scholkopf & Valera, FAccT \'21** (arXiv:2002.06278)',
    ),
    (
        '- **Karagiannis et al., FAccT 2020** (arXiv:2002.06278)',
        '- **Karimi, Scholkopf & Valera, FAccT \'21** (arXiv:2002.06278)',
    ),
    # ---- "Equality of Effort": wrong authors ------------------------------
    (
        '**Karagiannis et al., "Equality of Effort via Algorithmic Recourse", arXiv:2211.11892**',
        '**Raimondi, Lawrence & Chockler, "Equality of Effort via Algorithmic Recourse", arXiv:2211.11892**',
    ),
    (
        '**Karagiannis et al.** (arXiv:2211.11892)',
        '**Raimondi, Lawrence & Chockler (2022)** (arXiv:2211.11892)',
    ),
    # ---- locally-guided sequential recourse: wrong authors -----------------
    (
        '**Pfohl et al., "Counterfactual Explanations via Locally-guided Sequential Algorithmic Recourse",',
        '**Small et al., "Counterfactual Explanations via Locally-guided Sequential Algorithmic Recourse",',
    ),
    (
        '**Pfohl et al.** (arXiv:2309.04211)',
        '**Small et al.** (arXiv:2309.04211)',
    ),
    # ---- confounded recourse: wrong authors --------------------------------
    (
        '**Cohn et al., "Algorithmic Recourse in Partially and Fully Confounded Settings Through Bounding',
        '**von Kuegelgen et al., "Algorithmic Recourse in Partially and Fully Confounded Settings Through Bounding',
    ),
    (
        '**Cohn et al.** (arXiv:2106.11849)',
        '**von Kuegelgen et al.** (arXiv:2106.11849)',
    ),
    # ---- prose that names the wrong research group --------------------------
    (
        'calling the output "an intervention" is exactly the mistake Karagiannis criticises',
        'calling the output "an intervention" is exactly the mistake the causal-recourse literature criticises',
    ),
    (
        "and Karagiannis's own recourse framework is sequential.",
        "and the locally-guided sequential recourse framework is sequential.",
    ),
    (
        '| "Counterfactuals are not valid recourse" critique | **Established critique** | Karagiannis et al., FAccT 2020 |',
        '| "Counterfactuals are not valid recourse" critique | **Established critique** | Karimi et al., FAccT \'21 |',
    ),
    (
        '| Minimum-cost / minimal-intervention recourse | **Established framing** (equality of effort) | Karagiannis et al. 2022 |',
        '| Minimum-cost / minimal-intervention recourse | **Established framing** (equality of effort) | Raimondi et al. 2022 |',
    ),
    (
        'Karagiannis gives the framing.',
        'Karimi et al. give the framing.',
    ),
    # ---- source lists -------------------------------------------------------
    (
        '- Karagiannis, Kafle, Kar, Liang. *Algorithmic Recourse: from Counterfactual Explanations to\n'
        '  Interventions.* FAccT 2020. https://arxiv.org/abs/2002.06278\n',
        '- Karimi, Scholkopf, Valera. *Algorithmic Recourse: from Counterfactual Explanations to\n'
        '  Interventions.* FAccT \'21. https://arxiv.org/abs/2002.06278\n'
        '- Karagiannis, Kafentzis, Kar, Liang. *Counterfactual Explanations and Algorithmic Recourses\n'
        '  for Machine Learning: A Review.* ACM Computing Surveys. https://arxiv.org/abs/2010.10596\n',
    ),
    (
        '- Cohn, HER et al. *Algorithmic Recourse in Partially and Fully Confounded Settings Through Bounding\n'
        '  Counterfactual Effects.* https://arxiv.org/abs/2106.11849\n',
        '- von Kuegelgen, Agarwal, Zeitler, Mastouri, Scholkopf. *Algorithmic Recourse in Partially and\n'
        '  Fully Confounded Settings Through Bounding Counterfactual Effects.*\n'
        '  https://arxiv.org/abs/2106.11849\n',
    ),
    (
        '- Karagiannis et al. *Equality of Effort via Algorithmic Recourse.*\n'
        '  https://arxiv.org/abs/2211.11892\n',
        '- Raimondi, Lawrence, Chockler. *Equality of Effort via Algorithmic Recourse.*\n'
        '  https://arxiv.org/abs/2211.11892\n',
    ),
    (
        '- Pfohl, Moryossef, Garg, McAuley, et al. *Counterfactual Explanations via Locally-guided Sequential\n'
        '  Algorithmic Recourse.* https://arxiv.org/abs/2309.04211\n',
        '- Small, Clark, McWilliams, Ambler, Sokol, Chan, Salim, Santos-Rodriguez. *Counterfactual\n'
        '  Explanations via Locally-guided Sequential Algorithmic Recourse.*\n'
        '  https://arxiv.org/abs/2309.04211\n',
    ),
    # ---- wrong arXiv ID for the dataset row --------------------------------
    (
        '| **Causal Chambers / TSCD (temporal)** | Uses recorded interventions + time-series meta-data to build a ground-truth causal graph for river discharge. | — | time series | — | arXiv:2403.17452 | ❌ dataset only |',
        '| **Causal Chambers / CausalRivers (temporal)** | Causal Chambers: physical lab systems with recorded interventions, for testing causal methods on real hardware. CausalRivers: 666-node river-discharge ground truth spanning 5 years of high-resolution time series. | — | time series | — | arXiv:2404.11341; arXiv:2503.17452 | ❌ dataset only |',
    ),
]


def main() -> int:
    total = 0
    for path in sorted(glob.glob(os.path.join(HERE, "*.md"))):
        with open(path) as fh:
            text = fh.read()
        original = text
        hits = 0
        for old, new in REPLACEMENTS:
            n = text.count(old)
            if n:
                text = text.replace(old, new)
                hits += n
        if text != original:
            with open(path, "w") as fh:
                fh.write(text)
            print(f"  {os.path.basename(path)}: {hits} replacement(s)")
            total += hits
    print(f"\ntotal replacements applied: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
