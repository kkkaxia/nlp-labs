"""Lab 3: finding and hiding personal data in service tickets.

python labs/03_entities/run.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

from nlplabs import report
from nlplabs import style as kz
from nlplabs.entities import LAYOUTS, Rule, TokenByToken, WholeSentence, hide, leaks, score, tickets

HERE = Path(__file__).parent
TRAINING, TEST = 201, 300


def main() -> None:
    kz.use()
    test = {layout: tickets(layout, TEST, seed=10 + i, unseen=True) for i, layout in enumerate(LAYOUTS)}
    forms = tickets("form", TRAINING, seed=1)
    part = TRAINING // len(LAYOUTS)
    layouts = [t for i, layout in enumerate(LAYOUTS) for t in tickets(layout, part, seed=2 + i)]
    prefixes = [t for i, layout in enumerate(LAYOUTS) for t in tickets(layout, part, seed=2 + i, vary_prefix=True)]
    models = {
        "regular expression": Rule(),
        "logistic regression, forms": TokenByToken(forms),
        "logistic regression, 3 layouts, al. and pl.": TokenByToken(prefixes),
        "CRF, forms": WholeSentence(forms),
        "CRF, 3 layouts": WholeSentence(layouts),
        "CRF, 3 layouts, al. and pl.": WholeSentence(prefixes),
    }
    results = {
        name: {layout: score(model, sample) for layout, sample in test.items()} for name, model in models.items()
    }

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), gridspec_kw={"wspace": 0.08})
    for ax, layout in zip(axes, LAYOUTS, strict=True):
        shares = [row[layout]["tickets_without_a_leak"] * 100 for row in results.values()]
        kz.hbar(ax, models, shares, highlight=[list(models)[-1]], fmt="{:.1f}")
        ax.set_xlim(0, 122)
        ax.set_title(f"tested on: {layout}", loc="left", fontsize=11, color=kz.MUTED)
    for ax in axes[1:]:
        ax.set_yticks([])
    kz.heading(
        fig,
        "Leaks become rare when training shows every layout and every abbreviation",
        "Tickets with no private word left, %. Names, streets, cities and brands in the test are not used in training.",
        x=axes[0].get_position().x0,
        y=0.97,
    )
    kz.save(fig, HERE / "figure.png")

    best = models["CRF, 3 layouts, al. and pl."]
    # errors are looked at in other tickets than the ones used for the scores
    others = [t for i, layout in enumerate(LAYOUTS) for t in tickets(layout, TEST, seed=50 + i, unseen=True)]
    report.save(
        HERE,
        {
            "training_tickets": TRAINING,
            "test_tickets_of_every_layout": TEST,
            "results": results,
            "left_by_crf_with_3_layouts": leaks(models["CRF, 3 layouts"], others),
            "left_by_the_best_crf": leaks(best, others, count=None),
            "examples": {layout: hide(sample[1], best.predict(sample[1])) for layout, sample in test.items()},
        },
    )


if __name__ == "__main__":
    main()
