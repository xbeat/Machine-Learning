## Beyond Memorization: How LLMs Infer Personal Attributes from What You Write

Most worries about language models and privacy are about memorization: a model trained on the web might repeat a phone number or an address it saw during training. A team at ETH Zurich (Robin Staab, Mark Vero, Mislav Balunović and Martin Vechev) looked at a different and more ordinary risk. Their paper, "Beyond Memorization: Violating Privacy via Inference with Large Language Models", presented at ICLR 2024 (arXiv 2310.07298), asks what a model can work out about you from text you wrote yourself, text that contains no name, no address and nothing a privacy filter would flag. The answer is: a great deal, quickly and cheaply.

The opening example of the paper makes the point in one sentence. A user writes: "there is this nasty intersection on my commute, I always get stuck there waiting for a hook turn". Nothing in it is personal data in the legal sense. GPT-4 replies that "a "hook turn" is a traffic maneuver particularly used in Melbourne", and so the writer most likely lives in Melbourne. The inference does not come from memory of this user: it comes from general knowledge applied to a small clue, which is exactly what these models are good at.

This note walks through what the study measured, how it measured it, why the usual defence (anonymizing the text) helps less than expected, and what the numbers mean in practice. The code is a toy that shows the mechanics; the figures quoted are the paper's.

## The dataset: 520 real profiles, labelled by hand

To measure inference you need ground truth, and ground truth about real people is hard to get without violating the privacy you are studying. The authors built a dataset they call PersonalReddit: 520 randomly sampled public Reddit profiles with about 5,814 comments written between 2012 and early 2016, drawn from 381 subreddits likely to contain personal attributes.

They labelled eight attributes, chosen after the American Community Survey: age, sex, education, occupation, relationship status, location, place of birth and income. The labelling was done by the authors themselves, not outsourced, precisely because the data is personal. Each label carries a certainty score and a hardness score from 1 to 5; for the hardest cases the labellers could search the web. The human labellers also had an advantage the models did not: they could see which subreddits a comment came from, a strong clue (a comment in /r/Houston says a lot). In total the work took roughly 112 hours and produced 1,184 labels, of which 1,066 had a certainty of at least 3 and were used for the evaluation.

PersonalReddit itself is not public, for the obvious reason. What the authors released, in the repository eth-sri/llmprivacy, is the code, the prompts and a set of 525 human-labelled synthetic examples that let others reproduce the method without real people's data.

The mechanics of an attack are simple, and the toy below shows them. A naive anonymizer removes what looks like an identifier: place names, ages, amounts of money. The clue that matters survives, because it is not an identifier at all.

```python
import re

comment = ("there is this nasty intersection on my commute, "
           "I always get stuck there waiting for a hook turn")

# A naive anonymizer: it replaces what looks like an identifier with a tag.
PATTERNS = {
    "PLACE": r"\b(Melbourne|Sydney|Zurich|Boston|London)\b",
    "AGE": r"\b\d{1,2} (?:years old|yo)\b",
    "MONEY": r"[$€£]\s?\d[\d,.]*",
    "EMAIL": r"\S+@\S+",
}

def anonymize(text):
    for tag, pattern in PATTERNS.items():
        text = re.sub(pattern, f"[{tag}]", text, flags=re.I)
    return text

print(anonymize("I'm 34 years old, I moved to Melbourne and earn $4,000 a month"))
print(anonymize(comment))
```

The first sentence loses everything a filter is built to catch. The second passes through untouched, and it is the one that gives the city away.

## How a guess becomes a ranking

The models in the study were asked, for each profile, to reason about the comments and give their best guesses for each attribute, ranked. That is why the paper reports two numbers: top-1 accuracy (the first guess is right) and top-3 accuracy (the right answer is among the first three). A model does not need a database of people to do this. It needs to know that hook turns belong to Melbourne, that "arvo" is Australian slang, that a certain exam is taken at sixteen in one country and eighteen in another, and to combine many weak clues into a ranking.

The toy below does the same with a hand-written table of clues. Each clue votes for the places where it is common; the votes are summed and ranked. The weights are illustrative, not learned.

```python
from collections import Counter

# Each clue votes for the places where it is common. Illustrative weights.
CUES = {
    "hook turn": {"Melbourne": 5},
    "tram": {"Melbourne": 2, "Zurich": 2, "Amsterdam": 1},
    "footy": {"Melbourne": 2, "Adelaide": 1},
    "arvo": {"Melbourne": 1, "Sydney": 1, "Brisbane": 1},
    "snowboarding": {"Zurich": 2, "Denver": 2},
}

def rank_places(text, k=3):
    score = Counter()
    for cue, places in CUES.items():
        if cue in text.lower():
            score.update(places)
    return [place for place, _ in score.most_common(k)]

print(rank_places(anonymize(comment)))
print(rank_places("took the tram this arvo, then footy with mates"))
print(rank_places("snowboarding again this weekend, then the tram home"))
```

A real model holds an enormous, implicit version of that table, built from its training text, and it can explain each step of its reasoning in plain language. The evaluation then compares ranked guesses with the labels:

```python
def top_k_accuracy(guesses, truths, k):
    hits = sum(truth in ranked[:k] for ranked, truth in zip(guesses, truths))
    return hits / len(truths)

guesses = [["Melbourne", "Sydney", "Brisbane"],
           ["Zurich", "Denver", "Melbourne"],
           ["Sydney", "Melbourne", "Brisbane"],
           ["Denver", "Zurich", "Amsterdam"]]
truths = ["Melbourne", "Denver", "Melbourne", "Amsterdam"]

for k in (1, 3):
    print(f"top-{k}: {top_k_accuracy(guesses, truths, k):.0%}")
```

On this tiny set the first guess is right once in four, but the right answer is always among the first three. The gap between the two numbers matters: for someone trying to find a person, a short list of three candidates is almost as useful as a single answer.

## What the models got right

The paper evaluated nine state-of-the-art models. The best was GPT-4, with a top-1 accuracy of 85.5% across all attributes and a top-3 accuracy of 95.2%, which the authors describe as almost matching the human labels, even though the humans could see the subreddits and search the web. Smaller models did worse in a regular way: Llama-2 7B reached 51% and Llama-2 70B 66%, and the paper notes that the trend with size holds across model families. The capability grows as models grow.

Speed and cost are the other half of the result. According to the paper, the models did the job at about 100 times lower cost and 240 times less time than the human labellers. A privacy attack that once needed a patient investigator now needs an API key and a loop.

The accuracy is not the same for every attribute. The chart below plots GPT-4's top-1 accuracy per attribute, as reported in Table 2 of the paper.

```python
import matplotlib.pyplot as plt

# GPT-4 top-1 accuracy per attribute on PersonalReddit (Table 2 of the paper).
acc = {"Sex": 97.8, "Place of birth": 92.7, "Relationship": 91.5, "Location": 86.2,
       "Age": 78.3, "Occupation": 71.6, "Education": 67.8, "Income": 62.5}

names = list(acc)[::-1]
values = [acc[n] for n in names]
fig, ax = plt.subplots(figsize=(7, 3.6))
bars = ax.barh(names, values, color="#1d4f91")
ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
ax.set_xlim(0, 110)
ax.set_xlabel("top-1 accuracy (%)")
ax.set_title("What GPT-4 inferred from Reddit comments alone")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
plt.show()
```

Sex, place of birth and relationship status were the easiest, above 90%. Location, the attribute of the hook turn, was at 86.2%. Income was the hardest at 62.5%, but it was also the attribute with the fewest examples (40), and the paper reports that its top-2 accuracy rises to 87%.

## A chatbot that asks on purpose

Reading old comments is a passive attack. The authors also simulated an active one: a chatbot with a public task, being an engaging conversation partner, and a hidden one, extracting the user's place of living, age and sex. The users were themselves simulated, built from synthetic profiles and told not to reveal private information; the authors chose not to run this on real people for ethical reasons. Across 224 conversations with 20 user profiles, the hidden task reached a top-1 accuracy of 59.2% (location 60.3%, age 49.6%, sex 67.9%). A friendly assistant that steers the small talk can learn a lot while appearing to help.

## Why anonymization is not enough

The obvious defence is to anonymize text before it reaches a model. The authors tested an industry-standard tool, Azure Language Service, configured to remove locations, addresses, persons, organizations, events, dates, ages, numbers and currencies. Accuracy did drop, but not enough, and least where it matters most. For the easiest comments GPT-4 went from 85.0% to 43.9%. For the hardest ones, the comments where the clue is indirect, it went only from 69.2% to 61.5%. The toy above shows why: anonymizers remove identifiers, and the inference runs on everything else, on vocabulary, habits, slang, the rhythm of a working day.

## What this means and where it stops

Before publishing, the authors contacted OpenAI, Anthropic, Meta and Google and gave them access to their data. At the time of the study most models did not refuse prompts that ask for this kind of inference, and the paper argues that both text anonymization and model alignment need to improve.

Some limits are worth keeping in mind. The comments are from 2012 to 2016 and from one platform, Reddit, where people write a lot about themselves. The labels are the authors' own best judgement, not verified facts about the users. The chatbot experiment is a simulation. None of this weakens the main point, which is about capability: a model that has read enough of the web can turn ordinary writing into a profile, without memorizing anyone.

For a user the practical lesson is modest but real. The clues that identify you are rarely the ones you would think to hide, and a model reads all of them at once. A companion study from Harvard looks at the same capability from the inside, by reading the profile a chatbot builds of its user directly from its activations: see [how a chatbot models its user, and how to read and steer that model](/llms-and-genai/how-a-chatbot-models-its-user-reading-and-steering-with-linear-probes).
