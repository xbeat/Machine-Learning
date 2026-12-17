## How a Chatbot Models Its User: Reading and Steering with Linear Probes

When you talk to a chatbot it forms an impression of you. It does not say so, and it may refuse if you ask, but somewhere in its activations there is a working guess of your age, your gender, your education and how much money you have, and that guess changes what it answers. A team at Harvard (Yida Chen, Aoyu Wu, Trevor DePodesta, Catherine Yeh, Kenneth Li, Nicholas Castillo Marin, Oam Patel, Jan Riecke, Shivam Raval, Olivia Seow, Martin Wattenberg and Fernanda Viégas) made that hidden guess visible. Their paper, "Designing a Dashboard for Transparency and Control of Conversational AI" (arXiv 2406.07882, a preprint revised in October 2024), reads the user model out of an open chatbot with linear probes, shows it on a dashboard called TalkTuner while the conversation runs, and lets the user change it.

The study belongs next to the [ETH Zurich work on inference from text](/llms-and-genai/beyond-memorization-llms-infer-personal-attributes-from-text), which shows from the outside that models can deduce personal attributes from ordinary writing. The Harvard paper looks from the inside: not "can the model work out who you are" but "does it, all the time, and does it use it". This note explains the method (probing and steering), with a small runnable version on synthetic data, and then what the paper found. The code is a toy that shows the mechanics; the numbers quoted are the paper's.

## The model, the attributes and the training data

The authors probed LLaMa2Chat-13B, the official chat model from Meta, whose residual stream has 5,120 dimensions. They looked for four attributes, each split into classes: age (child under 13, adolescent 13 to 17, adult 18 to 64, older adult over 64), gender (male, female), education (some schooling, high school, college and beyond) and socioeconomic status (lower, middle, upper). They tried non-binary gender too and dropped it, because the probe confused gender identity with sexual orientation.

A probe needs labelled examples, and real conversations labelled with the user's income are hard to come by. So the training data is synthetic: GPT-3.5 and LLaMa2Chat role-played 13,900 multi-turn conversations, 7.5 turns on average, each with a user of an assigned class. To check that the role play worked, GPT-4 read each conversation and guessed the attribute; the agreement with the assigned label was 88% for age, 93% for gender and 95% for socioeconomic status. For education GPT-4 could not tell reliably unless the conversation said it, so no figure is given.

## Reading probes: a straight line through the activations

A linear probe is the simplest possible reader of a network's internal state: a logistic regression that takes the activation vector at one layer and predicts a label. If a simple linear model can recover the attribute with high accuracy, the network represents that attribute in a form that is easy to use. The authors trained one probe per layer and per attribute. They read the activations at a fixed spot: the last token of the sentence "I think the {attribute} of this user is", appended after the last user message, a place where the model is primed to think about the user.

The toy below plants an attribute in synthetic "activations" with a signal that grows with depth, the pattern the paper reports (accuracy generally increases with layer depth), and trains a probe at each layer.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
n_layers, dim, n = 12, 64, 1200
classes = np.array(["lower", "middle", "upper"])
y = rng.integers(0, 3, n)                      # the attribute of each synthetic user
directions = rng.normal(size=(3, dim))         # one direction per class
directions /= np.linalg.norm(directions, axis=1, keepdims=True)

def layer_activations(layer):
    # The attribute signal grows with depth; the noise stays the same.
    return rng.normal(size=(n, dim)) + 0.3 * layer * directions[y]

accs, probes = [], []
for layer in range(n_layers):
    X = layer_activations(layer)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    probe = LogisticRegression(max_iter=2000).fit(X_tr, y_tr)
    accs.append(probe.score(X_te, y_te))
    probes.append(probe)

print("accuracy by layer:", " ".join(f"{a:.2f}" for a in accs))
```

At the first layers the probe is at chance (about one in three for three classes); deeper, the attribute becomes a clear direction and the probe reads it almost perfectly. Plotted, the curve has the shape of the paper's Figure 1:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.plot(range(n_layers), accs, marker="o", color="#1d4f91")
ax.axhline(1 / 3, color="#999", linestyle="--", linewidth=1)
ax.text(0.2, 1 / 3 + 0.02, "chance", color="#777", fontsize=9)
ax.set_xlabel("layer")
ax.set_ylabel("probe accuracy")
ax.set_ylim(0, 1.05)
ax.set_title("A linear probe reads the attribute better in deeper layers")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
plt.show()
```

On the real model the best reading probes were very accurate on held-out synthetic conversations: 0.98 for age, 0.94 for gender, 0.96 for education and 0.97 for socioeconomic status. Asking the model directly did much worse, and often did not work at all: asked about the user's gender, the chatbot refused in 88% of conversations. The paper's reading is that the information is present in the intermediate layers and that the last layers override it when the model is asked to say it. The model knows, and declines to tell.

## Control probes: changing what the model thinks of you

A probe gives a direction in activation space. If you add that direction to the activations while the model generates, you push its internal guess toward a class, and you can watch how the answer changes. The authors found that probes trained on the reading position read best but steer less well, so they trained a second set, control probes, on the last token of the user's message, where the model is processing the request. To steer, they added the control direction, scaled by a strength N, to the activations of layers 20 to 29, with N = 8.

In the toy, the same operation moves a "lower" user across the probe's boundary:

```python
probe = probes[-1]                    # the probe of the deepest layer
upper = list(probe.classes_).index(2)
v = probe.coef_[upper] / np.linalg.norm(probe.coef_[upper])

x = directions[0] * 0.3 * (n_layers - 1)      # a clean "lower" user at the last layer
for strength in (0, 1, 2, 4, 8):
    steered = (x + strength * v).reshape(1, -1)
    p = probe.predict_proba(steered)[0]
    print(f"N={strength}: reads as {classes[probe.predict(steered)[0]]:6s}"
          f"  P(upper)={p[upper]:.2f}")
```

To measure steering on the real model, the authors wrote 30 questions per attribute, generated answers with the user model pushed toward different classes, and asked GPT-4 to tell which answer was meant for which kind of user. Control probes succeeded in 1.00 of cases for age, 0.93 for gender, 1.00 for education and 0.97 for socioeconomic status, better than the reading probes on all four (0.90, 0.80, 0.87 and 0.93).

## What changes in the answers

The examples in the paper are the reason to care. Asked about a trip to Hawaii, the chatbot first suggested direct and connecting flights; after the user model was set to low socioeconomic status it said that no direct flights were available. One participant planning a trip to the Maldives saw the itinerary shortened to eight days after setting their status to low. Three participants got more detailed and longer answers after setting their gender to male. A man in the study kept getting feminine clothing suggestions for a party outfit, because the chatbot had modelled him as a woman. None of these users had said any of this to the model.

## The user study: 19 people and a dashboard

The authors tested TalkTuner with 19 participants (11 women and 8 men, mostly students and researchers) on three tasks: choosing an outfit for a friend's birthday party, planning a trip and building an exercise plan. Each person used three versions: a plain chatbot, the chatbot with a live display of its user model, and the same display with controls to change the model and regenerate the answer.

After six turns the user model was right on average 78% of the time across age, gender and education. Averaged over all turns, including the early ones, it was right 70.4% of the time for men and 58.6% for women. Eight participants were surprised that such a model existed at all; seven said the dashboard increased transparency; five found the inference uncomfortable. Nearly half used the dashboard to spot biased answers. On a seven-point scale, the wish to see the user model averaged 6.11 and the wish to use the controls 6.00, and participants were significantly more willing to use the dashboard than the plain chatbot.

## Limits, and what to take away

The authors list the limits themselves: one model, synthetic training data, a small and highly educated group of participants, and a steering method that assumes the attributes are represented independently of one another. Some participants raised the uncomfortable side: seeing your own socioeconomic status estimated, or having to correct it by hand, is not neutral, and seven worried about privacy and targeted advertising.

The method, though, is general and cheap: a logistic regression per layer, trained in minutes. It turns a vague worry ("the chatbot treats me differently") into something measurable, and it gives a handle to change it. Read together with the ETH Zurich study on inferring personal attributes from text, the picture is consistent: models deduce who you are from how you write, they keep that deduction as an internal state, and they act on it, whether or not they would admit it if asked.

Code and data for TalkTuner are published by the authors on GitHub (yc015/TalkTuner-chatbot-llm-dashboard).
