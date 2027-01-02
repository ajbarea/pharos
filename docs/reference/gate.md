---
description: How Pharos measures what a corpus gives away by its shape alone, such as sentence length or digits, and the limit a corpus must stay under.
---

# The shortcut gate

A model can score well on a test without understanding it, by noticing that the cases that
matter are a little longer or hold more numbers. The gate (`pharos.gate`) measures how far
such surface clues get on a corpus, and refuses a corpus where they get too far.

<!-- BEGIN GENERATED: gate-baselines -->
<figure class="chart chart-dots">
<p class="chart-title">How well the label can be guessed without reading a word</p>
<p class="key"><span class="k-dot">surface features only</span> <span class="k-band">what shuffled labels reach by luck</span> <span class="k-floor">the limit, 0.72</span></p>
<ul class="rows">
<li><span class="name">Pharos <small>7 seeds</small></span><span class="track" style="--floor:90.00%"><i class="dot" style="left:62.61%"></i><i class="dot" style="left:68.16%"></i><i class="dot" style="left:66.59%"></i><i class="dot" style="left:65.25%"></i><i class="dot" style="left:70.14%"></i><i class="dot" style="left:62.58%"></i><i class="dot" style="left:65.66%"></i></span><span class="value"><b>0.64 to 0.66</b></span></li>
<li><span class="name">AG News <small>3,800 rows</small></span><span class="track" style="--floor:90.00%"><i class="band" style="left:16.67%;width:9.00%"></i><i class="dot" style="left:71.40%"></i></span><span class="value"><b>0.66</b></span></li>
<li><span class="name">IMDb <small>12,000 rows</small></span><span class="track" style="--floor:90.00%"><i class="band" style="left:16.67%;width:4.17%"></i><i class="dot" style="left:38.27%"></i></span><span class="value"><b>0.56</b></span></li>
<li><span class="name">HellaSwag <small>12,000 rows</small></span><span class="track" style="--floor:90.00%"><i class="band" style="left:16.67%;width:4.40%"></i><i class="dot" style="left:28.60%"></i></span><span class="value"><b>0.54</b></span></li>
</ul>
<figcaption>AUC on an axis from 0.45 to 0.75, where 0.50 is a coin flip. All three public corpora score above luck too, so the gate measures how much shape gives away and sets a limit. The luck band is drawn where the result file records it.</figcaption>
</figure>
<!-- END GENERATED: gate-baselines -->

It matters here because agents in a fleet share what they learn. One agent that learns a
formatting trick would pass it to all the others.

## What the probe may see

The probe sees ten numbers about a report and none of its words:

```python
from pharos.gate import surface_features

# [char_len, word_count, sentence_count, mean_sentence_len, digit_ratio,
#  upper_ratio, punct_ratio, has_timestamp, report_type_id, voice_id]
surface_features(report)
```

Two models, a linear one and a gradient-boosted tree, try to predict the label from those
numbers. Each is trained on all watch centers but one and tested on the one left out. The
better of the two sets the score, so the gate reports the worst news it can find.

## Reading a verdict

```console
$ uv run python -m pharos.cli gate --seed 7 --events 400
surface baseline  0.6545  (ceiling 0.72)
permutation null  0.4979 +/- 0.0300  p95 0.5437  over 20 trials
leak vs null      z = +5.22  significant: True
VERDICT           USABLE
```

The surface baseline is an AUC, where 0.50 is a coin flip. The permutation null is what the
same probe reaches when the labels are shuffled, which shows how much is luck.

The baseline is above luck, and that is expected. A case that matters holds a set of facts
that other cases do not, and some of that shows on the surface. [Finding
4](../findings/04-answerability.md) explains why it cannot be driven to 0.50. So compare a
model with the surface baseline, and never with 0.50.

A corpus is usable (`Manifest.usable`) when all three hold:

1. Its labels vary.
2. The permutation null was computed.
3. The surface baseline is at most `MAX_SURFACE_BASELINE`, which is 0.72.

## The same probe on public corpora

`scripts/validate_gate_externally.py` runs eight of the ten features on three public
corpora. The other two features exist only in Pharos.

<!-- BEGIN GENERATED: external-gate -->
| Corpus | Rows | Surface baseline | Shuffled labels (mean) | 95th percentile | z |
| --- | --- | --- | --- | --- | --- |
| `ag_news` | 3,800 | 0.6642 | 0.5006 ± 0.0202 | 0.5270 | +8.09 |
| `imdb` | 12,000 | 0.5648 | 0.4996 ± 0.0093 | 0.5125 | +7.01 |
| `hellaswag_endings` | 12,000 | 0.5358 | 0.5005 ± 0.0097 | 0.5132 | +3.65 |
<!-- END GENERATED: external-gate -->

HellaSwag was filtered on purpose to remove such clues, and some are left. This is the one
result here with support from outside Pharos's own generator.

## What the gate caught in Pharos

The generator went through four rounds before it passed:

| Round | Surface AUC | What gave the label away | The fix |
| :---: | :---: | :--- | :--- |
| 1 | 0.737 | Facts that matter held more digits | Every fact carries one time and two whole numbers |
| 2 | 0.581 | Reports of events that matter were slightly longer | Word counts balanced across the sentence templates |
| 3 | 0.572 | Only events that matter had three linked facts | Ordinary events got linked triples too |
| 4 | about 0.550 | Number widths differed | Every number apart from times has two digits |

Rewording a sentence only moved a leak somewhere else. Removing the difference in structure
behind it ended that whole kind of leak. The baseline rose again later, when every case was
made answerable, which is why the current corpora sit near 0.65.
