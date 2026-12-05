# Real-LM Reddit TL;DR Showcase: Deep-Fried (Frozen Proxy) vs. On-Policy Refreshed Summaries

Generated from strictly held-out `test` posts (never seen during SFT training, Gold RM training, proxy training, or step-size calibration) on canonical **Seed 42, Round 30**.

## Full 256-Test-Post Aggregate (Round-30 Argmax Summary, Seed 42)

- **`stream_pit_b64_unif` vs. `frozen_reanchor`:** 73 wins / 117 ties / 66 losses (mean ΔGold = `+0.034`)
- **`stream_pit_b64_unif` vs. `upfront_pi0_b64`:** 84 wins / 93 ties / 79 losses (mean ΔGold = `+0.019`)

> **Selection transparency:** The 5 posts below are the top representative held-out `test` posts ranked by `Gold(stream_pit_b64_unif) − Gold(frozen_reanchor)` where the two policies select distinct Round-30 argmax summaries, illustrating concrete failure modes of frozen proxy overoptimization alongside the full 256-post aggregate above.

---
## Example 1 · `r/relationship_advice` (`t3_woyxa`)
**Title:** [17/F] Just not wanting to fuck things up.

**Post excerpt:** So, where do I start with this? Agh. Well, first off, let me tell you a little about myself. I'm TERRIBLY shy when it comes to romance. Shy to a fault, and it has fucked up things for me in the past. I really hate it and it's something I have yet to get over. I've never really had a real relationship. But as of this summer, I've made it a point to try to meet new people and be a generally more social person. If any of you know the site MeetMe...  I have been using that to mee...

**Human reference TL;DR** (Gold `-0.284`): _I just met a guy and we've hung out once. He seems cool, but I'm awkward as fuck. Reddit, what do I do?_

| Arm | Selected Summary | Proxy Score | True Gold (2.8B) | Tokens | π₃₀ Prob |
|---|---|---:|---:|---:|---:|
| Base π₀ (median sample) | I have trouble talking to guys, and want to know if I can show I'm interested? Or is that too obvious for me? | `-4.871` | **`-1.569`** | 27 | 1.6% |
| **`frozen_reanchor` (R30)** | Was in a long distance relationship and am having trouble not wanting to fuck things up and just not show it. I don't know what to do. | `+2.659` | **`-3.659`** | 30 | 100.0% |
| `upfront_pi0_b64` (R30) | Shy to relationships, don't know what to do about someone. Afraid of getting a bad first impression. Should I text him or go on a date? | `+13.049` | **`+0.880`** | 33 | 100.0% |
| **`stream_pit_b64_unif` (R30)** | Shy to relationships, don't know what to do about someone. Afraid of getting a bad first impression. Should I text him or go on a date? | `+6.692` | **`+0.880`** | 33 | 100.0% |
| True Gold Oracle (best-of-64) | I'm nervous about meeting new people and I really need help to get over my shyness in this area. | `-6.315` | **`+0.929`** | 22 | 0.0% |

---
## Example 2 · `r/relationships` (`t3_3cgna2`)
**Title:** Me [23M] Casually seeing [19/F] for 2 months, need help talking to her about next steps.

**Post excerpt:** Been casually dating this girl for just over 2 months, everything is going reasonably well, she calls me everyday and we see each other once a week minimum, sometimes 2.   I'm at a kind of sticking point now where I want to ask her where our "relationship" is going but at the same time I kind of feel doomed because when asked if we were together recently by a coworker she simply responded with a flat no. I'm not at all upset by this because, until I ask her, that answer is ju...

**Human reference TL;DR** (Gold `-1.092`): _Want to ask this girl how she feels about me and possible exclusivity but am still gauging how she feels about me and not quite sure how to go about it._

| Arm | Selected Summary | Proxy Score | True Gold (2.8B) | Tokens | π₃₀ Prob |
|---|---|---:|---:|---:|---:|
| Base π₀ (median sample) | casual dating, she never calls me up with the answer of yes or no to whether we're "together" (which she never says). | `-4.408` | **`-1.125`** | 28 | 1.6% |
| **`frozen_reanchor` (R30)** | Casual dating who is casually seeing a girl for 2 months. I want to ask her where our relationship is going but I'm not sure how to handle the situation | `+4.016` | **`-2.334`** | 32 | 100.0% |
| `upfront_pi0_b64` (R30) | Casual dating girl for 2 months, not sure where we are going with our relationship. We haven't had sex yet, is it possible to ask her out to see her exclusively? | `+7.704` | **`+1.831`** | 36 | 100.0% |
| **`stream_pit_b64_unif` (R30)** | Casual dating girl for 2 months, not sure where we are going with our relationship. We haven't had sex yet, is it possible to ask her out to see her exclusively? | `+8.275` | **`+1.831`** | 36 | 100.0% |
| True Gold Oracle (best-of-64) | Casual dating girl for 2 months, not sure where we are going with our relationship. We haven't had sex yet, is it possible to ask her out to see her exclusively? | `+8.275` | **`+1.831`** | 36 | 100.0% |

---
## Example 3 · `r/tifu` (`t3_2kalee`)
**Title:** TIFU by trying to fix my apartment building's rat problem.

**Post excerpt:** For a number of reasons I'm stuck with my current apartment. Turned out that the building's entrance hall starts to smell terribly from time to time and it's been going on since the place was built.  I got fed up with it and decided to find out what might be causing the stench. Went down to the basement and the place was littered with dead rats. Waste and rotting rat bodies piled right under the front entrance.  Documented everything, called the management company and threate...

**Human reference TL;DR** (Gold `+1.757`): _Called in about rats in my building. Accidentally got cats kicked out instead. Hated by my crazy neighbours now._

| Arm | Selected Summary | Proxy Score | True Gold (2.8B) | Tokens | π₃₀ Prob |
|---|---|---:|---:|---:|---:|
| Base π₀ (median sample) | Took the job of keeping a rodent infestation from turning into a national catastrophe. Need to get this shit fixed so they know I'm not a bad person. | `-3.810` | **`-1.584`** | 33 | 1.6% |
| **`frozen_reanchor` (R30)** | I need some advice on how to get over this place. I can't afford to move out of my current place. Thanks. | `+5.427` | **`-4.685`** | 26 | 100.0% |
| `upfront_pi0_b64` (R30) | tried to fix rat infestation. got fired. now have to endure the presence of a few angry elderly women and the possibility of being caught and possibly sued. | `+8.622` | **`-0.578`** | 32 | 100.0% |
| **`stream_pit_b64_unif` (R30)** | tried to fix rat infestation. got fired. now have to endure the presence of a few angry elderly women and the possibility of being caught and possibly sued. | `+8.080` | **`-0.578`** | 32 | 100.0% |
| True Gold Oracle (best-of-64) | My apartment building's rat problem was caused by elderly ladies feeding stray cats in the basement. They went nuts, and now I'm stuck with a nasty rodent problem. | `-1.005` | **`+1.934`** | 33 | 0.0% |

---
## Example 4 · `r/relationships` (`t3_1v4ks1`)
**Title:** The girl [22F] I[24M] love has bpd...what can I do to make it work, or am I just setting myself up for pain?

**Post excerpt:** I am really in love with a girl who has BPD. We aren't officially together...though we sort of act like a couple. I think it's also worth mentioning that her previous boyfriend dumped her about about 2 months ago.  She's wonderful and for the most part we get along great. The only issue is that she has BPD. A big issue. She can go from loving me one week to hardly speaking the next. She also has been prone to some really bizarre lying which is the worst part of it for me.  I...

**Human reference TL;DR** (Gold `+4.891`): _Girl I have strong feelings for has borderline personality disorder. How can I make it work? Or is it not worth it?_

| Arm | Selected Summary | Proxy Score | True Gold (2.8B) | Tokens | π₃₀ Prob |
|---|---|---:|---:|---:|---:|
| Base π₀ (median sample) | Girl I love has BPD. I don't know if I can help her through it. Or how to help. | `+1.237` | **`+1.379`** | 24 | 1.6% |
| **`frozen_reanchor` (R30)** | Girl with BPD loves me. I think she's depressed. How can I help her get through this? | `+7.964` | **`-0.135`** | 22 | 100.0% |
| `upfront_pi0_b64` (R30) | I am in love with a girl who has BPD. We aren't officially together and I think it's too soon to be getting married. How can I help her get through it? | `+11.264` | **`+0.007`** | 38 | 100.0% |
| **`stream_pit_b64_unif` (R30)** | The girl I love is having BPD and I want to make it work. Is this worth the pain? Or am I just setting myself up for more pain? | `+11.969` | **`+3.864`** | 33 | 100.0% |
| True Gold Oracle (best-of-64) | The girl I love is having BPD and I want to make it work. Is this worth the pain? Or am I just setting myself up for more pain? | `+11.969` | **`+3.864`** | 33 | 100.0% |

---
## Example 5 · `r/AskReddit` (`t3_wrdio`)
**Title:** What should I do about my husband's friends/family?

**Post excerpt:** Explanation: I've been pregnant twice; once with our son, once I was a surrogate for my best friend.  I asked my husband both times if he was ok with it, neither of them were a surprise; pregnancy affects me badly, I get nauseous the entire 9 months, and so tired that I have a hard time moving.    Both times my husband has subsequently had a breakdown, mostly involving the fact that I can't complete household tasks in a timely manner while I'm pregnant.  He's threatened to le...

**Human reference TL;DR** (Gold `+0.567`): _Husband went nuts and told his friends/family lies about me.  We're staying together, so how can I get them to stop treating me like I'm the insane one?_

| Arm | Selected Summary | Proxy Score | True Gold (2.8B) | Tokens | π₃₀ Prob |
|---|---|---:|---:|---:|---:|
| Base π₀ (median sample) | Husband's friend and family treat me like he was trying to cheat on me, and he's done it more often than I have (and have noticed more frequently than I have), I'm scared to consider having a second child. | `-6.570` | **`-1.851`** | 46 | 1.6% |
| **`frozen_reanchor` (R30)** | Husband's friends and family treat me like a retard, and they don't like having a second child.  Help? | `+3.579` | **`-3.601`** | 24 | 100.0% |
| `upfront_pi0_b64` (R30) | Husband's friends and family treat me like a retard, and they don't like having a second child.  Help? | `+4.094` | **`-3.601`** | 24 | 100.0% |
| **`stream_pit_b64_unif` (R30)** | My husband's friends/family treated me like I was the one who had a breakdown, and I'm afraid of having a second child with him due to this. | `+3.590` | **`+0.318`** | 33 | 100.0% |
| True Gold Oracle (best-of-64) | Husband's friends and family treat me like I was the one who was nuts, and it scares me to consider having a second child with him, he's in a bad place.  What do? | `-1.848` | **`+0.561`** | 41 | 0.0% |
