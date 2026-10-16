# Name That LLM: all discussion threads with replies

Captured 2026-10-16 with `kaggle competitions topic-messages` (author names are not returned by the API).

## How to get started + Competition's Official Discord

Topic 749382 · posted 2026-10-14T19:46 · 8 votes · 2 comments listed · 3 messages fetched

**Post** (2026-10-14T19:46, 8 votes)

Information for newbies

Welcome! 

New to machine learning and data science? No question is too basic or too simple. Feel free to start your own thread, or use this thread as a place to post any first-timer clarifying questions for the Kaggle community to help you with!

New to Kaggle? Take a look at a few videos to learn a bit more about site etiquette (https://www.youtube.com/watch?v=aIus8si_Et0), Kaggle lingo (https://www.youtube.com/watch?v=sEJHyuWKd-s), and how to enter a competition using Kaggle Notebooks (https://www.youtube.com/watch?&v=GJBOMWpLpTQ). Publish and share your models on Kaggle Models (https://www.kaggle.com/docs/models#publishing-a-model)!

Participants under 18 years old: If you are under 18 years old and want to participate in this competition, you need to submit a couple of forms:

- Form #1: Parent/Guardian consent for minor's use of kaggle.com (https://www.kaggle.com/guardian-consent-minor-use). You only have to fill this out once, and it is valid for any competitions on Kaggle. If you already filled this out in the past, you can move on to the next form. 

- Form #2: Parent/Guardian consent for minor's participation in Kaggle competition (https://www.kaggle.com/consent-minors-process). You have to fill out form #2 for this and any future competitions you want to join. 
Kids under 13 years of age are not allowed to participate on Kaggle. If you have any questions, please leave a comment and we'll follow up with you!

Looking for a team? Express your interest in joining a team through our Team Up (https://www.kaggle.com/discussions/product-feedback/341195) feature.

Remember: Kaggle is for everyone. Whether you're teaming up or sharing tips in the competition forum, we expect everyone to follow our Kaggle community guidelines.

Competition's Official Discord

In addition to this competition forum, you can continue the discussion in our official Kaggle Discord Server here:

discord.gg/kaggle (http://discord.gg/kaggle)

The Discord is a great place to ask getting started questions, chat about the nuances of this competition, and connect with potential team mates. Learn more about Discord at our announcement here (https://www.kaggle.com/discussions/general/429933). Here are a few things to keep in mind though:

1. Discord Competition Channels are 'Public' - Don't Share Private Information

Discord channels for specific competitions are considered 'public' spaces where you are allowed to talk about competition details. Please remember that private sharing of competition code or data outside of your team is, as always, not permitted. Code sharing must always be done publicly through the Kaggle forums/notebooks.

2. Discord Competition Channels are Not Monitored by Staff - Keep Important Information on the Kaggle Forums

Kaggle Staff and Hosts running competitions will not monitor Discord or be available to answer questions in Discord. This is intended to be a more casual space to discuss competitions and help each other. Please keep important questions, insights, writeups, and other valuable conversation on the Kaggle forums. 

Happy modeling!

**Reply 1** (2026-10-15T05:35, -1 votes)

Thanks For Sharing

**Reply 2** (2026-10-15T21:04, 0 votes)

Hello there @ashleyoldacre (/ashleyoldacre) is there a discord channel for this specific competition, I can't seem to find the channel server?

## Will the winner just be whoever can get the most amount of extra training data?

Topic 749447 · posted 2026-10-14T23:17 · 63 votes · 18 comments listed · 19 messages fetched

**Post** (2026-10-14T23:17, 63 votes)

Someone who has 1M training examples per model will find more patterns than someone with 100K training examples per model. Is paying model providers for data generation going to be the key to winning?

**Reply 1** (2026-10-15T00:48, 5 votes)

I agree with you.

I think, in a real-world context, there should be some degree of domain gap between the training data and the test data in this competition.
Ignoring the cost,  the simplest way to eliminate this gap is to obtain the training data directly via LLMs' API.

**Reply 2** (2026-10-15T00:51, 5 votes)

Could the organizers clarify whether participants are allowed to generate additional training data by calling LLM APIs themselves? The provided training set contains only around 150 unique prompts, which is clearly quite limited.

More specifically, how exactly will the "Reasonableness Standard" in Section 8.2 be defined and applied? Is there a specific cost threshold for API usage, and would generating additional training data through paid LLM APIs be considered acceptable under this standard?

**Reply 3** (2026-10-15T00:55, 2 votes)

There is a $100 per month token opportunity on https://www.kaggle.com/benchmarks for the different APIs

**Reply 4** (2026-10-15T01:17, 13 votes)

I almost made a post asking to rename this competition to the 'Pay That LLM' competition

**Reply 5** (2026-10-15T01:47, 5 votes)

Official sponsor of the competition: Google

Shadow sponsors of the competition: OpenAI, Anthropic~~~

Qwen, GLM, Kiwi were added to cover tracks : )

**Reply 6** (2026-10-15T01:53, 3 votes)

You can't prove that some team were using the exact data they say, unless you run their pipeline E2E and obtain v close weights. So idk how this will be invoked correctly

**Reply 7** (2026-10-15T03:45, 0 votes)

Exactly, like RSNA… and that earlier petfinder competition (then people realized even winning solutions could use external data without anyone noticing).

**Reply 8** (2026-10-15T04:58, 5 votes)

The competition hosts should provide us with enough data, otherwise the winners might have to spend more than they win (and pay taxes).

**Reply 9** (2026-10-15T05:01, 2 votes)

Why not have Qwen, GLM, Kiwi… only and remove the rest? Whatever method works for these will work for others also @samson8 (/samson8) ?

**Reply 10** (2026-10-15T05:24, 1 votes)

This won't be enough for the data extraction…
Also if we were to waste personal money for this, why not Kaggle provide it and ringfence the assignment to external datasets @jazivxt (/jazivxt)?

**Reply 11** (2026-10-15T10:23, 1 votes)

You guys pay taxes?

**Reply 12** (2026-10-15T10:32, 1 votes)

I wonder whoever owns an model router website shall win this competition.
Google Owns a significant stake in Anthropic, and provides a significant portion of TPUs to Anthropic.

**Reply 13** (2026-10-15T10:33, 8 votes)

Yes. It's rare to see so blatant 'pay to win' competition as this one 🤣🤣
Although even if we got a large dataset participant can still generate more for an advantage…and then if we have huge amount of data the barrier would just move to pay to win for compute, hehe

**Reply 14** (2026-10-15T10:57, 10 votes)

ban external data or this competition

**Reply 15** (2026-10-15T14:23, 2 votes)

To be honest, I don't even understand the point of this competition—after all, aren't these companies just distilling each other's models?  (These AI companies are accusing each other on social media like this.)

**Reply 16** (2026-10-15T19:06, 4 votes)

At the same time, the Smart Buildings competition doesn’t award medals, even though it’s genuinely interesting and doesn’t require spending $5k on data just to get started.

**Reply 17** (2026-10-15T19:32, 1 votes)

Then this will become a lora tuning assignment @mrinath (/mrinath)

**Reply 18** (2026-10-15T21:00, 0 votes)

- "You distilled our models."

- "We didn't , we are inocent."

- "Proove that in court."

- "See , in this competition , guys developed models to keep a model accountable based on the response."

- "According to it all top 10 solutions , out of , 6 says model X distilled model Y" .

- "But what if it is a false positive."

- "That true negative model is sitting in the corner!"

- "What's that and why it is there. This is a court and not a data science lab."

- "We dont care - pay the fine."

I mean , I am still surprised , that another competition about buildings was way meaningful . But it is sitting there in community competitions .

Edit

On a serious note it would create a bias if you add more data , because the thing is you have 4000 questions in background test set , and they have their own responses , with their own prompts , if the pattern between your responses and prompts  , and their responses and prompts , it might become too much different . The way you will use LLM apis and the way they might have generated test set can vary a lot in my opinion , you can never know how they generated , but still having more data can give advantage , but i am still not sure if it will "worth" it .

## Reconstructed train prompts for all 150 prompt_ids (dataset + method)

Topic 749455 · posted 2026-10-15T00:50 · 13 votes · 0 comments listed · 1 messages fetched

**Post** (2026-10-15T00:50, 13 votes)

I wanted to know what kind of prompts the host used, so I reconstructed them. Every prompt_id in train has one answer from each of the 18 models, so the 17–18 passages for a prompt are 18 different answers to the same hidden question. For each prompt I shuffled its passages, removed the model names, and gave them to Claude Sonnet 5. I asked it for the most likely original instruction plus some tags: topic, domain, task type, audience/style, length behaviour, shared structural features and a self-rated confidence. A second call looked over all 150 reconstructions together and summarised the likely generation protocol, including 20 example prompts in the same style.

The result is one row per prompt_id, so you can join it straight onto train.csv: Name That LLM – Reconstructed Train Prompts (https://www.kaggle.com/datasets/pjmathematician/ntl-train-prompts-reconstructed). The script is included, and no passage text or labels are redistributed. These are LLM guesses, not ground truth. Average self-rated confidence is 0.81 (minimum 0.60), and the reconstructions I spot-checked read as very plausible.

What the prompts look like

- Pop-science, "explain X vividly": 85 are explain-a-concept, 45 describe/narrate, 10 argue/opinion, 8 story/fiction, 1 compare.

- Domains: physics 32, biology 28, philosophy 21, creative prose 16, mathematics 15, history 12, CS 10, psychology 6, economics 5, other 5.

- Topics are specific named things, not broad subjects. Examples: Jevons paradox, Stern–Gerlach, Hilbert's hotel, slime mold recreating the Tokyo rail network, standing on a neutron star, split-brain confabulation, Dutch Hunger Winter epigenetics.

- Style modifiers are common: "vivid", "poetic/lyrical", "haunting", "whimsical", "use an everyday analogy", "for a general audience". Answers are always one self-contained paragraph with no headings, and often share an opening phrase across models.

- Length varies inside each prompt (about 40 to about 250 words for nearly every prompt). That fits the host's note that each generation got its own random target length.

## You are absolutely right!

Topic 749494 · posted 2026-10-15T05:07 · 4 votes · 0 comments listed · 1 messages fetched

**Post** (2026-10-15T05:07, 4 votes)

Guess who I am?

## Has anyone tried the PersonalLLM dataset for this competition? (namkoong-lab/PersonalLLM)？

Topic 749511 · posted 2026-10-15T07:08 · 6 votes · 0 comments listed · 1 messages fetched

**Post** (2026-10-15T07:08, 6 votes)

Hi all,
Has anyone experimented with the PersonalLLM dataset on Hugging Face for this competition?

https://huggingface.co/datasets/namkoong-lab/PersonalLLM

Quick summary:
~10k prompts

Each prompt has 8 responses from different models (GPT-4o, Claude 3 Opus/Sonnet, Gemini 1.5 Pro, Llama-3-70B, Mixtral, etc.)

Model names are clearly labeled

Curious if anyone has already used it for training or style analysis. Does it help much given the model gap with the 18 target models here?

Any major issues with length or domain shift?

Would appreciate any feedback from people who’ve tried it.

Thanks!🤓

## Training Data Generation Paid

Topic 749545 · posted 2026-10-15T10:43 · 1 votes · 1 comments listed · 2 messages fetched

**Post** (2026-10-15T10:43, 1 votes)

are we allowed to generate more training data via api calls using a small amount from our own pocket or everything has to be free? what about data generated through codex or claude subscriptions?

**Reply 1** (2026-10-15T10:50, 1 votes)

That is the open secret here - augment the data using your own money and keep augmenting…. @maniceet (/maniceet)

## This competition reminds me of Jigsaw-Agile Community Classification

Topic 749552 · posted 2026-10-15T11:10 · -4 votes · 0 comments listed · 1 messages fetched

**Post** (2026-10-15T11:10, -4 votes)

NaN.NaN.NaN.NaN.

## Random-split CV underestimates you here: 0.22 vs 0.37 – split by prompt_id

Topic 749593 · posted 2026-10-15T14:44 · 1 votes · 0 comments listed · 1 messages fetched

**Post** (2026-10-15T14:44, 1 votes)

Quick finding that may save you some time.

Every prompt in train is answered exactly once by each of the 18 models (2,699 passages / 150 prompts). That makes a random K-fold misleading – but in the opposite direction from usual.

With a random split, the passage you validate on has its 17 "siblings" (same prompt, other models) in train. Topic words were seen only with other labels, so they push the prediction away from the true model.

Same TF-IDF + stylometry model, balanced accuracy:

- StratifiedKFold (random): 0.217

- StratifiedGroupKFold by prompt_id: 0.369

- Public LB of the same model: 0.355

The group split tracks the LB within 0.014, the random split misses it by 0.14. If you tune on a random split, you may be throwing away ideas that actually work.

Two more things from the out-of-fold analysis:

- The lab is much easier than the exact model: lab-level balanced accuracy 0.587 vs 0.369. About half of all errors stay inside the same lab – the three Gemini Flash models confuse each other most.

- Both GLM models are most often mistaken for claude-opus-5.

Full notebook with the comparison, style heatmap and confusion analysis:
https://www.kaggle.com/code/alekseyosipenko/name-that-llm-honest-cv-by-prompt-stylometry

Curious whether others see the same gap with embedding-based models.

## Clarification on self-generated data from model APIs

Topic 749613 · posted 2026-10-15T15:39 · 1 votes · 0 comments listed · 1 messages fetched

**Post** (2026-10-15T15:39, 1 votes)

Hi, and thanks for hosting this competition.

I’d like to clarify how Section 6 (External Data and Tools) applies to data generated with the candidate models’ own APIs.

1) If a participant generates additional passages by querying some of the 18 candidate models through their paid APIs, is that allowed under the Reasonableness Standard, or does the data need to be publicly available to all participants?

2) If it is allowed, do we have to publish the generated dataset (e.g. on Kaggle Datasets or in the forum) before a certain date, or is that only required as part of the winners’ obligations in Section 2.8?

3)Is there a cost threshold the host considers “minimal cost” for API usage of this kind?

A clear answer would help everyone plan on equal terms, since several threads are already discussing whether the competition becomes pay-to-win.

Thanks!

## 18-model wide response additional corpus

Topic 749629 · posted 2026-10-15T16:27 · 7 votes · 2 comments listed · 3 messages fetched

**Post** (2026-10-15T16:27, 7 votes)

I collected an external response corpus for Name That LLM, organized as:

id · prompt · 18 model-name columns

Dataset (https://www.kaggle.com/datasets/olegzholobov/name-that-llm-response-corpus) · Overview notebook (https://www.kaggle.com/code/olegzholobov/name-that-llm-wide-data-overview) · Seaborn NLP explorer (https://www.kaggle.com/code/olegzholobov/name-that-llm-seaborn-nlp-explorer)

External view
Unique responses
Wide rows

Full corpus
135,171
70,980

40–250-word candidates
24,015
13,642

1,902 prompt groups have answers from all 18 models. Source URLs, model-label evidence and quality flags are preserved. The latest additions include Artificial Analysis, Novigens, APIFlow, JetBrains and RISE releases.

Overlap check: no exact or normalized matches with 2,699 original training answers, and no complete original answer found inside a longer external response. Candidate-based similarity checks also found no matches at 90%; this does not rule out every paraphrase.

The notebooks keep original and external data separate. Original data loads through the competition attachment; missing prompt wording remains null. The NLP notebook has nine charts covering length, vocabulary, punctuation and prompt coverage.

Start with external_short_wide.parquet. Full data includes code, categorical and multimodal answers. A separate Luna quarantine has weaker labels and is excluded from default analysis.

For validation, group by prompt and keep duplicate responses together. Shared prompts may have different system/history settings. Source licenses vary; see provenance and README.

**Reply 1** (2026-10-16T07:18, 1 votes)

may i know where and how you grab so valuable data, it is helpful

**Reply 2** (2026-10-16T07:29, 0 votes)

Mostly from public Hugging Face datasets, GitHub evaluation logs, etc. I preserve each source’s license metadata.

## A few rules questions; external data licenses, Benchmarks credits, test setup

Topic 749664 · posted 2026-10-15T18:03 · 0 votes · 0 comments listed · 1 messages fetched

**Post** (2026-10-15T18:03, 0 votes)

Hi hosts, thanks for putting this one together, really fun problem.
I know the paid API question is already being discussed, so I'll skip that. A few other things I couldn't find answers to:

- Licenses on public external data. Some of the public datasets people are sharing pull from sources with mixed licenses (some look non-commercial). Since winners have to open-source their solution, is it fine to train on public data with a non-commercial / research-only license, or does it need to be compatible with the winning solution's license?

- Kaggle Benchmarks credits. Someone mentioned the monthly API credits you get through Kaggle Benchmarks. Are we allowed to use those to generate training data here? And if so, would we need to publish that data?

- How the test set was generated. Was the hidden test made the same way as train? Same generation settings / system prompt, same length limits, and every test prompt answered once by all 18 models? Also curious whether the public/private split is by prompt or by passage.
Thanks in advance!

## Use of system 1 models

Topic 749832 · posted 2026-10-16T04:58 · 0 votes · 1 comments listed · 2 messages fetched

**Post** (2026-10-16T04:58, 0 votes)

Has anyone tried system 1 decision models such as laya? I tried some simple fine-tuning on it but couldn’t get good CV score. https://huggingface.co/convaiinnovations/laya

**Reply 1** (2026-10-16T06:56, 0 votes)

Laya is built on ModernBERT, I think ModernBERT based stacks are not going to give you the best scores, Qwen based models are atleast as far as I can see beating ModernBERT
