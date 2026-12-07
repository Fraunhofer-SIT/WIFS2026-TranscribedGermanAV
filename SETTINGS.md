# Settings and Adaptations

## Runs and seeds

- No seed is fixed by default, so repeated runs are independent. With three runs the median-accuracy run is reported, a real row and not an average, ties broken by the lower AUC.
- COAV, StyloSpeaker and SELMA are deterministic and run once.
- COAV, PromptAV, SELMA and OSST set the threshold at the EER of the training scores. FeVec, DV, StyloSpeaker and LambdaG use 0.5 of their classifier or calibration.
- COAV, FeVec, DV, StyloSpeaker and LambdaG see the full text. PromptAV sees at most 2000 tokens per text, SELMA the first 5000 characters and at most 1024 tokens, OSST at most 512 tokens per target text.
- One instance of a method serves all corpora of a run. Threshold, classifier, demonstrations and anchors are refit on every training corpus.

## COAV

Oren Halvani, Christian Winter and Lukas Graner. On the Usefulness of Compression Models for Authorship Verification. ARES 2017.

- A PPM model is built on the known document. The cost of compressing the questioned document under it is the distance.
- Order 5, variant d, exclusion off, distance cbc, symmetric. The implementation and AV-Suite default to order 7.
- No German adaptation needed, the method works on characters.

## FEVEC-DE

Janith Weerasinghe, Rhia Singh and Rachel Greenstadt. Feature Vector Difference based Authorship Verification for Open-World Settings. Working Notes of CLEF 2021.

- Absolute difference of the feature vectors of both documents, then a linear classifier.
- SGD classifier with log loss. Alpha by RandomizedSearchCV over loguniform(1e-4, 1.0) with 15 iterations. Train and validation split 80/20. Split, classifier and search share one seed.
- Features: character 3-grams (char_wb, tf-idf), POS 3-grams, special characters, function word frequencies, character count, characters per word as distribution and mean, vocabulary richness, masked stop word 3-grams, POS statistics. With chunking also POS chunk 3-grams and chunk subtree 1-grams.
- German: spaCy de_core_news_lg instead of the English tagger, UPOS instead of Penn Treebank tags, function words from the spaCy German stop words. The misspelling feature is dropped, its English and British spelling lists have no German counterpart.

## DV-BIN-DE

Silvia Corbara, Alejandro Moreo and Fabrizio Sebastiani. Same or Different? Diff-Vectors for Authorship Analysis. ACM Transactions on Knowledge Discovery from Data 2023. https://github.com/AlexMoreo/diff-vectors

- A pair is the absolute difference of the feature frequencies of both documents. Character and word n-grams, function words, POS. Chi-square selection of the top 50000 features. Logistic regression on sampled pairs.
- Feature extraction and pair classifier come from upstream unchanged. Upstream tunes C of the logistic regression by five-fold cross-validation over 10^-3 to 10^3, here C is 1.
- Binary variant (SAV). All same-author pairs and as many different-author pairs, at most 50000. At most 1000 iterations. Every distinct training document enters once. Stochastic through the pair sampling.
- German: function words from the spaCy stop words, NLTK word and sentence tokenization for German, POS with de_core_news_sm.

## STYLOSPEAKER

Cristina Aggazzotti and Elizabeth Allyn Smith. A Stylometric Analysis of Speaker Attribution from Speech Transcripts. arXiv 2512.13667. https://github.com/caggazzotti/styloSpeaker

- Features on character, word, token, syntax and discourse level. A pair is the absolute difference of both feature vectors, the original reports it as best of concatenation, difference and product. Logistic regression with at most 1000 iterations.
- Tf-idf over character 3- to 6-grams, token 1- to 3-grams and POS 1- to 3-grams, each block at most 2000 features occurring in at least 10 % of the training documents. The other features are z-standardized.
- Deterministic. Tf-idf, scaling and lbfgs have no random component and the pairs are not sampled.
- German: spaCy de_core_news_sm instead of Stanza. 1602 function words and 391 function phrases from the German POSNoise pattern list v3.0, so the block exists in both masking conditions. 34 German contraction pairs. Phrases and contractions count on word boundaries only.
- Readability: seven of the nine measures with the German setting of textstat, so syllables follow German hyphenation and Flesch is the Amstad version. Dale-Chall and difficult words are dropped, they need an English word list. The English constants of the other measures cancel under the absolute difference and the scaling.
- With about 8000 features and 40 training pairs the training accuracy is 1.000 on all corpora. The method overfits.

## LAMBDAG

Andrea Nini, Oren Halvani, Lukas Graner, Sophie Titze, Valerio Gherardi and Shunichi Ishihara. Grammar as a Behavioral Biometric: Using Cognitively Motivated Grammar Models for Authorship Verification. Humanities and Social Sciences Communications 2026. LambdaG 0.1.1, MIT, https://pypi.org/project/LambdaG/

- Kneser-Ney language models over the token sequences as given, words in the original condition and POSNoise output in the posnoised condition. The score is the likelihood ratio of the known author model against reference models.
- The language model comes from the package unchanged. The scoring class copies `lambdag.lambdag.LambdaGMethod` and adds a process pool and `fit_predict`. The log ratio is summed in base 2, avlib uses base 10 like the R implementation. This only scales the score.
- Order 10, discount 0.75, lowercasing and sentence splitting on, 100 reference sentences per pair drawn from the other authors of the corpus. Calibration by class-balanced logistic regression, threshold 0.5. Stochastic through the reference sampling.
- With a fixed seed, serial and parallel runs differ, the serial path shares one generator. The reported runs were unseeded.

## PROMPTAV

Chia-Yu Hung, Zhiqiang Hu, Yujia Hu and Roy Ka-Wei Lee. Who Wrote it and Why? Prompting Large-Language Models for Authorship Verification. Findings of EMNLP 2023. arXiv 2310.08123. No code was published.

- An instruction-tuned LLM compares both texts along eight stylometric variables and states a confidence between 0 and 1 for one author. The confidence is the score, the answer goes to `explanations.csv`.
- Prompt of Figure 1 (c), zero-shot, greedy decoding, at most 2000 tokens per text and 4096 new tokens. Few-shot follows Section 3.1 with balanced training pairs and model-written reasoning towards 0.9 or 0.1, as earlier chat turns.
- Added to the prompt is a request to end with the score in a fixed form. Answers without a readable score get 0.5.
- Threshold at the EER among the scores that occur. The interpolated EER falls between two coarse score values and acts like the higher one.
- Model: an open-weight chat model behind an OpenAI-compatible server instead of gpt-3.5-turbo, set with `PROMPTAV_API_BASE`. Hidden thinking is off. With thinking on or 1024 new tokens, answers ended before the score. The local backend loads gemma-3-12b-it with vLLM.
- German: German prompt with the same structure and variables and localized examples.
- Stochastic through the served model, which is not deterministic at temperature 0. Few-shot was not usable in a first test.

## SELMA

Marcus Ma, Duong Minh Le, Junmo Kang, Yao Dou, John Cadigan, Dayne Freitag, Alan Ritter and Wei Xu. CROSSNEWS: A Cross-Genre Authorship Verification and Attribution Benchmark. AAAI 2025.

- Both texts are embedded with an instruction-tuned embedding model, one of them with the instruction prepended. The score is the cosine similarity.
- intfloat/e5-mistral-7b-instruct in bfloat16, instruction "Retrieve stylistically similar text", first 5000 characters and at most 1024 tokens, normalized embeddings. The prompted side is drawn per pair with seed 1.
- No German adaptation, the model is multilingual.

## OSST

Pablo Miralles-González, Javier Huertas-Tato, Alejandro Martín and David Camacho. LLM One-Shot Style Transfer for Authorship Attribution and Verification. arXiv 2510.13302. https://github.com/pablomiralles22/OSST

- An instruction-tuned LLM rewrites each text in a neutral style. A base LLM restores the original from it, once with the other text as example. The score is the mean log-probability of the original, standardized against anchor texts as examples and averaged over both directions.
- Base model gemma-3-4b-pt, neutralizer gemma-3-12b-it, prompt neutral, z-score against 10 anchors from the training corpus, at most 512 tokens per target text.
- German: the neutralizer writes German.
- Stochastic through the sampling of the neutralizer, `--seed` fixes it.
- The neutralizer alone has 23 GB of weights.

## Comparison with avlib

AV-Suite runs the methods of avlib. State of the avlib master branch on 4 December 2026:

- COAV: identical distances on random texts with orders 4, 5 and 7. AV-Suite uses order 7.
- FeVec: identical features. avlib tunes alpha with 1 instead of 15 iterations and fixes the validation split at seed 42.
- DV: identical German features. avlib tunes C by cross-validation and counts a document once per case it occurs in.
- StyloSpeaker: identical.
- LambdaG: same procedure, base 10 instead of 2. avlib defaults to seed 42.
- PromptAV: same prompts, parser and threshold, restructured. SELMA and OSST: unchanged.
- EER threshold: identical.
