# Model evaluation gate

The voice engine must be selected by measured pilot results, not by model popularity.

Score English and Hungarian separately on:
- identity similarity to the speaker;
- natural accent and vowel quality;
- intelligibility and consonant accuracy;
- prosody, pauses and sentence rhythm;
- emotion control without exaggerated or artificial pitch;
- consistency across paragraphs;
- latency, memory use and reproducibility;
- license, privacy and whether inference is genuinely local.

Keep a fixed evaluation set of sentences that are not used for any later adaptation. Include Hungarian long/short vowels (a/á, e/é, i/í, o/ó, ö/ő, u/ú, ü/ű), consonants and clusters (gy, ny, ty, sz, zs, cs), compounds and questions.

A model that performs well in English but poorly in Hungarian is not an acceptable bilingual solution. A hosted model may be considered only after its data-handling terms are reviewed and the user explicitly approves sending voice data.
