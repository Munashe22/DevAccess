# Swahili review

For our Swahili reviewer:

The Swahili questions were drafted by an AI, not written by a person, so mistakes were expeccted. Your job is to make each one read as a natural request from a Swahili
speaker, not a literal translation of the English.

## What each column is

| Column | Meaning |
|---|---|
| `id`, `turn` | Which question. `turn` is blank for single questions and 1 to 3 for conversations. Do not edit |
| `domain`, `country` | Context. Do not edit |
| `question_en` | What the question means in English. Do not edit |
| `question_sw_draft` | The AI draft. Do not edit |
| `verdict` | Fill this in. `ok` if the draft is fine as it stands, `fixed` if you changed it |
| `corrected_sw` | Required when the verdict is `fixed`. Your full corrected version |
| `notes` | Optional. Anything useful, such as a term you were unsure about |

Leave `verdict` blank for any row you have not reviewed. Those stay draft.

## Rules

1. Keep the same meaning as `question_en`. If the English itself is wrong or unclear,
   say so in `notes` and do not guess.
2. Project names stay in English inside quotes, such as "Water Sector Support Project",
   because the documents use those names.
3. Use the words a Tanzanian or Kenyan speaker would use for the topic. If the two
   differ, note it. Write the version most people would understand.
4. For conversation turns, follow-up questions (like "And how does Kenya compare?")
   should sound like something a person says after the previous turn, so read the
   earlier turns of the same `id` first.
5. Do not shorten or simplify a question to make it easier to answer.

## After the review

Send the file back. We run the import, which records your name and the date, and
marks reviewed questions as validated.
