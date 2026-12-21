# Cert Flashcards

**Live:** [mishalsclouddumps.streamlit.app](https://mishalsclouddumps.streamlit.app/)

> Hosted on Streamlit Community Cloud: if the app has been idle it may show a "wake up" screen first; click it and give it a few seconds.

An interactive [Streamlit](https://streamlit.io) flashcard app for practising cloud certification exam questions.

| Exam | File | Questions |
| --- | --- | ---: |
| AWS Certified Cloud Practitioner (CLF-C02) | `data/aws-clf-c02.json` | 1780 |
| Azure Administrator (AZ-104) | `data/az-104.json` | 216 |
| Google Cloud Associate Cloud Engineer | `data/gcp-ace.json` | 183 |
| Google Cloud Professional Cloud Architect | `data/gcp-pca.json` | 898 |
| Google Cloud Professional ML Engineer | `data/gcp-pmle.json` | 1125 |

## Features

- Filter by exam (section), official exam domain, card status (`All`, `Unanswered`, `Wrong`, `Due for Review`, `Bookmarked`), keyword/ID search, **Random shuffle**, or **Smart review** (due & missed cards first) with an optional repeatable shuffle seed
- Instant Flashcard answer verification after a 5-second dwell cache in browser `localStorage`, plus keyboard shortcuts (**1–9** select, **Enter** check, **S** reveal, **N**/**P** or **←**/**→** navigate)
- Spaced repetition (SM-2) review scheduling (`Again` / `Hard` / `Good` / `Easy`), bookmarks, and persistent personal notes per question — stored per user in browser `localStorage` so each user keeps private metrics, progress, and practice exam history
- **AI detailed explanations & follow-up tutor (Gemini + Supabase Storage)**: automatically generates and stores detailed explanations asynchronously when you miss a question (cached in Supabase Storage across questions), lets you generate explanations on demand after a correct answer, ask follow-up questions in-card, and browse & export all saved explanations to Markdown
- **Timed Practice Exams**: weighted across official exam domains for all 5 certifications, with a live countdown timer, mark-for-review, browser-local session saves, and one-click batch explanations for missed questions
- **AI Cheat Sheets & Readiness Analytics**: domain-weighted readiness vs. the 70% pass benchmark, streaks, rolling accuracy, weakest topics with direct drill shortcuts, and JSON backup/restore + Markdown exports
- Light and dark mode (follows your system setting)

## Quick start

Requires Python 3.9+.

```bash
git clone https://github.com/zayn0001/cloud-certification-dumps.git
cd cloud-certification-dumps
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Fill in GEMINI_API_KEY and SUPABASE_SECRET_KEY
streamlit run main.py
```

The app opens at http://localhost:8501.

For Streamlit Community Cloud, add the keys from `.streamlit/secrets.toml.example` under **App Settings -> Secrets**. Explanations are persisted in the shared Supabase project's `default` storage bucket under the `cloud-certification-dumps/` prefix.

You can also open the repo in GitHub Codespaces or a VS Code Dev Container: the app starts on its own (see `.devcontainer/`).

## Question format

Each file in `data/` is a JSON array of questions for **one** exam. Every question has exactly these fields:

```json
{
  "question_id": "gcp-ace-0001",
  "prompt": "Which storage class should you use for backups accessed less than once a year?",
  "answers": [
    { "text": "Standard", "isCorrect": false, "explanation": "" },
    { "text": "Archive", "isCorrect": true, "explanation": "Archive is the cheapest class for data accessed less than once a year." }
  ],
  "tags": [],
  "question_choice_type": "multiple_choice",
  "section_name": "Google Cloud Associate Cloud Engineer",
  "bloom_level": "",
  "idea_text": ""
}
```

| Field | Rules |
| --- | --- |
| `question_id` | Unique across all files: `<file prefix>-<4-digit number>` |
| `prompt` | Self-contained: don't refer to exhibits, tables or case studies that aren't included in the text |
| `answers` | At least 2, no duplicate `text`, at least one with `isCorrect: true` |
| `question_choice_type` | `multiple_choice` if exactly one answer is correct, `multiple_select` if more than one |
| `section_name` | The same for every question in a file. It appears in the app's section filter |
| `tags`, `bloom_level`, `idea_text`, `explanation` | Optional content; leave as `[]` or `""` if unused |

## Adding or editing questions

1. Edit an existing file in `data/`, or add a new `data/<exam>.json` for a new exam.
2. Run the validator:

   ```bash
   python validate.py
   ```

   It checks the schema, answer keys, choice types, unique IDs and duplicates.

## Disclaimer

This is an unofficial study aid, not affiliated with or endorsed by Amazon Web Services, Microsoft or Google. The AWS Cloud Practitioner questions are original practice questions written against the public CLF-C02 exam guide, not real exam content. Answers may be wrong or out of date, so always check them against the official documentation.
