* LocalBuka AI Feedback Triage & Weekly Summary Automation

An automated Python + Gemini AI pipeline that reads customer restaurant reviews, classifies sentiment, topic, and urgency, drafts polite human-approved replies, sends real-time Gmail alerts for negative or urgent feedback, and generates a scheduled weekly executive summary.

* Project Structure

- `reviews_input.csv` — 19 invented sample reviews (15 varied restaurant reviews including Nigerian Pidgin and urgent complaints, plus 4 edge-case tests).
- `triage_workflow.py` — Part 1 & Part 2 core workflow: duplicate prevention, bad-input guardrails, structured Gemini classification, retry/fallback error handling, Gmail alerts, and human-in-the-loop approval status.
- `reviews_processed.csv` — Output table containing structured AI classifications and draft replies awaiting human approval.
- `weekly_summary.py` — Part 3 workflow that aggregates weekly metrics, extracts the top 3 recurring complaints and 1 suggested team action, saves `weekly_summary_report.txt`, and emails the report via Gmail.
- `weekly_summary_report.txt` — Generated weekly summary report.
- `screenshots/` — Visual evidence of workflow runs, edge-case handling, retry recovery, Gmail alerts, and scheduled trigger setup.
- `REFLECTION.md` — Written answers to Part 4 reflection questions.

* Setup & How to Run

1. **Install dependencies:**
   ```bash
   pip install google-genai python-dotenv

   