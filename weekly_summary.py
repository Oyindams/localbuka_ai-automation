import csv
import json
import os
import smtplib
from collections import Counter
from datetime import datetime
from email.mime.text import MIMEText
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GMAIL_ADDRESS = os.getenv("GMAIL_ADDRESS")
GMAIL_APP_PASSWORD = os.getenv("GMAIL_APP_PASSWORD")
ALERT_RECIPIENT = os.getenv("ALERT_RECIPIENT_EMAIL", GMAIL_ADDRESS)

PROCESSED_FILE = "reviews_processed.csv"
REPORT_OUTPUT_FILE = "weekly_summary_report.txt"

client = genai.Client(api_key=GEMINI_API_KEY)


class WeeklyInsights(BaseModel):
    top_3_complaints: list[str] = Field(
        description="Top 3 recurring customer complaints summarized clearly in 1 sentence each."
    )
    suggested_action: str = Field(
        description="One concrete, high-impact action item the LocalBuka operations team should take this week."
    )


def generate_weekly_summary():
    if not os.path.exists(PROCESSED_FILE):
        print(f" '{PROCESSED_FILE}' not found. Run triage_workflow.py first.")
        return

    rows = []
    with open(PROCESSED_FILE, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if not rows:
        print("No processed reviews found.")
        return

    total_reviews = len(rows)
    sentiment_counts = Counter(r.get("sentiment", "unknown").lower() for r in rows)
    topic_counts = Counter(r.get("main_topic", "unknown").lower() for r in rows)
    urgent_count = sum(1 for r in rows if r.get("urgency", "").lower() == "high")

    negative_reviews = [
        f"- [{r['restaurant_name']}] ({r['main_topic']}): {r['review_text']}"
        for r in rows
        if r.get("sentiment", "").lower() in ("negative", "neutral") and r.get("review_text")
    ]

    prompt = (
        "You are an operations analyst for LocalBuka, a food discovery platform. "
        "Based on these customer reviews from this week, identify the top 3 recurring complaints "
        "and recommend 1 practical action item for the team.\n\n"
        "Reviews:\n" + "\n".join(negative_reviews)
    )

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=WeeklyInsights,
            temperature=0.2,
        ),
    )
    insights = WeeklyInsights(**json.loads(response.text))

    report_date = datetime.now().strftime("%Y-%m-%d")
    complaints_formatted = "\n".join(
        f"  {i}. {item}" for i, item in enumerate(insights.top_3_complaints, start=1)
    )

    report_text = f"""
LOCALBUKA WEEKLY CUSTOMER FEEDBACK SUMMARY ({report_date})


1. OVERVIEW METRICS
- Total Reviews Processed: {total_reviews}
- Positive: {sentiment_counts.get('positive', 0)} ({round(sentiment_counts.get('positive', 0)/total_reviews*100)}%)
- Negative: {sentiment_counts.get('negative', 0)} ({round(sentiment_counts.get('negative', 0)/total_reviews*100)}%)
- Neutral:  {sentiment_counts.get('neutral', 0)} ({round(sentiment_counts.get('neutral', 0)/total_reviews*100)}%)
- High-Urgency Flags: {urgent_count}

2. TOP TOPICS MENTIONED
{chr(10).join(f'- {topic.title()}: {count}' for topic, count in topic_counts.most_common())}

3. TOP 3 RECURRING COMPLAINTS
{complaints_formatted}

4. SUGGESTED TEAM ACTION FOR THIS WEEK
-> {insights.suggested_action}

"""

    # Save report locally
    with open(REPORT_OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)

    # Send report via Gmail
    msg = MIMEText(report_text, "plain", "utf-8")
    msg["Subject"] = f" LocalBuka Weekly Feedback Summary ({report_date})"
    msg["From"] = GMAIL_ADDRESS
    msg["To"] = ALERT_RECIPIENT

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(GMAIL_ADDRESS, GMAIL_APP_PASSWORD)
        server.sendmail(GMAIL_ADDRESS, [ALERT_RECIPIENT], msg.as_string())

    print(f" Weekly summary saved to '{REPORT_OUTPUT_FILE}' and emailed to {ALERT_RECIPIENT}!")


if __name__ == "__main__":
    generate_weekly_summary()