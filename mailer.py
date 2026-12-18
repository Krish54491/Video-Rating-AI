"""Sends finished reviews by email through Resend."""
import base64
import os
import re

import httpx

import review as reviews

# Plain addresses only: no display names, lists or line breaks.
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,24}")


def is_set_up():
    return bool(os.getenv("RESEND_API_KEY") and os.getenv("EMAIL_FROM"))


def valid_email(address):
    return isinstance(address, str) and len(address) <= 254 and bool(_EMAIL.fullmatch(address))


def _send(message):
    response = httpx.post("https://api.resend.com/emails", json={"from": os.environ["EMAIL_FROM"], **message},
                          headers={"Authorization": f"Bearer {os.environ['RESEND_API_KEY']}"}, timeout=20)
    response.raise_for_status()


def send_review(to, review, transcript):
    message = {
        "to": [to],
        "subject": "Your AI Video Rater review is ready",
        "html": "<h2>Your video review</h2>" + reviews.as_html(review)
                + "<p>You asked for this review at krish544.com. Your video has been deleted from the server.</p>",
        "text": "Your video review\n\n" + reviews.as_text(review),
    }
    if transcript:
        message["attachments"] = [{"filename": "transcript.txt",
                                   "content": base64.b64encode(transcript.encode()).decode()}]
    _send(message)


def send_failure(to, reason):
    _send({"to": [to], "subject": "Your video couldn't be rated",
           "text": f"Sorry, your video couldn't be rated.\n\n{reason}\n\nYou can try again at https://krish544.com"})
