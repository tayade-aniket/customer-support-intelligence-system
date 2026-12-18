"""
Synthetic customer support ticket generator.

What this module does:
    Creates a reproducible synthetic dataset of 700 customer support tickets
    for the fictional NovaCart store and saves it to data/raw/support_tickets.csv.

Why it is needed:
    Provides clean, privacy-safe training and EDA data with no personal
    information, real emails, or proprietary company records.

How it works:
    Uses a fixed random seed (42) and varied phrasing pools per category.
    A small fraction (~8%) of tickets intentionally blend wording from a
    related secondary category to mimic real-world ambiguity so baseline
    model metrics are realistic rather than trivially perfect.

Input:
    None (configuration constants are defined below).

Output:
    data/raw/support_tickets.csv with columns:
    ticket_id, subject, description, category, priority, expected_status
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

RANDOM_SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "support_tickets.csv"

# Target counts create a realistic, moderately imbalanced 700-ticket dataset.
CATEGORY_COUNTS = {
    "Technical Support": 135,
    "Billing": 120,
    "Account Management": 105,
    "Refunds and Returns": 100,
    "Shipping and Delivery": 100,
    "Product Information": 80,
    "General Inquiry": 60,
}

HARDWARE_PRODUCTS = [
    "AuraBuds wireless earbuds",
    "PulseWatch smartwatch",
    "DockPro USB-C hub",
    "SwiftKey mechanical keyboard",
    "VoltMini 30W charger",
    "ClearCam HD webcam",
    "PocketDrive 1TB SSD",
]

ALL_PRODUCTS = HARDWARE_PRODUCTS + ["NovaCart Plus membership"]

OPENINGS = [
    "Hi support team,",
    "Hello,",
    "Good morning,",
    "Hey there,",
    "Hi,",
    "",
]

CLOSINGS = [
    "Could you please help me look into this?",
    "Thanks in advance for your assistance.",
    "Please let me know the next steps.",
    "I would appreciate a quick update.",
    "Let me know what information you need from me.",
    "Thank you!",
]

# Each category has subjects, core issue sentences, and extra context snippets.
CATEGORY_CONTENT = {
    "Billing": {
        "subjects": [
            "Charged twice on my credit card",
            "Question about my monthly invoice",
            "Renewal payment failed notification",
            "Need PDF receipt for recent purchase",
            "Unexpected charge from NovaCart",
            "How to cancel NovaCart Plus billing",
            "Promo code did not apply at checkout",
            "Switching from monthly to annual billing",
            "Pending authorization charge still showing",
            "Card declined when renewing plan",
        ],
        "issues": [
            "I noticed two identical pending charges for my {product} order on my bank statement.",
            "My credit card renewal for the {product} failed and I received an email saying my plan may pause.",
            "I cannot find the downloadable PDF invoice under Billing History for tax reimbursement.",
            "I was billed $9.99 even though I tried to switch to the annual subscription tier.",
            "A promo code I entered disappeared before payment completed and I paid the full amount.",
            "My statement shows a charge for NovaCart Plus after I believed auto-renewal was turned off.",
            "I want to update my Visa card details so the next billing cycle does not fail.",
            "I need clarification on the sales tax line item shown on my latest receipt.",
            "Apple Pay failed twice during checkout and now I see a temporary hold on my card.",
            "Could you explain whether PayPal and gift cards can be combined for one payment?",
        ],
        "details": [
            "The charge happened yesterday afternoon.",
            "The amount shown is $89.00 on my statement.",
            "I already checked my bank app and it still says pending.",
            "Please do not charge me again while this is being checked.",
            "I placed the order about 3 days ago.",
            "This is for my annual plan renewal.",
        ],
        "priorities": [("High", 0.35), ("Medium", 0.50), ("Low", 0.15)],
        "statuses": ["Open", "Pending Review", "Resolved"],
    },
    "Technical Support": {
        "subjects": [
            "Device will not pair via Bluetooth",
            "Mobile app keeps crashing on startup",
            "Firmware update stuck at 99 percent",
            "Only left earbud has audio",
            "Keyboard losing wireless connection",
            "Watch battery draining rapidly",
            "USB-C hub not detecting external monitor",
            "Charging case light will not turn on",
            "Webcam flickering during video calls",
            "App freezes after latest update",
        ],
        "issues": [
            "My {product} disconnects every few minutes and refuses to stay paired with my phone.",
            "After updating the mobile app yesterday, it crashes immediately when I open it.",
            "The firmware update for my {product} has been stuck at 99% for over twenty minutes.",
            "Only the left side of my {product} produces sound while the right side stays completely silent.",
            "My {product} stops responding whenever I plug in an external 4K display.",
            "I tried three different USB-C cables but the {product} will not charge at all.",
            "Clearing the cache did not stop the error message from appearing when I launch the app.",
            "Audio cuts out briefly whenever I walk more than a meter away from my laptop.",
            "My laptop fails to detect the {product} over the 2.4 GHz dongle after sleep mode.",
            "The charging indicator blinks red and then turns off immediately.",
        ],
        "details": [
            "I am using Android 14 on a Pixel phone.",
            "I am running Windows 11 with the latest updates.",
            "I already restarted the device and toggled Bluetooth off and on.",
            "The battery is above 60%.",
            "This started right after the most recent app release.",
            "It worked normally last week.",
        ],
        "priorities": [("High", 0.30), ("Medium", 0.50), ("Low", 0.20)],
        "statuses": ["Open", "Escalated", "Resolved"],
    },
    "Account Management": {
        "subjects": [
            "Cannot reset my forgotten password",
            "Need to change my account email",
            "Verification link expired",
            "How to enable two-factor authentication",
            "Locked out after changing phone number",
            "Request to delete my account",
            "Update saved shipping addresses",
            "Not receiving 2FA SMS codes",
            "Email notification preferences not saving",
            "Sign-in keeps redirecting to login page",
        ],
        "issues": [
            "The password reset email link told me it expired even though I clicked it shortly after requesting.",
            "I want to change the email address linked to my profile because I no longer use my old inbox.",
            "I am trying to turn on two-factor authentication with an authenticator app under Security settings.",
            "I lost access to my old phone number and cannot receive the SMS verification code to sign in.",
            "Please explain how I can permanently delete my account and personal profile information.",
            "My new default address keeps reverting back to my old apartment when I refresh Profile Settings.",
            "I unsubscribed from promotional emails, but I still want order notifications delivered.",
            "Every time I enter my correct credentials, the site sends me right back to the login form.",
            "The confirmation link sent to my new email address never arrived in my inbox or spam folder.",
            "I need help updating my account name after a spelling mistake during signup.",
        ],
        "details": [
            "I tried both Chrome and Safari on my laptop.",
            "I waited more than 30 minutes before checking my email.",
            "I checked my spam and junk folders already.",
            "Caps Lock is definitely turned off.",
            "This affects my NovaCart Plus profile.",
            "I do not have access to my old recovery phone.",
        ],
        "priorities": [("High", 0.25), ("Medium", 0.50), ("Low", 0.25)],
        "statuses": ["Open", "Pending Verification", "Resolved"],
    },
    "Refunds and Returns": {
        "subjects": [
            "Requesting a refund for damaged item",
            "How to print a return shipping label",
            "Return delivered but refund not received",
            "Can I return opened earbuds",
            "Exchange item for a different color",
            "Refund amount lower than expected",
            "30-day return window question",
            "Return label expired before drop-off",
            "Refund status for cancelled annual plan",
            "Wrong item arrived in my box",
        ],
        "issues": [
            "My {product} arrived with a cracked box and a scratch, so I would like to return it for a refund.",
            "Tracking shows my returned {product} reached your warehouse 8 business days ago, but I see no refund yet.",
            "I downloaded a prepaid return label two weeks ago and now it says expired before I could drop it off.",
            "Am I charged the $6.99 return shipping label fee if I simply changed my mind about the {product}?",
            "I want to exchange my black {product} for the silver version and want to know how exchanges work.",
            "I received a partial refund that is lower than what I paid and want to understand the deduction.",
            "I opened the foam ear tips on my {product} to test fit — can I still send them back?",
            "I ordered the {product} 35 days ago as a NovaCart Plus member and need to start a return.",
            "You shipped the wrong color {product} and I need a free return label plus a replacement.",
            "I bought an annual NovaCart Plus plan 6 days ago and haven't used any perks — can I get a refund?",
        ],
        "details": [
            "I still have the original box and all included cables.",
            "The item was barely tested once at my desk.",
            "I checked my original Visa card statement and nothing has posted.",
            "I prefer a full refund back to my original payment method.",
            "I noticed the item was not marked Final Sale.",
            "The carrier drop-off receipt is ready if needed.",
        ],
        "priorities": [("High", 0.25), ("Medium", 0.55), ("Low", 0.20)],
        "statuses": ["Open", "Pending Inspection", "Resolved"],
    },
    "Shipping and Delivery": {
        "subjects": [
            "Package marked delivered but missing",
            "Tracking number has not updated",
            "Express shipping order is delayed",
            "International customs fees question",
            "Need to change delivery address",
            "When will my order ship",
            "Lost package carrier trace request",
            "Do you ship to the United Kingdom",
            "Order stuck in Packed status",
            "Free shipping threshold question",
        ],
        "issues": [
            "My {product} tracking shows Delivered yesterday afternoon, but nothing is on my porch or with neighbors.",
            "The carrier tracking link for my {product} has shown no movement for 6 consecutive business days.",
            "I paid $14.99 for 2-day Express shipping on my {product}, yet it still has not arrived.",
            "I live in Canada and want to know whether VAT and import duties are included at checkout.",
            "I placed my order 20 minutes ago and entered the wrong apartment number — can I update the address?",
            "Does ordering before 2:00 PM ET guarantee same-day warehouse processing for my {product}?",
            "My international parcel heading to Germany has had no tracking scan for 11 business days.",
            "How much more do I need to add to my cart to qualify for free standard domestic shipping?",
            "The tracking page only shows label created even though I received the dispatch email 3 days ago.",
            "Can I switch an already shipped {product} to Overnight delivery?",
        ],
        "details": [
            "I checked the mailroom and asked my building front desk.",
            "I ordered on a Friday evening.",
            "The destination is a residential address.",
            "No delivery attempt slip was left.",
            "My order total was $48.50 before tax.",
            "The status currently reads In Transit.",
        ],
        "priorities": [("High", 0.35), ("Medium", 0.45), ("Low", 0.20)],
        "statuses": ["Open", "Carrier Trace", "Resolved"],
    },
    "Product Information": {
        "subjects": [
            "Warranty length on electronics",
            "PulseWatch water resistance details",
            "DockPro 4K monitor compatibility",
            "Does NovaCart Plus extend warranty",
            "Keyboard wireless connectivity options",
            "AuraBuds compatibility with Windows",
            "What does the 1-year warranty cover",
            "Benefits included in NovaCart Plus",
            "Does warranty cover accidental drops",
            "Bluetooth version supported by earbuds",
        ],
        "issues": [
            "Can you confirm whether the {product} works with macOS and Windows 11 laptops?",
            "How long is the manufacturer warranty for the {product} if I also subscribe to NovaCart Plus?",
            "Does the limited warranty cover accidental screen cracks or liquid spills?",
            "Is the PulseWatch safe for swimming in a pool or taking it scuba diving?",
            "What host port specifications do I need for the DockPro USB-C hub to drive a 4K external monitor?",
            "Can the SwiftKey mechanical keyboard connect via both Bluetooth and a wired USB-C cable?",
            "What exact perks are included when upgrading to the $89 annual NovaCart Plus plan?",
            "Which Bluetooth version do the AuraBuds support and do they work on iOS 15?",
            "How do I file a warranty claim if a product develops a defect after six months?",
            "Is a replacement unit or store credit offered if a warranted item is discontinued?",
        ],
        "details": [
            "I am comparing options before placing an order.",
            "I want to make sure it fits my home office setup.",
            "I mainly use an iPhone and a work laptop.",
            "Looking for official policy details before buying.",
            "I plan to use it daily while traveling.",
        ],
        "priorities": [("High", 0.05), ("Medium", 0.35), ("Low", 0.60)],
        "statuses": ["Open", "Answered", "Resolved"],
    },
    "General Inquiry": {
        "subjects": [
            "Question about corporate bulk orders",
            "Do you have physical retail stores",
            "Student discount availability",
            "Feedback on recent shopping experience",
            "Where can I read your policies",
            "How to contact customer support hours",
            "Gift card expiration question",
            "Partnership and media contact",
            "Upcoming holiday sales schedule",
            "Accessibility features on your website",
        ],
        "issues": [
            "I am buying equipment for a small team and wondered whether NovaCart offers wholesale discounts.",
            "Do you operate any walk-in retail stores where I can try the {product} before buying?",
            "Are there any student or educator discounts available for first-time customers?",
            "I just wanted to share positive feedback about how easy the checkout process felt last week.",
            "Where can I find links to your shipping, warranty, and return policies all in one place?",
            "What are your live support team's operating hours on weekends and public holidays?",
            "Do you offer eco-friendly gift wrapping messages when sending a {product} as a present?",
            "Who should I reach out to regarding a university club sponsorship or media review unit?",
            "Could you tell me if gift cards can be used across multiple separate orders?",
            "Will there be any new color options released later this year for the {product}?",
        ],
        "details": [
            "No urgent issue — just gathering information.",
            "I could not find this answer in the FAQ page.",
            "Thanks for taking the time to read this.",
            "Planning ahead for next month.",
            "Appreciate any general guidance you can share.",
        ],
        "priorities": [("High", 0.05), ("Medium", 0.25), ("Low", 0.70)],
        "statuses": ["Open", "Answered", "Resolved"],
    },
}

# Small cross-category ambiguity snippets (simulates realistic noisy tickets).
CROSS_CATEGORY_NOTES = {
    "Billing": [
        "Also I may cancel my order if this charge isn't clarified.",
        "I noticed this while checking my refund history.",
    ],
    "Refunds and Returns": [
        "The billing charge still shows on my credit card statement.",
        "The return tracking number hasn't moved since drop-off.",
    ],
    "Shipping and Delivery": [
        "If it is lost I will just ask for a full refund instead.",
        "I was charged for express shipping on my invoice.",
    ],
    "Technical Support": [
        "I keep getting signed out of my account when the app reloads.",
        "If this isn't fixable I might need to claim the warranty.",
    ],
    "Account Management": [
        "The app crashes right after I type in my password reset code.",
        "I also want to make sure my subscription billing stops.",
    ],
    "Product Information": [
        "Is this covered if I need to return or exchange it later?",
        "Does it include free shipping under NovaCart Plus?",
    ],
    "General Inquiry": [
        "Can you also share how your standard delivery works?",
        "I also wondered how refunds work if a gift doesn't fit.",
    ],
}


def _weighted_choice(options: list[tuple[str, float]], rng: random.Random) -> str:
    labels = [label for label, _ in options]
    weights = [weight for _, weight in options]
    return rng.choices(labels, weights=weights, k=1)[0]


def generate_tickets(seed: int = RANDOM_SEED) -> list[dict[str, str]]:
    """Generate a reproducible list of synthetic customer support tickets."""
    rng = random.Random(seed)
    tickets: list[dict[str, str]] = []

    for category, count in CATEGORY_COUNTS.items():
        cfg = CATEGORY_CONTENT[category]
        # Only use physical hardware items for categories where software/plans wouldn't make sense.
        product_pool = ALL_PRODUCTS if category == "Billing" else HARDWARE_PRODUCTS
        for _ in range(count):
            product = rng.choice(product_pool)
            subject = rng.choice(cfg["subjects"])
            opening = rng.choice(OPENINGS)
            issue = rng.choice(cfg["issues"]).format(product=product)
            detail = rng.choice(cfg["details"])
            closing = rng.choice(CLOSINGS)

            # ~10% of tickets include a subtle overlapping note from a related topic.
            parts = [part for part in [opening, issue, detail] if part]
            if rng.random() < 0.10:
                parts.append(rng.choice(CROSS_CATEGORY_NOTES[category]))
            parts.append(closing)

            description = " ".join(parts)
            priority = _weighted_choice(cfg["priorities"], rng)
            expected_status = rng.choice(cfg["statuses"])

            tickets.append(
                {
                    "subject": subject,
                    "description": description,
                    "category": category,
                    "priority": priority,
                    "expected_status": expected_status,
                }
            )

    # Shuffle deterministically and assign sequential IDs.
    rng.shuffle(tickets)
    rows: list[dict[str, str]] = []
    for idx, ticket in enumerate(tickets, start=1):
        rows.append(
            {
                "ticket_id": f"TKT-{idx:04d}",
                "subject": ticket["subject"],
                "description": ticket["description"],
                "category": ticket["category"],
                "priority": ticket["priority"],
                "expected_status": ticket["expected_status"],
            }
        )
    return rows


def main() -> None:
    if OUTPUT_PATH.exists() and "--force" not in __import__("sys").argv:
        print(
            f"SKIPPED: '{OUTPUT_PATH}' already exists. "
            "Pass --force only if you intentionally want to overwrite your dataset."
        )
        return

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rows = generate_tickets()

    fieldnames = [
        "ticket_id",
        "subject",
        "description",
        "category",
        "priority",
        "expected_status",
    ]
    with OUTPUT_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} synthetic tickets at: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
