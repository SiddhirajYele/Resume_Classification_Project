
import re
from datetime import date


# --------------------------------------------------
# DATE PATTERNS
# --------------------------------------------------

MONTHS = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12
}

MONTH_PATTERN = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
    r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)

DATE_TOKEN = (
    rf"(?:{MONTH_PATTERN}\s+\d{{4}}|"
    r"\d{1,2}[/-]\d{4}|"
    r"\d{4})"
)

END_TOKEN = (
    rf"(?:{DATE_TOKEN}|Present|Current|Now|Till Date)"
)

DATE_RANGE_PATTERN = re.compile(
    rf"(?P<start>{DATE_TOKEN})"
    rf"\s*(?:-|–|—|to|through|until)\s*"
    rf"(?P<end>{END_TOKEN})",
    re.IGNORECASE
)


# --------------------------------------------------
# CONVERT DATE TO MONTH INDEX
# --------------------------------------------------

def parse_date(value, is_end=False):

    value = value.strip().lower()

    current_date = date.today()

    if value in {"present", "current", "now", "till date"}:
        return current_date.year * 12 + current_date.month - 1

    # Month name and year: January 2022
    month_match = re.fullmatch(
        rf"({MONTH_PATTERN})\s+(\d{{4}})",
        value,
        re.IGNORECASE
    )

    if month_match:

        month_name = month_match.group(1).lower()
        year = int(month_match.group(2))

        month = MONTHS[month_name]

        return year * 12 + month - 1

    # Numeric month and year: 01/2022 or 01-2022
    numeric_match = re.fullmatch(
        r"(\d{1,2})[/-](\d{4})",
        value
    )

    if numeric_match:

        month = int(numeric_match.group(1))
        year = int(numeric_match.group(2))

        if 1 <= month <= 12:
            return year * 12 + month - 1

        return None

    # Year only: 2022
    year_match = re.fullmatch(r"\d{4}", value)

    if year_match:

        year = int(value)

        # A year-only start means January.
        # A year-only end means December.
        month = 12 if is_end else 1

        return year * 12 + month - 1

    return None


# --------------------------------------------------
# CALCULATE EXPERIENCE WITHOUT DOUBLE COUNTING
# --------------------------------------------------

def calculate_months(ranges):

    if not ranges:
        return 0

    ranges = sorted(ranges)

    merged = []

    for start, end in ranges:

        if not merged or start > merged[-1][1] + 1:

            merged.append([start, end])

        else:

            merged[-1][1] = max(
                merged[-1][1],
                end
            )

    total = sum(
        end - start + 1
        for start, end in merged
    )

    return total


def format_experience(total_months):

    years = total_months // 12
    months = total_months % 12

    parts = []

    if years:
        parts.append(
            f"{years} year{'s' if years != 1 else ''}"
        )

    if months:
        parts.append(
            f"{months} month{'s' if months != 1 else ''}"
        )

    if not parts:
        return "Less than 1 month / Not detected"

    return " ".join(parts)


# --------------------------------------------------
# EXPERIENCE DETECTION
# --------------------------------------------------

def analyze_experience(text):

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    employment_ranges = []
    internship_ranges = []
    all_ranges = []
    experiences = []
    seen = set()

    for index, line in enumerate(lines):

        matches = list(
            DATE_RANGE_PATTERN.finditer(line)
        )

        for match in matches:

            start_text = match.group("start")
            end_text = match.group("end")

            start = parse_date(start_text)
            end = parse_date(end_text, is_end=True)

            if start is None or end is None:
                continue

            if end < start:
                continue

            # Prevent duplicate date ranges on the same line.
            unique_key = (
                index,
                start,
                end
            )

            if unique_key in seen:
                continue

            seen.add(unique_key)

            # Check nearby lines for internship keywords.
            context_start = max(0, index - 1)
            context_end = min(len(lines), index + 2)

            context = " ".join(
                lines[context_start:context_end]
            ).lower()

            is_internship = any(
                keyword in context
                for keyword in [
                    "intern",
                    "internship",
                    "trainee",
                    "industrial training"
                ]
            )

            # Extract possible job title/company text.
            description = DATE_RANGE_PATTERN.sub(
                "",
                line
            ).strip(" -–—|,:")

            if not description and index > 0:
                description = lines[index - 1]

            experience_type = (
                "Internship"
                if is_internship
                else "Employment"
            )

            duration_months = end - start + 1

            experience = {
                "Description": description or "Not identified",
                "Start Date": start_text,
                "End Date": end_text,
                "Type": experience_type,
                "Duration": format_experience(duration_months),
                "Source Line": line
            }

            experiences.append(experience)

            all_ranges.append((start, end))

            if is_internship:
                internship_ranges.append((start, end))
            else:
                employment_ranges.append((start, end))

    # Merge overlapping periods to avoid double counting.
    employment_months = calculate_months(
        employment_ranges
    )

    internship_months = calculate_months(
        internship_ranges
    )

    combined_months = calculate_months(
        all_ranges
    )

    return {
        "total_experience_months": employment_months,
        "internship_months": internship_months,
        "combined_experience_months": combined_months,
        "total_experience": format_experience(employment_months),
        "internship_experience": format_experience(internship_months),
        "combined_experience": format_experience(combined_months),
        "experience_count": len(experiences),
        "experiences": experiences
    }
