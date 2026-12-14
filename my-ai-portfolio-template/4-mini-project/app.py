import json
import os
import re
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from groq import Groq

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
load_dotenv()

st.set_page_config(
    page_title="AI Real Estate Analyzer",
    page_icon="🏡",
    layout="wide",
)

PRIMARY_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-120b")
API_KEY = os.getenv("GROQ_API_KEY", "").strip()

REQUIRED_COLUMNS = ["price", "area", "locality"]
COLUMN_ALIASES = {
    "price": [
        "price", "property_price", "sale_price", "amount", "cost",
        "price_inr", "price (inr)", "price_rs", "price_lakhs",
    ],
    "area": [
        "area", "sqft", "sq_ft", "square_feet", "builtup_area",
        "built_up_area", "carpet_area", "size", "area_sqft",
    ],
    "locality": [
        "locality", "location", "area_name", "neighborhood",
        "neighbourhood", "city_area", "place",
    ],
}

# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def normalize_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def find_column(df: pd.DataFrame, canonical: str) -> str | None:
    normalized = {normalize_name(col): col for col in df.columns}
    for alias in COLUMN_ALIASES[canonical]:
        match = normalized.get(normalize_name(alias))
        if match is not None:
            return match
    return None


def parse_numeric(series: pd.Series) -> pd.Series:
    """Convert common currency/number strings to numeric values."""
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.replace("Rs.", "", regex=False)
        .str.replace("INR", "", regex=False)
        .str.replace(r"[^\d.\-]", "", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def prepare_dataframe(uploaded_file) -> tuple[pd.DataFrame | None, list[str]]:
    try:
        uploaded_file.seek(0)
        df = pd.read_csv(uploaded_file)
    except UnicodeDecodeError:
        uploaded_file.seek(0)
        try:
            df = pd.read_csv(uploaded_file, encoding="latin-1")
        except Exception as exc:
            return None, [f"Could not read the CSV file: {exc}"]
    except Exception as exc:
        return None, [f"Could not read the CSV file: {exc}"]

    if df.empty:
        return None, ["The uploaded CSV is empty or contains no data rows."]

    if len(df.columns) == 0:
        return None, ["The CSV does not contain any columns."]

    mapped = {name: find_column(df, name) for name in REQUIRED_COLUMNS}
    missing = [name for name, source in mapped.items() if source is None]
    if missing:
        details = (
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Required fields are price, area (square feet), and locality. "
              "Column names such as sale_price, builtup_area, and location are also accepted."
        )
        return None, [details]

    # Standardize the three required fields while preserving all original columns.
    df = df.copy()
    for canonical, source in mapped.items():
        if source != canonical:
            df[canonical] = df[source]

    df["price"] = parse_numeric(df["price"])
    df["area"] = parse_numeric(df["area"])
    df["locality"] = df["locality"].astype(str).str.strip()

    invalid = df["price"].isna() | df["area"].isna() | (df["area"] <= 0) | df["locality"].eq("")
    if invalid.all():
        return None, [
            "No usable property rows were found. Check that price and area contain numbers "
            "and that area is greater than zero."
        ]

    df = df.loc[~invalid].copy()
    df["price_per_sqft"] = df["price"] / df["area"]
    df["locality_avg_price_per_sqft"] = (
        df.groupby("locality")["price_per_sqft"].transform("mean")
    )
    return df, []


def get_groq_client() -> Groq:
    if not API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY was not found. Add it to your .env file and restart Streamlit."
        )
    return Groq(api_key=API_KEY)


def groq_chat(messages: list[dict[str, str]], temperature: float = 0.2) -> str:
    """Try the configured model first, then fall back to gpt-oss-120b."""
    client = get_groq_client()
    models = [PRIMARY_MODEL]
    if FALLBACK_MODEL and FALLBACK_MODEL not in models:
        models.append(FALLBACK_MODEL)

    errors = []
    for model in models:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
            content = response.choices[0].message.content
            if not content:
                raise RuntimeError("The model returned an empty response.")
            return content.strip()
        except Exception as exc:
            errors.append(f"{model}: {exc}")

    raise RuntimeError(
        "Both the primary and fallback Groq models failed.\n" + "\n".join(errors)
    )


def extract_json_object(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        data = json.loads(match.group(0))
        if isinstance(data, dict):
            return data
    raise ValueError("The AI did not return valid JSON. Please try rephrasing.")


def format_inr(value: float) -> str:
    return f"₹{value:,.0f}"


def property_title(row: pd.Series, index: int) -> str:
    for col in ["title", "property_name", "name", "project", "project_name"]:
        if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
            return str(row[col]).strip()
    return f"Property {index + 1}"


def make_listing_description(row: pd.Series, index: int) -> str:
    details = {
        "title": property_title(row, index),
        "locality": str(row["locality"]),
        "price": float(row["price"]),
        "area_sqft": float(row["area"]),
        "price_per_sqft": float(row["price_per_sqft"]),
    }
    optional_fields = [
        "bedrooms", "bhk", "bathrooms", "property_type", "type",
        "furnishing", "furnishing_status", "facing", "floor",
        "amenities", "description",
    ]
    for field in optional_fields:
        if field in row.index and pd.notna(row[field]):
            details[field] = str(row[field])

    prompt = (
        "Write exactly about 70 words (aim for 65–75 words) as an attractive, factual "
        "real-estate listing description. Use only the supplied facts. Do not invent "
        "amenities, travel times, legal status, views, or facilities. Avoid exaggerated "
        "claims. Return only the description.\n\n"
        f"Property details: {json.dumps(details, ensure_ascii=False)}"
    )
    return groq_chat(
        [
            {"role": "system", "content": "You write clear, trustworthy property listings."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.5,
    )


def explain_price_position(row: pd.Series) -> str:
    avg = float(row["locality_avg_price_per_sqft"])
    current = float(row["price_per_sqft"])
    difference = current - avg
    pct = (difference / avg * 100) if avg else 0

    position = "above" if difference > 0 else "below" if difference < 0 else "at"
    stats = {
        "locality": str(row["locality"]),
        "listing_price_per_sqft": round(current, 2),
        "locality_average_per_sqft": round(avg, 2),
        "difference_per_sqft": round(abs(difference), 2),
        "percentage_difference": round(abs(pct), 2),
        "position": position,
    }
    prompt = (
        "Explain this property's price compared with its locality average in 2–3 short "
        "sentences. State whether it is above, below, or at the average and include the "
        "numbers. Do not claim that it is a good or bad deal; mention that this is a "
        "dataset-based comparison, not a valuation. Facts:\n"
        + json.dumps(stats)
    )
    return groq_chat(
        [
            {"role": "system", "content": "You explain real-estate pricing clearly and neutrally."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
    )


def apply_requirement_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    result = df.copy()

    locality = filters.get("locality")
    if isinstance(locality, str) and locality.strip():
        result = result[
            result["locality"].str.contains(re.escape(locality.strip()), case=False, na=False)
        ]

    min_price = filters.get("min_price")
    max_price = filters.get("max_price")
    min_area = filters.get("min_area_sqft")
    max_area = filters.get("max_area_sqft")
    min_ppsf = filters.get("min_price_per_sqft")
    max_ppsf = filters.get("max_price_per_sqft")

    numeric_filters = [
        ("price", min_price, max_price),
        ("area", min_area, max_area),
        ("price_per_sqft", min_ppsf, max_ppsf),
    ]
    for column, lower, upper in numeric_filters:
        if lower is not None:
            result = result[result[column] >= float(lower)]
        if upper is not None:
            result = result[result[column] <= float(upper)]

    # Optional categorical matching, only if the relevant CSV column exists.
    for filter_key, candidate_columns in {
        "property_type": ["property_type", "type"],
        "bedrooms": ["bedrooms", "bhk"],
        "furnishing": ["furnishing", "furnishing_status"],
    }.items():
        wanted = filters.get(filter_key)
        source = next((c for c in candidate_columns if c in result.columns), None)
        if wanted is not None and source:
            result = result[
                result[source].astype(str).str.contains(
                    re.escape(str(wanted)), case=False, na=False
                )
            ]

    return result


# ---------------------------------------------------------------------
# User interface
# ---------------------------------------------------------------------
st.title("🏡 AI Real Estate Analyzer")
st.caption(
    "Upload property data, calculate locality benchmarks, find matching listings, "
    "and generate AI-powered descriptions with Groq."
)

with st.sidebar:
    st.header("⚙️ Settings")
    st.write(f"Primary model: `{PRIMARY_MODEL}`")
    st.write(f"Fallback model: `{FALLBACK_MODEL}`")
    if API_KEY:
        st.success("Groq API key detected")
    else:
        st.warning("Groq API key not detected. Add GROQ_API_KEY to .env.")

st.subheader("1. Upload CSV")
uploaded_file = st.file_uploader("Choose a property CSV file", type=["csv"])

if uploaded_file is None:
    st.info(
        "Upload a CSV containing at least these columns: **price**, **area** "
        "(in square feet), and **locality**. Common alternatives such as "
        "`sale_price`, `builtup_area`, and `location` are accepted."
    )
    st.stop()

df, errors = prepare_dataframe(uploaded_file)
if errors:
    for error in errors:
        st.error(error)
    st.stop()

st.success(f"Loaded {len(df):,} valid property listing(s).")
with st.expander("Preview uploaded data", expanded=True):
    st.dataframe(df.head(20), use_container_width=True)

st.subheader("2. Property and locality analytics")
c1, c2, c3 = st.columns(3)
c1.metric("Valid listings", f"{len(df):,}")
c2.metric("Localities", f"{df['locality'].nunique():,}")
c3.metric("Average price / sq ft", format_inr(df["price_per_sqft"].mean()))

locality_summary = (
    df.groupby("locality", as_index=False)
    .agg(
        listings=("price", "count"),
        average_price=("price", "mean"),
        average_price_per_sqft=("price_per_sqft", "mean"),
    )
    .sort_values("average_price_per_sqft", ascending=False)
)
st.markdown("**Locality averages**")
st.dataframe(
    locality_summary.style.format({
        "average_price": "₹{:,.0f}",
        "average_price_per_sqft": "₹{:,.0f}",
    }),
    use_container_width=True,
)

st.subheader("3. Filter property listings")
with st.expander("Manual filters", expanded=True):
    localities = sorted(df["locality"].dropna().astype(str).unique().tolist())
    chosen_localities = st.multiselect("Locality", localities)
    min_price_value = float(df["price"].min())
    max_price_value = float(df["price"].max())
    if min_price_value < max_price_value:
        price_range = st.slider(
            "Property price range",
            min_value=min_price_value,
            max_value=max_price_value,
            value=(min_price_value, max_price_value),
            format="₹%.0f",
        )
    else:
        price_range = (min_price_value, max_price_value)

    min_area_value = float(df["area"].min())
    max_area_value = float(df["area"].max())
    if min_area_value < max_area_value:
        area_range = st.slider(
            "Area range (sq ft)",
            min_value=min_area_value,
            max_value=max_area_value,
            value=(min_area_value, max_area_value),
        )
    else:
        area_range = (min_area_value, max_area_value)

manual = df[
    df["price"].between(*price_range)
    & df["area"].between(*area_range)
]
if chosen_localities:
    manual = manual[manual["locality"].isin(chosen_localities)]

st.markdown(f"**{len(manual)} matching listing(s)**")
if manual.empty:
    st.warning("No properties match the selected filters.")
else:
    display_cols = [
        c for c in [
            "title", "property_name", "locality", "price", "area",
            "price_per_sqft", "bedrooms", "bhk", "property_type",
        ] if c in manual.columns
    ]
    for idx, (_, row) in enumerate(manual.reset_index(drop=True).iterrows()):
        title = property_title(row, idx)
        with st.container(border=True):
            left, right = st.columns([3, 1])
            with left:
                st.markdown(f"**{title}**")
                st.write(f"📍 {row['locality']}")
                st.write(
                    f"Price: **{format_inr(row['price'])}**  ·  "
                    f"Area: **{row['area']:,.0f} sq ft**"
                )
            with right:
                st.metric("Price / sq ft", format_inr(row["price_per_sqft"]))
                st.caption(
                    f"Locality average: {format_inr(row['locality_avg_price_per_sqft'])}/sq ft"
                )

st.subheader("4. AI buyer requirement search")
st.write(
    "Describe what a buyer wants in plain English. The AI converts the sentence into "
    "JSON filters, then the app applies supported filters to the uploaded data."
)
buyer_sentence = st.text_input(
    "Buyer requirements",
    placeholder="Example: 2 BHK in Anna Nagar under 90 lakh with at least 1000 sq ft",
)
if st.button("Extract requirements and search", type="primary", disabled=not buyer_sentence.strip()):
    try:
        with st.spinner("Extracting buyer requirements with Groq..."):
            schema = {
                "locality": "string or null",
                "min_price": "number or null (same currency units as CSV price)",
                "max_price": "number or null (same currency units as CSV price)",
                "min_area_sqft": "number or null",
                "max_area_sqft": "number or null",
                "min_price_per_sqft": "number or null",
                "max_price_per_sqft": "number or null",
                "property_type": "string or null",
                "bedrooms": "string or number or null",
                "furnishing": "string or null",
            }
            extracted_text = groq_chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Extract real-estate buyer requirements into one valid JSON object. "
                            "Use exactly the supplied keys. Unknown or unspecified values must "
                            "be null. Return JSON only. Convert lakh to 100000 units and crore "
                            "to 10000000 units only if the CSV price is in rupees; otherwise "
                            "preserve the stated numeric amount and do not guess the dataset unit. "
                            f"Schema: {json.dumps(schema)}"
                        ),
                    },
                    {"role": "user", "content": buyer_sentence},
                ],
                temperature=0,
            )
            extracted_filters = extract_json_object(extracted_text)
            st.session_state["buyer_filters"] = extracted_filters
            st.session_state["buyer_results"] = apply_requirement_filters(df, extracted_filters)
        st.success("Buyer requirements extracted.")
    except Exception as exc:
        st.error(f"Could not process buyer requirements: {exc}")

if "buyer_filters" in st.session_state:
    st.markdown("**Extracted JSON filters**")
    st.json(st.session_state["buyer_filters"])
    buyer_results = st.session_state.get("buyer_results", pd.DataFrame())
    st.markdown(f"**Matching properties: {len(buyer_results)}**")
    if buyer_results.empty:
        st.warning(
            "No listings matched these filters. Check the extracted JSON and confirm "
            "that the CSV uses the same price units as the buyer's budget."
        )
    else:
        st.dataframe(
            buyer_results[
                [c for c in [
                    "locality", "price", "area", "price_per_sqft",
                    "locality_avg_price_per_sqft",
                ] if c in buyer_results.columns]
            ],
            use_container_width=True,
        )

st.subheader("5. AI description generator")
if df.empty:
    st.info("No valid listings are available.")
else:
    property_labels = [
        f"{i + 1}. {property_title(row, i)} — {row['locality']} — {format_inr(row['price'])}"
        for i, (_, row) in enumerate(df.iterrows())
    ]
    selected_label = st.selectbox("Select a property", property_labels)
    selected_index = property_labels.index(selected_label)
    selected_row = df.iloc[selected_index]

    if st.button("Generate approximately 70-word description"):
        try:
            with st.spinner("Writing property description..."):
                st.session_state["generated_description"] = make_listing_description(
                    selected_row, selected_index
                )
        except Exception as exc:
            st.error(f"Description generation failed: {exc}")

    if st.session_state.get("generated_description"):
        st.text_area(
            "Generated description",
            value=st.session_state["generated_description"],
            height=150,
            key="description_display",
        )
        st.code(st.session_state["generated_description"], language=None)
        copy_text = json.dumps(st.session_state["generated_description"])
        components.html(
            f"""
            <div style="font-family: sans-serif;">
              <button id="copy-desc"
                style="padding:9px 16px;border:0;border-radius:8px;
                       background:#2563eb;color:white;font-size:14px;cursor:pointer;">
                📋 Copy description
              </button>
              <span id="copy-status" style="margin-left:10px;font-size:13px;"></span>
            </div>
            <script>
              const textToCopy = {copy_text};
              document.getElementById("copy-desc").addEventListener("click", async () => {{
                const status = document.getElementById("copy-status");
                try {{
                  await navigator.clipboard.writeText(textToCopy);
                  status.textContent = "Copied!";
                }} catch (err) {{
                  const area = document.createElement("textarea");
                  area.value = textToCopy;
                  document.body.appendChild(area);
                  area.select();
                  document.execCommand("copy");
                  area.remove();
                  status.textContent = "Copied!";
                }}
              }});
            </script>
            """,
            height=55,
        )

st.subheader("6. AI locality price comparison")
comparison_options = [
    f"{i + 1}. {property_title(row, i)} — {row['locality']} — {format_inr(row['price_per_sqft'])}/sq ft"
    for i, (_, row) in enumerate(df.iterrows())
]
comparison_label = st.selectbox(
    "Choose a listing to compare with its locality average",
    comparison_options,
    key="comparison_property",
)
comparison_index = comparison_options.index(comparison_label)
comparison_row = df.iloc[comparison_index]

st.write(
    f"Listing price: **{format_inr(comparison_row['price_per_sqft'])}/sq ft**  \n"
    f"Locality average: **{format_inr(comparison_row['locality_avg_price_per_sqft'])}/sq ft**"
)
if st.button("Explain price difference"):
    try:
        with st.spinner("Preparing price comparison..."):
            st.session_state["price_explanation"] = explain_price_position(comparison_row)
    except Exception as exc:
        st.error(f"Could not generate price explanation: {exc}")

if st.session_state.get("price_explanation"):
    st.info(st.session_state["price_explanation"])

st.divider()
st.caption(
    "Price comparisons are calculated from the uploaded CSV only. They are not an "
    "independent property valuation, investment recommendation, or verification of listing details."
)
