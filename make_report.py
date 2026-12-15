"""Build report/Freight_Rate_Report.docx from the pipeline outputs.

Run after freight_model.py (without --fast). Use Save As > PDF in Word for the PDF version.
"""

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "outputs" / "figures"
LABELS = {
    "median_baseline": "Median baseline",
    "lightgbm_plain": "LightGBM, no time model",
    "ridge_time": "Ridge with time features",
    "lightgbm_time": "LightGBM + time model (final)",
    "lightgbm_quote_signal": "Final + quote_signal (comparison)",
}

s = json.loads((ROOT / "outputs" / "metrics.json").read_text())
if s["chosen_model"] != "lightgbm_time":
    raise SystemExit(f"Report text assumes lightgbm_time was chosen, got {s['chosen_model']}: update the text first.")
val, qt, qv, coef = s["validation"], s["data_quality"]["train"], s["data_quality"]["validation"], s["time_coefficients"]
hold, unseen, folds = val["holdout"], val["unseen_cities"], val["walk_forward"]
final, base = hold["lightgbm_time"], hold["median_baseline"]
dec = s["december_predicted_rate"]

doc = Document()
for section in doc.sections:
    section.left_margin = section.right_margin = Inches(0.9)
    section.top_margin = section.bottom_margin = Inches(0.8)
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10.5)
for level in ("Title", "Heading 1"):
    doc.styles[level].font.color.rgb = RGBColor(0x06, 0x4A, 0x56)
doc.styles["Title"].font.size = Pt(22)


def para(text, style=None):
    return doc.add_paragraph(text, style=style)


def bullets(items):
    for lead, text in items:
        p = para("", "List Bullet")
        p.add_run(lead + " ").bold = True
        p.add_run(text)


def table(header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header), style="Light Grid Accent 1")
    for row in [header] + rows:
        cells = t.rows[0].cells if row is header else t.add_row().cells
        for i, (cell, text) in enumerate(zip(cells, row)):
            cell.text = str(text)
            if widths:
                cell.width = Inches(widths[i])
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(9)
    para("").paragraph_format.space_after = Pt(2)


def figure(path, caption, width):
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    p = para("")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(caption)
    run.italic, run.font.size = True, Pt(9)


doc.add_heading("Freight Rate Prediction", level=0)
para(f"The goal is to predict posted_rate for 12,000 loads in November and December 2025, using 48,000 labeled loads "
     f"from January to October 2025. My final model predicts September and October, trained only on January to August, "
     f"with a mean absolute error of ${final['clean']['mae']:.0f} per load ({final['clean']['mape_pct']:.1f}%). A simple "
     f"median rate-per-mile baseline gets ${base['clean']['mae']:.0f} ({base['clean']['mape_pct']:.1f}%). These figures "
     f"leave out a small number of likely label errors; section 4 also gives results with them included.")

doc.add_heading("1. How I split and validated the data", level=1)
para("Every load to predict is later than every labeled load. A random split would mix future loads into training and "
     "make the results look better than they are, so every test below trains on the past and predicts the future.")
bullets([
    ("Two-month holdout.", "Train on January to August, test on September and October. This has the same shape as the real task."),
    ("Monthly walk-forward.", "For each month from April to October, train on all earlier months and test on that month. "
     "I chose the final model by its average error across these seven months."),
    ("Unseen cities.", f"{len(s['new_cities'])} cities in validation.csv never appear in the labeled data, and they touch "
     f"{s['loads_touching_new_city']:,} of the 12,000 loads. To copy that, I removed eight random cities from training and "
     "tested on September and October loads that touch them."),
])
para("Everything learned from rates (the outlier rule, city and lane averages, and the time model) is fitted again inside "
     "each training window. After choosing the model, I refitted it on all clean January to October loads.")

doc.add_heading("2. Data quality", level=1)
table(["Issue", "Labeled", "To predict", "What I did"], [
    ["Negative weight", qt["negative_weight"], qv["negative_weight"], "Treated as a sign error: used the absolute value and kept a flag"],
    ["Weight at 47,500 lb", f"{qt['weight_at_cap']:,}", qv["weight_at_cap"], "Looks like a cap: kept the value and added a flag"],
    ["Missing weight", qt["missing_weight"], qv["missing_weight"], "Left missing for LightGBM and added a flag"],
    ["Missing market_index", qt["missing_market_index"], qv["missing_market_index"], "Filled with that day's average"],
    ["Extreme rate per mile", qt["rate_outliers"], "n/a", "Below 0.4x or above 2.5x the median for the same equipment and distance band: "
     "left out of training"],
], [1.5, 0.7, 0.8, 3.8])

doc.add_heading("3. What drives the rate, and the model", level=1)
para("Rates grow with distance, but short trips cost more per mile. Reefer and flatbed cost more per mile than dry van. "
     "So the model predicts the log of rate per mile, which is then multiplied back by distance.")
bullets([
    ("Price level over time.", "After removing load type, the daily price level follows three things: the market index, a steady "
     f"upward trend of about {100 * coef['trend_years']:.0f}% a year, and a climb of about {100 * coef['quarter_end_ramp']:.0f}% "
     "through the last month of each quarter that resets straight afterwards (Figure 1)."),
    ("quote_signal is left out.", "Its correlation with the rate changes direction between months (Figure 2). In November and "
     "December its usual link with trip length is gone, as it was in August. Adding it to the final model raised the August error from "
     f"${folds['2025-08']['lightgbm_time']['clean']['mae']:.0f} to ${folds['2025-08']['lightgbm_quote_signal']['clean']['mae']:.0f}."),
])
figure(FIG / "price_level.png", "Figure 1. Daily price level and the fitted time model.", 6.0)
figure(FIG / "quote_signal.png", "Figure 2. Correlation of quote_signal with the rate, after removing load type.", 4.4)
para("The final model has two parts. A linear regression on the three time effects sets the price level. LightGBM then "
     "explains what is left using distance, equipment, weight, location, and average price levels by city and lane. Trees cannot "
     "continue a trend past the dates they were trained on, and a linear model can, which is why the time part is separate.")

doc.add_heading("4. Results", level=1)
order = ["median_baseline", "lightgbm_plain", "ridge_time", "lightgbm_time", "lightgbm_quote_signal"]
avg = {m: sum(f[m]["clean"]["mae"] for f in folds.values()) / len(folds) for m in order}
table(["Model", "Walk-forward MAE", "Sep-Oct MAE", "Sep-Oct MAPE", "Sep-Oct bias", "Unseen-city MAE"], [
    [LABELS[m], f"${avg[m]:.1f}", f"${hold[m]['clean']['mae']:.1f}", f"{hold[m]['clean']['mape_pct']:.2f}%",
     f"{hold[m]['clean']['bias_pct']:+.2f}%", f"${unseen[m]['clean']['mae']:.1f}"] for m in order
], [2.3, 0.95, 0.9, 0.9, 0.9, 0.95])
flagged = final["all"]["n"] - final["clean"]["n"]
para(f"The table leaves out likely label errors. With all {flagged} flagged September and October loads included, the final model's "
     f"MAE is ${final['all']['mae']:.0f} and the baseline's is ${base['all']['mae']:.0f}. LightGBM without the time model does worse "
     "than the baseline on September and October because it misses the rise in prices.")
para("Adding quote_signal looks slightly better on September and October, where its link with the rate is strong. It is still left out: "
     f"in April, the first month its direction flipped, the error jumped to ${folds['2025-04']['lightgbm_quote_signal']['clean']['mae']:.0f}, "
     "and November and December look like August, where it made the model worse.")
figure(FIG / "walk_forward.png", "Figure 3. Error by test month.", 4.3)

doc.add_heading("5. December prediction chart", level=1)
para("The inputs are fixed (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb) and only the date changes. The chart file has no "
     "market index, so I used each day's average from validation.csv. The weekly wave comes from the market index. The climb through "
     f"the month comes mostly from the quarter-end effect. Predictions run from ${min(dec):.0f} to ${max(dec):.0f}.")
figure(ROOT / "scorer_results" / "candidate_december.png", "Figure 4. December 2025 predictions, produced by score.py.", 6.4)

doc.add_heading("6. Limits", level=1)
bullets([
    ("The holdout is not fully untouched.", "I found the trend and quarter-end effects while investigating why an earlier version "
     "under-predicted September and October. The quarter-end effect is also visible in March and June, and the walk-forward months "
     "support it, but the true test is Spotter's November and December score."),
    ("Less than one year of data.", "The model assumes the trend continues and that December behaves like March, June and September. "
     "Holiday effects cannot be learned from this data."),
    ("New cities are harder.", "Error is higher for cities with no history, because only location and distance are available."),
])

out = ROOT / "report"
out.mkdir(exist_ok=True)
doc.save(out / "Freight_Rate_Report.docx")
print("Wrote report/Freight_Rate_Report.docx")
