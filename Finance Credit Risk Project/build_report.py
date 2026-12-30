"""Build the Word report from outputs/summary.json after running the notebook."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
S = json.loads((ROOT / "outputs/summary.json").read_text(encoding="utf-8"))
doc = Document()
sec = doc.sections[0]
sec.top_margin = sec.bottom_margin = Inches(0.9)
sec.left_margin = sec.right_margin = Inches(1)
normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(12)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.1
for name, size in [("Title",19),("Heading 1",15),("Heading 2",13)]:
    style = doc.styles[name]
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor.from_string("000000")
    fonts = style.element.get_or_add_rPr().rFonts
    for attr in list(fonts.attrib):
        if "Theme" in attr or "theme" in attr:
            del fonts.attrib[attr]
    for attr in ["ascii","hAnsi","eastAsia","cs"]:
        fonts.set(qn("w:"+attr), "Times New Roman")
    for border in style.element.xpath("./w:pPr/w:pBdr"):
        border.getparent().remove(border)
    style.paragraph_format.space_after = Pt(6)
footer = sec.footer.paragraphs[0]
footer.alignment = 1
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
footer._p.append(field)

def p(text):
    doc.add_paragraph(text)

def table(headers, rows):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    for i, h in enumerate(headers):
        t.rows[0].cells[i].text = str(h)
    for row in rows:
        for cell, value in zip(t.add_row().cells, row):
            cell.text = str(value)
    for row in t.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                para.paragraph_format.space_after = Pt(2)
                para.paragraph_format.line_spacing = 1
                for run in para.runs:
                    run.font.size = Pt(10)
    for cell in t.rows[0].cells:
        shade = OxmlElement("w:shd")
        shade.set(qn("w:fill"), "DFE7F0")
        cell._tc.get_or_add_tcPr().append(shade)
        for run in cell.paragraphs[0].runs:
            run.bold = True
    return t

cm, rm = S["classifier_metrics"], S["regressor_metrics"]
classifier_name = S["selected_classifier"].removeprefix("Tuned ")
regressor_name = S["selected_regressor"].removeprefix("Tuned ")
doc.add_heading("Credit Risk and Loan Default Prediction", 0)
p("Finance capstone project report, III Year Engineering")
doc.add_heading("Executive summary", 1)
p(f"The main question was whether the application data could reliably identify future defaults and estimate the risk score. "
  f"The selected {classifier_name} model reached an F1 of {cm['F1']:.3f} and caught {cm['Recall']:.1%} of defaults "
  f"on the held-out set. Its ROC-AUC was {cm['ROC-AUC']:.3f}. The selected {regressor_name} model explained little "
  f"of the score variation, with R² of {rm['R2']:.3f} and an RMSE of {rm['RMSE']:.2f} points.")
p("Both models need further work before they can support lending or tranche decisions. I would first check which inputs "
  "are available at application time, then validate the models on later applicants and review errors across groups.")
doc.add_heading("Performance against the brief", 1)
table(["Task","Observed","Target","Result"],[
    ["Classification",f"Accuracy {cm['Accuracy']:.3f}; AUC {cm['ROC-AUC']:.3f}; recall {cm['Recall']:.3f}",
     "≥ .84; ≥ .80; ≥ .65","Met" if S["class_bar"] else "Gap remains"],
    ["Regression",f"R² {rm['R2']:.3f}; RMSE {rm['RMSE']:.2f}",
     "R² ≥ .72; RMSE ≤ 9","Met" if S["reg_bar"] else "Gap remains"]])
p("Neither model reached the brief's targets. The supplied data is synthetic and noisy, and the results come from a random split. "
  "The weak scores may reflect limited signal in the inputs, model limitations or both. A later-period test would give a better "
  "view of how the models might perform on new applications.")
doc.add_page_break()
doc.add_heading("Data quality and preparation", 1)
p(f"I found {S['duplicates']:,} exact duplicates in the {S['rows_raw']:,}-row file. After removing them, "
  f"{S['rows_unique']:,} applicants remained and {S['default_rate']:.1%} had defaulted. "
  "The counts below can overlap. Except for the raw missing-cell count, they were calculated after deduplication.")
table(["Audit item","Count"],[(r["Anomaly"],r["Count"]) for r in S["quality_log"]])
doc.add_heading("Reconciliation", 2)
p("I removed currency markers before converting income to numbers, standardized category labels and corrected the two "
  "marital-status typos. I parsed dates using the formats found in the file. When the year came last in a slash date, "
  "I treated it as month/day/year. Invalid ages and bureau scores were marked missing.")
p("The models fill numeric gaps with training-fold medians and category gaps with the most frequent training value. "
  "Credit-score caps are also learned within each fold. I added ratios for loan size and collateral coverage, "
  "plus an interaction between inquiries and debt burden. Both outcomes and the customer ID stay out of the inputs.")
doc.add_page_break()
doc.add_heading("Model comparison", 1)
p("Classification results use the same stratified 80/20 split for all five algorithms. "
  "Regression uses a separate 80/20 split. Tables show baseline held-out results.")
table(["Classifier","Accuracy","Precision","Recall","F1","AUC"],[
    [name]+[f"{m[k]:.3f}" for k in ["Accuracy","Precision","Recall","F1","ROC-AUC"]]
    for name,m in S["classification"].items()])
doc.add_paragraph()
table(["Regressor","R²","RMSE","MAE"],[
    [name]+[f"{m[k]:.3f}" for k in ["R2","RMSE","MAE"]]
    for name,m in S["regression"].items()])
doc.add_heading("Selection and tuning", 2)
p("I used training-fold F1 to compare classifiers and R² to compare regressors. The grid searches used five folds. "
  "I also tested class weighting because defaults were the smaller group.")
cb, rb = S["class_baseline"], S["reg_baseline"]
p(f"Tuning left the selected classifier's F1 at {cm['F1']:.3f} and AUC at {cm['ROC-AUC']:.3f}. "
  f"The linear model's R² also stayed at {rm['R2']:.3f}. Balanced logistic regression caught "
  f"{S['balanced']['Recall']:.1%} of defaults, with precision of {S['balanced']['Precision']:.3f}. "
  "That trade-off is worth investigating on fresh validation data before choosing a decision threshold.")
doc.add_page_break()
doc.add_heading("Drivers and deployment", 1)
p("The chart shows how much performance fell when each feature was shuffled on the held-out set. "
  "A larger drop suggests the model relied more on that feature. Related inputs can share importance, "
  "and the chart cannot tell us what caused a default.")
fig, axes = plt.subplots(1,2,figsize=(6.4,2.5))
for ax, key, title in zip(axes,["class_rank","reg_rank"],["Default classifier","Risk-score regressor"]):
    pairs = list(S[key].items())[:5][::-1]
    ax.barh([k.replace("_"," ") for k,v in pairs],[v for k,v in pairs],color="#456c95")
    ax.set_title(title,fontsize=10)
    ax.tick_params(labelsize=7)
fig.tight_layout()
chart = ROOT / "outputs/driver_chart.png"
fig.savefig(chart,dpi=160,bbox_inches="tight")
plt.close(fig)
doc.add_picture(str(chart),width=Inches(6.1))
doc.add_heading("Recommended controls", 2)
p("Previous default history mattered most to both models. Employment type and the inquiry-debt interaction also stood out "
  "for classification. Debt-to-income ratio and credit score ranked highly for the continuous score.")
p("I would check the freshness of bureau records and review debt burden alongside recent inquiries. "
  "Employment-related patterns need a fairness review before any policy change. Test proposed limit changes with independent evidence "
  "and keep score bands exploratory until the regression model meets validation requirements.")
p("Check whether interest rate and other loan terms exist before approval. Remove unavailable inputs and retrain if needed. "
  "Monitor calibration, default recall, false-positive rates and data drift over time. Review group-level error differences "
  "and avoid using demographic attributes as policy levers without appropriate governance.")
p("The notebook includes threshold sweeps, split sensitivity checks, learning curves and a soft-voting comparison. "
  "A cost-based threshold requires business estimates of missed defaults and unnecessary reviews.")
doc.save(ROOT / "Finance_Credit_Risk_Report.docx")
