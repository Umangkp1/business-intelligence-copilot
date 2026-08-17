"""
report_generator.py
--------------------
Builds the exportable business report. Excel export is fully implemented
using pandas/openpyxl. PDF export uses a minimal reportlab layout - simple
on purpose, but structured so more sections can be added easily later.
"""

import io
import pandas as pd


def build_excel_report(kpis: dict, insights: list, top_products: list, top_regions: list, anomalies: list) -> bytes:
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        pd.DataFrame([kpis]).to_excel(writer, sheet_name="KPIs", index=False)
        pd.DataFrame({"Insight": insights}).to_excel(writer, sheet_name="Insights", index=False)
        pd.DataFrame(top_products).to_excel(writer, sheet_name="Top Products", index=False)
        pd.DataFrame(top_regions).to_excel(writer, sheet_name="Top Regions", index=False)
        if anomalies:
            pd.DataFrame([a["details"] for a in anomalies]).to_excel(
                writer, sheet_name="Anomalies", index=False
            )
    output.seek(0)
    return output.read()


def build_pdf_report(kpis: dict, insights: list, top_products: list, top_regions: list) -> bytes:
    """Simple, clean one-page PDF summary using reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import cm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Business Intelligence Copilot - Executive Report", styles["Title"]),
        Spacer(1, 12),
        Paragraph("Key Performance Indicators", styles["Heading2"]),
        Table(
            [["Metric", "Value"]] + [[k.replace("_", " ").title(), str(v)] for k, v in kpis.items()],
            style=TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F1B3D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ]),
        ),
        Spacer(1, 16),
        Paragraph("Key Insights", styles["Heading2"]),
    ]
    for i in insights:
        story.append(Paragraph(f"- {i}", styles["Normal"]))

    story.append(Spacer(1, 16))
    story.append(Paragraph("Top Products", styles["Heading2"]))
    for p in top_products[:5]:
        story.append(Paragraph(f"- {p['name']}: ${p['value']:,.2f}", styles["Normal"]))

    story.append(Spacer(1, 16))
    story.append(Paragraph("Top Regions", styles["Heading2"]))
    for r in top_regions[:5]:
        story.append(Paragraph(f"- {r['name']}: ${r['value']:,.2f}", styles["Normal"]))

    doc.build(story)
    buffer.seek(0)
    return buffer.read()
